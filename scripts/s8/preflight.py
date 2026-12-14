"""Check every run of the s8 kit before any GPU time is spent. No GPU, no model.

For every line of every list in scripts/s8/stages.txt:

* v2_smoke runs (native, fanout): scripts/v2_smoke.py main() is run with its
  subprocess launch replaced by a stub, so the exact run YAML is built
  without launching anything. The same is done for the matching argument line
  of 9 December (scripts/s8/reference/), with the COMMON string of that day.
  The two YAMLs are diffed; a difference outside WHITELIST fails. The YAML is
  also checked against the run layout (split, catalog, window, x by N, depth
  set, tail) and against the run's tag.
* the stages in PAPER_STAGES have the settings of the rows of the paper: their
  YAML is diffed against the argument line of the same arm in
  reference/arm_lines_paper_rows.txt at the same N, with a shorter whitelist,
  and checked against the x, the layout and the constants of those rows.
* agreement runs: arguments checked against the layout.
* the prompt catalog of every run must fit in its split (row count from the
  Hugging Face cache, or --split-rows).

Prints PREFLIGHT OK and exits 0, or lists every problem and exits 1.

  bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py [--stage STAGE]
  python3 scripts/s8/preflight.py --split-rows 7473      # tests, no dataset cache
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

WHITELIST = {
    "dataset.split",
    "dataset.num_questions",
    "simulation.questions_per_client",
    "simulation.population_n_max",
    "simulation.require_full_catalog",
    "models.target_native_tail",
    "controller.gamma_choices",
    "simulation.gamma_max",
    "controller.fixed_gamma",
    "simulation.num_clients",
    "simulation.min_interactivity_tps",
    "controller.min_interactivity_tps",
    "simulation.seed",
    "experiment.warmup_seconds",
    "capacity_search.warmup_seconds",
    "experiment.measurement_seconds",
    "simulation.output_csv",
}

# The same for the stages with the settings of the rows of the paper.
PAPER_WHITELIST = {
    "simulation.output_csv",
    "simulation.seed",
    "simulation.require_full_catalog",
    "models.target_native_tail",
}
PAPER_WHITELIST_WISP = {
    "verification_batching.wisp_batch_time_ms",
    "verification_batching.wisp_stop",
}

REFERENCE_ARM = {"static": "arm_static", "lift": "arm_lift"}
REFERENCE_COMMON = {"native": "common_native", "fanout": "common_fanout"}
REFERENCE_N = 64  # the 9 December lines differ by load only in whitelisted keys


class Problems(list):
    def add(self, where: str, message: str) -> None:
        self.append(f"{where}: {message}")


def _load_v2_smoke():
    path = kc.REPO_ROOT / "scripts" / "v2_smoke.py"
    spec = importlib.util.spec_from_file_location("s8_preflight_v2_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class YamlBuilder:
    """Builds run YAMLs with v2_smoke.main(), launching nothing."""

    def __init__(self, scratch: Path) -> None:
        self.v2 = _load_v2_smoke()
        self.scratch = scratch
        self.count = 0
        self._launched: list[str] = []

        def no_launch(cmd, cwd=None, **_):
            self._launched.append(cmd[cmd.index("--config") + 1])
            return SimpleNamespace(returncode=1)

        # v2_smoke launches through rcf.subprocess.run; replace only rcf's binding
        self.v2.rcf.subprocess = SimpleNamespace(run=no_launch)

    def build(self, words: list[str]) -> list[dict]:
        self.count += 1
        out_dir = (self.scratch / f"run{self.count}").relative_to(kc.REPO_ROOT)
        argv = ["v2_smoke.py", *words, "--out-dir", str(out_dir)]
        self._launched.clear()
        old_argv = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.v2.main()
        finally:
            sys.argv = old_argv
        return [yaml.safe_load(Path(p).read_text(encoding="utf-8")) for p in self._launched]


def flatten(node, prefix: str = "") -> dict:
    out = {}
    if isinstance(node, dict):
        for key, value in node.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    else:
        out[prefix] = node
    return out


def diff_keys(kit: dict, ref: dict) -> list[str]:
    a, b = flatten(kit), flatten(ref)
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def common_string(mode: str) -> str:
    """The COMMON string exactly as seq_slots_s8.sh will use it."""
    r = subprocess.run(["bash", str(kc.KIT_DIR / "seq_slots_s8.sh"), "--print-common", mode],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"seq_slots_s8.sh --print-common {mode} failed: {r.stderr.strip()}")
    return r.stdout.strip()


# No code reads WISP_SERVICE_MS any more: the wisp scheduler takes its constants from the run YAML. The
# launchers still export it; the fan-out launcher of 9 December did not. Every other export must equal the
# 9 December one.
EXPORTS_IGNORED = ("WISP_SERVICE_MS",)


def _export_set(lines: list[str]) -> set[str]:
    out = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        name = line.removeprefix("export ").split("=", 1)[0]
        if name not in EXPORTS_IGNORED:
            out.add(line)
    return out


def launcher_exports(mode: str) -> set[str]:
    """The exports seq_slots_s8.sh evals for a mode, without the ignored ones."""
    r = subprocess.run(["bash", str(kc.KIT_DIR / "seq_slots_s8.sh"), "--print-exports", mode],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"seq_slots_s8.sh --print-exports {mode} failed: {r.stderr.strip()}")
    return _export_set(r.stdout.splitlines())


def split_rows_from_cache(split: str, dataset_cfg: dict) -> int:
    sys.path.insert(0, str(kc.REPO_ROOT / "legacy" / "src"))
    from edge_specsim.dataset import load_samples

    cfg = dict(dataset_cfg, split=split, shuffle=False, num_questions=10**7)
    return len(load_samples(cfg))


def parse_split_rows(spec: str | None) -> dict[str, int] | None:
    if spec is None:
        return None
    if spec.isdigit():
        return {"train": int(spec), "test": int(spec)}
    rows = {}
    for item in spec.split(","):
        name, _, value = item.partition("=")
        if not value.isdigit():
            raise SystemExit(f"--split-rows: expected N or split=N[,split=N], got {spec!r}")
        rows[name] = int(value)
    return rows


class Preflight:
    def __init__(self, stages_file: Path, lists_dir: Path, split_rows: dict[str, int] | None,
                 reference_file: Path, paper_reference_file: Path = kc.PAPER_REFERENCE_FILE) -> None:
        self.jobs = kc.read_stages(stages_file)
        self.lists_dir = lists_dir
        self.split_rows = split_rows
        self.reference = kc.read_reference(reference_file)
        self.paper_reference = kc.read_reference(paper_reference_file)
        self.problems = Problems()
        self._rows_cache: dict[str, int] = {}
        self.checked = 0

    def rows(self, split: str, dataset_cfg: dict) -> int:
        if self.split_rows is not None:
            if split not in self.split_rows:
                raise RuntimeError(f"no row count for split {split!r} in --split-rows")
            return self.split_rows[split]
        if split not in self._rows_cache:
            self._rows_cache[split] = split_rows_from_cache(split, dataset_cfg)
        return self._rows_cache[split]

    def run(self, stages: list[str] | None) -> None:
        known = {j.stage for j in self.jobs}
        for stage in stages or []:
            if stage not in known:
                self.problems.add("stages", f"unknown stage {stage!r}")
        jobs = [j for j in self.jobs if not stages or j.stage in stages]
        if not stages:
            listed = {name for j in self.jobs for name in (j.list_a, j.list_b) if name}
            for path in sorted(self.lists_dir.glob("*.txt")):
                if path.name not in listed:
                    self.problems.add(path.name, "list file not used by any stage")
        commons = {}
        # inside RESULTS_DIR, which the clean-tree check leaves out: a job that starts while another stage is
        # being checked must not find these files
        scratch = kc.REPO_ROOT / kc.RESULTS_DIR
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".s8-preflight-", dir=scratch) as tmp:
            builder = YamlBuilder(Path(tmp))
            for stage in dict.fromkeys(j.stage for j in jobs):
                tags: set[str] = set()
                for job in (j for j in jobs if j.stage == stage):
                    for name in (job.list_a, job.list_b):
                        if name is None:
                            continue
                        path = self.lists_dir / name
                        if not path.is_file():
                            self.problems.add(name, "list file missing")
                            continue
                        lines = kc.read_list(path)
                        if not lines:
                            self.problems.add(name, "list file is empty")
                        for number, line in enumerate(lines, 1):
                            where = f"{name}:{number}"
                            try:
                                words = kc.split_words(line)
                                tag = kc.tag_of(words)
                            except ValueError as exc:
                                self.problems.add(where, str(exc))
                                continue
                            if tag in tags:
                                self.problems.add(where, f"tag {tag} appears twice in stage {stage}")
                            tags.add(tag)
                            if "--out-dir" in words:
                                self.problems.add(where, "the launcher sets --out-dir; remove it from the line")
                                continue
                            self.checked += 1
                            try:
                                if job.mode == "agreement":
                                    self.check_agreement(where, words, tag)
                                else:
                                    if job.mode not in commons:
                                        commons[job.mode] = common_string(job.mode).split()
                                        self.check_exports(job.mode)
                                    self.check_v2_run(where, stage, job.mode, commons[job.mode],
                                                      words, tag, builder)
                            except Exception as exc:  # noqa: BLE001 - every failure is a problem to list
                                self.problems.add(where, f"{type(exc).__name__}: {exc}")

    # --- launcher environment ---------------------------------------------
    def check_exports(self, mode: str) -> None:
        live = launcher_exports(mode)
        ref = _export_set(self.reference.get(f"export_{mode}", []))
        for line in sorted(ref - live):
            self.problems.add(f"exports {mode}", f"9 December exported {line!r}; the launcher does not")
        for line in sorted(live - ref):
            self.problems.add(f"exports {mode}", f"the launcher exports {line!r}; 9 December did not")

    # --- agreement ---------------------------------------------------------
    def check_agreement(self, where: str, words: list[str], tag: str) -> None:
        sys.path.insert(0, str(kc.KIT_DIR))
        from agreement_by_position import build_parser

        args = build_parser().parse_args(words)
        m = kc.AGREEMENT_TAG_RE.match(tag)
        if not m or m["split"] != args.split:
            self.problems.add(where, f"tag {tag} does not match --split {args.split}")
        expected = kc.AGREEMENT_PROMPTS.get(args.split)
        if args.num_prompts != expected:
            self.problems.add(where, f"--num-prompts {args.num_prompts}, layout says {expected}")
        if args.max_tokens != kc.AGREEMENT_MAX_TOKENS:
            self.problems.add(where, f"--max-tokens {args.max_tokens}, layout says {kc.AGREEMENT_MAX_TOKENS}")
        cfg = yaml.safe_load((kc.REPO_ROOT / args.config).read_text(encoding="utf-8"))
        rows = self.rows(args.split, cfg["dataset"])
        if args.num_prompts > rows:
            self.problems.add(where, f"{args.num_prompts} prompts asked, split {args.split} has {rows}")

    # --- v2_smoke runs -----------------------------------------------------
    def check_v2_run(self, where: str, stage: str, mode: str, common: list[str], words: list[str],
                     tag: str, builder: YamlBuilder) -> None:
        for option in ("--seeds", "--cells", "--policies"):
            values = kc.option_values(words, option)
            if len(values) != 1 or "," in values[0]:
                self.problems.add(where, f"one run per line: exactly one value of {option}")
                return
        if kc.option_values(words, "--V") and "," in kc.option_values(words, "--V")[0]:
            self.problems.add(where, "one run per line: one --V value")
            return
        m = kc.TAG_RE.match(tag)
        if not m:
            self.problems.add(where, f"tag {tag} does not follow <mode>_<arm>_n<N>[_tail<T>][_g<G>][_x<target>]_s<seed>[_repeat]")
            return
        if m["mode"] != mode:
            self.problems.add(where, f"tag says {m['mode']}, stage {stage} runs {mode}")
        built = builder.build(common + words)
        if len(built) != 1:
            self.problems.add(where, f"the line builds {len(built)} runs, expected 1")
            return
        cfg = built[0]
        if stage in kc.PAPER_STAGES:
            self.check_paper_run(where, mode, m, cfg, builder)
            return
        if m["wisp"] or m["fixed"] == "fcfs" or m["budget"] or m["x"]:
            self.problems.add(where, f"tag {tag}: this arm, budget or target rate belongs to the stages {', '.join(kc.PAPER_STAGES)}")
            return
        arm = "lift" if m["lift"] else "static"
        ref_lines = [line for line in self.reference[REFERENCE_ARM[arm]] if f":{REFERENCE_N} " in line + " "]
        if len(ref_lines) != 1:
            raise RuntimeError(f"reference file: expected one {REFERENCE_ARM[arm]} line at N = {REFERENCE_N}")
        ref_common = kc.strip_out_dir(self.reference[REFERENCE_COMMON[mode]][0]).split()
        ref = builder.build(ref_common + kc.split_words(ref_lines[0]))[0]
        for key in diff_keys(cfg, ref):
            if key not in WHITELIST:
                kit_value = flatten(cfg).get(key, "<absent>")
                ref_value = flatten(ref).get(key, "<absent>")
                self.problems.add(where, f"{key} = {kit_value!r}, 9 December: {ref_value!r}")
        self.check_layout(where, stage, mode, m, cfg)

    # --- runs with the settings of the rows of the paper ----------------------
    def check_paper_run(self, where: str, mode: str, m, cfg: dict, builder: YamlBuilder) -> None:
        p = self.problems
        n, budget = int(m["n"]), int(m["budget"] or kc.PAPER_BUDGET)
        x = kc.PAPER_X[mode].get(n)
        if x is None:
            p.add(where, f"no row of the paper at N = {n} with mode {mode}")
            return
        if m["x"]:    # a wisp arm at its second target rate
            x = kc.WISP_SECOND_X.get((mode, n), {}).get(m["wisp"]) if budget == kc.PAPER_BUDGET else None
            if x is None or m["x"] != f"{x:g}":
                p.add(where, f"tag says x = {m['x']}, the second target rate of this arm and load is {x}")
                return
        layout = kc.paper_layout_for_n(n)
        arm = m["wisp"] or ("lift" if m["lift"] else f"{m['fixed']}_depth{m['depth']}")
        ref_lines = self.paper_reference.get(kc.paper_reference_key(mode, arm, budget), [])
        if len(ref_lines) != 1 or budget not in kc.PAPER_BATCH_LIMIT:
            p.add(where, f"no row of the paper for arm {arm} with mode {mode} and budget {budget}")
            return
        place = " ".join([*(f"--set simulation.{k}={v}" for k, v in layout.items()), f"--tag reference --cells {x}:{n} --seeds 1"])
        ref_common = kc.strip_out_dir(self.reference[REFERENCE_COMMON[mode]][0]).split()
        ref = builder.build(ref_common + kc.split_words(ref_lines[0]) + place.split())[0]
        allowed = PAPER_WHITELIST | (PAPER_WHITELIST_WISP if m["wisp"] else set())
        for name in diff_keys(cfg, ref):
            if name not in allowed:
                p.add(where, f"{name} = {flatten(cfg).get(name, '<absent>')!r}, "
                             f"row of the paper: {flatten(ref).get(name, '<absent>')!r}")
        expected = {
            "dataset.name": "gsm8k", "dataset.split": kc.PAPER_SPLIT, "dataset.max_new_tokens": kc.MAX_NEW_TOKENS,
            "simulation.num_clients": n, "simulation.seed": int(m["seed"]), "simulation.min_interactivity_tps": x,
            "simulation.require_full_catalog": True, "simulation.nested_population": True,
            "experiment.warmup_seconds": kc.WINDOW["warmup_seconds"],
            "experiment.measurement_seconds": kc.WINDOW["measurement_seconds"],
            "controller.policy": "wisp" if m["wisp"] else "capacity_dpp" if m["lift"] else "fixed_gamma",
            "verification_batching.scheduler": "wisp" if m["wisp"] else "fcfs" if m["fixed"] == "fcfs" else "capacity_knapsack",
            "verification_batching.dispatch_mode": "continuous",
            "verification_batching.verify_token_budget": budget,
            "verification_batching.max_batch_size": kc.PAPER_BATCH_LIMIT[budget],
            **{f"simulation.{k}": v for k, v in layout.items()},
        }
        if m["fixed"]:
            expected["controller.fixed_gamma"] = int(m["depth"])
        expected |= {f"verification_batching.{k}": "<absent>" for k in ("wisp_service_ms", "wisp_batch_time_ms", "wisp_stop")}
        if m["wisp"]:
            expected |= {"verification_batching.wisp_service_ms": kc.WISP_FULL_BATCH_MS[mode, budget],
                         "verification_batching.wisp_batch_time_ms": kc.WISP_BATCH_TIME_MS[mode],
                         "verification_batching.wisp_stop": m["wisp"] == "wisp_stop"}
        native = mode == "native"
        expected["models.target_native_tail"] = kc.PAPER_TAIL if native else "<absent>"
        have = flatten(cfg)
        for name, value in expected.items():
            found = have.get(name, "<absent>")
            if found != value or isinstance(found, bool) != isinstance(value, bool):
                p.add(where, f"{name} = {found!r}, expected {value!r}")
        if int(m["seed"]) not in (1, 2, 3) or m["repeat"]:
            p.add(where, "seeds are 1, 2, 3, each once")
        if m["tail"] != (str(kc.PAPER_TAIL) if native else None):
            p.add(where, f"tag tail {m['tail']}: native runs have tail {kc.PAPER_TAIL}, fan-out runs none")
        if (have.get("models.target_verify_mode") == "v1_native") != native:
            p.add(where, f"{mode} run with verify mode {have.get('models.target_verify_mode')}")
        catalog = layout["questions_per_client"] * layout["population_n_max"]
        rows = self.rows(kc.PAPER_SPLIT, cfg["dataset"])
        if catalog > rows:
            p.add(where, f"catalog of {catalog} prompts, split {kc.PAPER_SPLIT} has {rows}")

    def check_layout(self, where: str, stage: str, mode: str, m, cfg: dict) -> None:
        p = self.problems
        sim, ds, ctl, models, exp = (cfg.get(k, {}) for k in
                                      ("simulation", "dataset", "controller", "models", "experiment"))
        n, seed = int(m["n"]), int(m["seed"])
        if sim.get("num_clients") != n:
            p.add(where, f"num_clients {sim.get('num_clients')} but tag says N = {n}")
        if sim.get("seed") != seed or seed not in (1, 2, 3):
            p.add(where, f"seed {sim.get('seed')} (tag {seed}); seeds are 1, 2, 3")
        if n not in kc.X_BY_N:
            p.add(where, f"no x for N = {n}")
        elif float(sim.get("min_interactivity_tps", -1)) != kc.X_BY_N[n]:
            p.add(where, f"x = {sim.get('min_interactivity_tps')} at N = {n}, layout says {kc.X_BY_N[n]}")
        if ds.get("name") != "gsm8k" or ds.get("split") != kc.SPLIT:
            p.add(where, f"dataset {ds.get('name')}/{ds.get('split')}, layout says gsm8k/{kc.SPLIT}")
        if ds.get("max_new_tokens") != kc.MAX_NEW_TOKENS:
            p.add(where, f"max_new_tokens {ds.get('max_new_tokens')}, layout says {kc.MAX_NEW_TOKENS}")
        if cfg.get("verification_batching", {}).get("scheduler") == "wisp":
            p.add(where, f"scheduler wisp runs only in the stages {', '.join(kc.PAPER_STAGES)}")
        if sim.get("require_full_catalog") is not True:
            p.add(where, "simulation.require_full_catalog must be true")
        if sim.get("nested_population") is not True:
            p.add(where, "simulation.nested_population must be true")
        try:
            layout = kc.layout_for_n(n)
        except ValueError as exc:
            p.add(where, str(exc))
        else:
            for key, value in layout.items():
                if sim.get(key) != value:
                    p.add(where, f"{key} = {sim.get(key)} at N = {n}, layout says {value}")
            catalog = layout["questions_per_client"] * layout["population_n_max"]
            rows = self.rows(kc.SPLIT, ds)
            if catalog > rows:
                p.add(where, f"catalog of {catalog} prompts, split {kc.SPLIT} has {rows}")
        window = kc.SMOKE_WINDOW if stage == "smoke" else kc.WINDOW
        if float(exp.get("warmup_seconds", -1)) != window["warmup_seconds"] or \
                float(exp.get("measurement_seconds", -1)) != window["measurement_seconds"]:
            p.add(where, f"window {exp.get('warmup_seconds')} s + {exp.get('measurement_seconds')} s, "
                         f"layout says {window['warmup_seconds']} s + {window['measurement_seconds']} s")
        choices = list(ctl.get("gamma_choices", []))
        if mode == "native" and not m["lift"]:
            # the tail is bounded below by the largest depth of the set, not by the fixed depth
            if choices != list(range(int(m["depth"]) + 1)):
                p.add(where, f"gamma_choices {choices}: a native static arm of depth {m['depth']} "
                             f"has 0 to {m['depth']}")
        elif choices not in (kc.DEPTHS_DEFAULT, kc.DEPTHS_WIDE):
            p.add(where, f"gamma_choices {choices}: 0..4 or 0..12 only")
        if sim.get("gamma_max") != (max(choices) if choices else None):
            p.add(where, f"gamma_max {sim.get('gamma_max')} differs from max(gamma_choices)")
        if m["lift"]:
            if ctl.get("policy") != "capacity_dpp":
                p.add(where, f"lift arm runs policy {ctl.get('policy')}")
        else:
            depth = int(m["depth"])
            if ctl.get("policy") != "fixed_gamma" or ctl.get("fixed_gamma") != depth:
                p.add(where, f"policy {ctl.get('policy')} depth {ctl.get('fixed_gamma')}, tag says depth {depth}")
            if depth not in choices:
                p.add(where, f"depth {depth} not in gamma_choices")
        verify = models.get("target_verify_mode")
        tail = models.get("target_native_tail")
        if mode == "native":
            if verify != "v1_native":
                p.add(where, f"native run with verify mode {verify}")
            if m["tail"] is None or tail != int(m["tail"]):
                p.add(where, f"target_native_tail {tail}, tag says {m['tail']}")
            if tail not in kc.TAILS:
                p.add(where, f"target_native_tail {tail}: {kc.TAILS} only")
            elif choices and tail < max(choices) + 1:
                p.add(where, f"target_native_tail {tail} < max depth {max(choices)} + 1")
            elif choices and stage in kc.TIGHT_STAGES and tail != max(choices) + 1:
                p.add(where, f"target_native_tail {tail}: stage {stage} runs at max depth {max(choices)} + 1")
        else:
            if verify == "v1_native":
                p.add(where, "fanout run with verify mode v1_native")
            if tail is not None or m["tail"] is not None:
                p.add(where, "fanout runs set no native tail")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", action="append", help="check only this stage (repeatable); default all")
    ap.add_argument("--split-rows", help="rows per split instead of the dataset cache: N, or train=N,test=M")
    ap.add_argument("--stages-file", type=Path, default=kc.STAGES_FILE)
    ap.add_argument("--lists-dir", type=Path, default=kc.LISTS_DIR)
    ap.add_argument("--reference-file", type=Path, default=kc.REFERENCE_FILE)
    ap.add_argument("--paper-reference-file", type=Path, default=kc.PAPER_REFERENCE_FILE)
    args = ap.parse_args(argv)
    try:
        pf = Preflight(args.stages_file, args.lists_dir, parse_split_rows(args.split_rows), args.reference_file,
                       args.paper_reference_file)
        pf.run(args.stage)
    except Exception as exc:  # noqa: BLE001 - report and fail closed
        print(f"PREFLIGHT FAILED: {type(exc).__name__}: {exc}")
        return 1
    for problem in pf.problems:
        print(f"!! {problem}")
    if pf.problems or pf.checked == 0:
        print(f"PREFLIGHT FAILED: {len(pf.problems)} problem(s) in {pf.checked} run(s)")
        return 1
    print(f"PREFLIGHT OK ({pf.checked} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
