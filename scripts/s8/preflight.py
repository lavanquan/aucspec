"""Check every run of the s8 kit before any GPU time is spent. No GPU, no model.

For every line of every list in scripts/s8/stages.txt:

* v2_smoke runs (native, fanout): scripts/v2_smoke.py main() is run with its
  subprocess launch replaced by a stub, so the exact run YAML is built
  without launching anything. The same is done for the matching argument line
  of 9 December (scripts/s8/reference/), with the COMMON string of that day.
  The two YAMLs are diffed; a difference outside WHITELIST fails, unless a word
  of the tag stands for it (s8_common.VARIANTS) and it has exactly that value.
  The YAML is also checked against the run layout (split, catalog, window, x by
  N, depth set, tail) and against the run's tag.
* the stages in PAPER_STAGES have the settings of the rows of the paper: their
  YAML is diffed against the argument line of the same arm in
  reference/arm_lines_paper_rows.txt at the same N, with a shorter whitelist,
  and checked against the x, the layout and the constants of those rows.
* agreement runs: arguments and config file checked against the layout.
* the prompt catalog of every run must fit in its split (row count from the
  Hugging Face cache, or --split-rows).
* the weights of both models must be in their folder if the model name is a
  path, else in the cache that the jobs use (HF_HUB_CACHE). Not checked with
  --split-rows, and of the stages with the settings of the rows of the paper
  only for those in CNN_STAGES.
* a stage with gate repack ran already and is never run again: --stage with it
  fails, and a check of all stages leaves it out of the count.
* the words of a tag must be a known combination: one part of the lag rule
  (s8_common.SWITCHES) alone, or a word of the added controller; and a run of
  450 s only with the long question list.
* a stage in PLANS or CNN_STAGES has seeds that no other stage with the same
  verifier has. A stage in SAME_SEEDS has only seeds of its partner.
* a run with the word drawn has the clients and the prompts of its seed
  (s8_common.drawn_settings), every key with exactly that value.
* a stage with the words in PROGRAM_WORDS needs a program that reads their
  options, because another one ignores them silently. While the source in
  legacy/src does not name one of them, --stage with this stage fails, and a
  check of all stages leaves the stage out of the count and says so.
* a stage with a rival whose setting is not chosen yet (s8_common.NATURAL_SETTINGS)
  has no runs: --stage with it fails, and a check of all stages names it and
  leaves it out of the count.
* a run with the word natural, and no other run, has the limit of its stage in
  s8_common.ANSWER_LIMITS in place of 96 new tokens, and an agreement run with
  this word in place of 192.
* CNN/DailyMail: only the stages in CNN_STAGES may have it. Its split must be in
  the cache that the jobs read, so the check needs HF_HUB_OFFLINE=1, which the
  environment of the jobs sets.

Prints PREFLIGHT OK and exits 0, or lists every problem and exits 1.

  bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py [--stage STAGE]
  python3 scripts/s8/preflight.py --split-rows 7473      # tests, no dataset cache
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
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
    if dataset_cfg["name"] != "gsm8k" and os.environ.get("HF_HUB_OFFLINE", "").upper() not in ("1", "ON", "YES", "TRUE"):
        # with a network the loader fetches a missing split, and the check would pass although no job can read it
        raise RuntimeError(f"HF_HUB_OFFLINE is not 1, so it cannot be shown that {dataset_cfg['name']}/{split} is in the cache")
    sys.path.insert(0, str(kc.REPO_ROOT / "legacy" / "src"))
    from edge_specsim.dataset import load_samples

    cfg = dict(dataset_cfg, split=split, shuffle=False, num_questions=10**7)
    return len(load_samples(cfg))


def weights_problem(model: str, cache: str | None) -> str | None:
    """None if a model can be loaded offline, else what is missing and which folder was searched.
    model: the path of a folder, or a repository name looked up in the Hugging Face cache as an offline run does."""
    folder = kc.REPO_ROOT / model  # an absolute model path stays as it is
    if not folder.is_dir():
        if Path(model).is_absolute():
            return f"{model}: there is no such folder"
        if not cache:
            return f"{model} is not a folder and HF_HUB_CACHE is not set"
        repo = Path(cache) / ("models--" + model.replace("/", "--"))
        ref = repo / "refs" / "main"
        if not ref.is_file():
            return f"{model} not found, searched {repo}"
        folder = repo / "snapshots" / ref.read_text(encoding="utf-8").strip()
    names = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            names += sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return f"{model}: {index} cannot be read ({type(exc).__name__}: {exc})"
    else:
        names.append("model.safetensors")
    # is_file follows the links of a snapshot, so a link to a file that was never downloaded counts as missing
    missing = [n for n in names if not (folder / n).is_file() or (folder / n).stat().st_size == 0]
    return f"{model}: {', '.join(missing)} missing in {folder}" if missing else None


def missing_options(words) -> list[str]:
    """The options of the words in PROGRAM_WORDS among these that the program of this worktree does not read. Looked up as quoted names
    in its source, because an import would need the packages of the cluster."""
    options = {key.split(".")[1] for word in words if word in kc.PROGRAM_WORDS for key in kc.VARIANTS[word](None)}
    if not options:
        return []
    source = "".join(path.read_text(encoding="utf-8") for path in sorted((kc.REPO_ROOT / "legacy/src/edge_specsim").glob("*.py")))
    return sorted(option for option in options if f'"{option}"' not in source)


def parse_split_rows(spec: str | None) -> dict[str, int] | None:
    if spec is None:
        return None
    if spec.isdigit():
        return dict.fromkeys(("train", "test", kc.split_name(kc.CNN_DATASET["dataset.name"], kc.CNN_DATASET["dataset.split"])), int(spec))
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
        self.notes: list[str] = []
        self._rows_cache: dict[str, int | Exception] = {}  # a failure too: the loader tries for some time before it gives up
        self.models: dict[str, str] = {}  # model name -> the first line that loads it
        self.checked = 0

    def rows(self, split: str, dataset_cfg: dict) -> int:
        name = kc.split_name(dataset_cfg["name"], split)
        if self.split_rows is not None:
            if name not in self.split_rows:
                raise RuntimeError(f"no row count for split {name!r} in --split-rows")
            return self.split_rows[name]
        if name not in self._rows_cache:
            try:
                self._rows_cache[name] = split_rows_from_cache(split, dataset_cfg)
            except Exception as exc:  # noqa: BLE001 - raised again below, for every run that needs this split
                self._rows_cache[name] = exc
        found = self._rows_cache[name]
        if isinstance(found, Exception):
            raise found
        return found

    def run(self, stages: list[str] | None) -> None:
        known = {j.stage for j in self.jobs}
        repack = {j.stage for j in self.jobs if j.gate == kc.REPACK}
        waiting = set()
        for stage in (s for s in kc.PLANNED_STAGES if s in known and (not stages or s in stages)):
            missing = missing_options({word for _, arm in kc.PLANNED_RUNS[stage].values() for word in arm.words})
            unset = kc.PLANS[stage].unset if stage in kc.PLANS else ()
            if missing or unset:
                waiting.add(stage)
                message = f"the program in legacy/src does not read {', '.join(missing)}" if missing else \
                    f"not chosen yet in NATURAL_SETTINGS of s8_common.py: {', '.join(unset)}"
                if stages:
                    self.problems.add("stages", f"stage {stage} cannot run: {message}")
                else:
                    self.notes.append(f"not checked: stage {stage}: {message}")
        for stage in stages or []:
            if stage not in known:
                self.problems.add("stages", f"unknown stage {stage!r}")
            elif stage in repack:
                self.problems.add("stages", f"stage {stage} is only packed again, from the worktree where it ran; "
                                            "it is never run")
        jobs = [j for j in self.jobs if (not stages or j.stage in stages) and j.stage not in repack | waiting]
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
                tags_by_job: dict[str, set[str]] = {}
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
                            tags_by_job.setdefault(job.job, set()).add(tag)
                            if "--out-dir" in words:
                                self.problems.add(where, "the launcher sets --out-dir; remove it from the line")
                                continue
                            self.checked += 1
                            try:
                                if job.mode == "agreement":
                                    self.check_agreement(where, stage, words, tag)
                                else:
                                    if job.mode not in commons:
                                        commons[job.mode] = common_string(job.mode).split()
                                        self.check_exports(job.mode)
                                    self.check_v2_run(where, stage, job.mode, commons[job.mode],
                                                      words, tag, builder)
                            except Exception as exc:  # noqa: BLE001 - every failure is a problem to list
                                self.problems.add(where, f"{type(exc).__name__}: {exc}")
                if stage in kc.PLANNED_STAGES:
                    self.check_jobs(stage, tags_by_job)
                if stage in kc.PLANS or stage == kc.CNN_EVAL:
                    self.check_time_limits(stage, [j for j in jobs if j.stage == stage])
                if stage in kc.PLANS or stage in kc.CNN_STAGES:
                    self.check_seeds(stage)
        if self.split_rows is None:
            for model, where in self.models.items():
                problem = weights_problem(model, os.environ.get("HF_HUB_CACHE"))
                if problem:
                    self.problems.add(where, f"weights of {problem}")

    def note_models(self, where: str, cfg: dict) -> None:
        for key in ("target", "draft"):
            self.models.setdefault(str(cfg["models"][key]), where)

    def check_words(self, where: str, stage: str, words: list[str], tag: str) -> None:
        if stage not in kc.STAGE_TAGS:
            if words:
                self.problems.add(where, f"tag {tag}: the word {words[0]} is not allowed in stage {stage}")
        elif tag not in kc.STAGE_TAGS[stage]:
            self.problems.add(where, f"tag {tag} is not a run of stage {stage}")

    def check_jobs(self, stage: str, tags_by_job: dict[str, set[str]]) -> None:
        """Every run of a stage in PLANNED_STAGES is in the job of its seed and in no other: the arms are compared within a job."""
        for tag, (job, _) in kc.PLANNED_RUNS[stage].items():
            found = [number for number, tags in tags_by_job.items() if tag in tags]
            if found != [job]:
                place = f"in job {' and '.join(found)}" if found else "in no job"
                self.problems.add(stage, f"tag {tag} is {place}, all runs of its seed belong to job {job}")

    def check_seeds(self, stage: str) -> None:
        """A seed that another stage has gives the same links and devices again, so its runs would not be new ones."""
        used = kc.seeds_of_other_stages(stage)
        for seed in sorted(seed for seeds in kc.JOB_SEEDS[stage].values() for seed in seeds):
            if seed in used:
                self.problems.add(stage, f"seed {seed} was used before, in {used[seed]}")
        partner = kc.SAME_SEEDS.get(stage)
        if partner:
            own, other = ({seed for seeds in kc.JOB_SEEDS[name].values() for seed in seeds} for name in (stage, partner))
            for seed in sorted(own - other):
                self.problems.add(stage, f"seed {seed} is not a seed of {partner}, whose clients and prompts this stage has")

    def check_time_limits(self, stage: str, jobs: list) -> None:
        """The planned time of the longest slot of a job is at most LIMIT_SHARE of its limit."""
        for job in jobs:
            hours, minutes, seconds = map(int, job.time.split(":"))
            limit = 60 * hours + minutes + seconds / 60
            for name in filter(None, (job.list_a, job.list_b)):
                path = self.lists_dir / name
                tags = [kc.tag_of(kc.split_words(line)) for line in kc.read_list(path)] if path.is_file() else []
                planned = sum(kc.PLANNED_RUNS[stage][tag][1].minutes for tag in tags if tag in kc.PLANNED_RUNS[stage])
                if planned > kc.LIMIT_SHARE * limit:
                    self.problems.add(name, f"planned for {planned:.0f} min, more than {kc.LIMIT_SHARE:.0%} of the limit {job.time} of job {job.job}")

    # --- launcher environment ---------------------------------------------
    def check_exports(self, mode: str) -> None:
        live = launcher_exports(mode)
        ref = _export_set(self.reference.get(f"export_{mode}", []))
        for line in sorted(ref - live):
            self.problems.add(f"exports {mode}", f"9 December exported {line!r}; the launcher does not")
        for line in sorted(live - ref):
            self.problems.add(f"exports {mode}", f"the launcher exports {line!r}; 9 December did not")

    # --- agreement ---------------------------------------------------------
    def check_agreement(self, where: str, stage: str, words: list[str], tag: str) -> None:
        sys.path.insert(0, str(kc.KIT_DIR))
        from agreement_by_position import build_parser

        args = build_parser().parse_args(words)
        m = kc.AGREEMENT_TAG_RE.match(tag)
        if not m or m["split"] != args.split:
            self.problems.add(where, f"tag {tag} does not match --split {args.split}")
        expected = kc.AGREEMENT_PROMPTS.get(args.split)
        if args.num_prompts != expected:
            self.problems.add(where, f"--num-prompts {args.num_prompts}, layout says {expected}")
        word = m["word"] if m else None
        if args.max_tokens != kc.agreement_tokens(stage):
            self.problems.add(where, f"--max-tokens {args.max_tokens}, layout says {kc.agreement_tokens(stage)}")
        self.check_words(where, stage, [word] if word else [], tag)
        if args.config != kc.AGREEMENT_CONFIGS[word]:
            self.problems.add(where, f"--config {args.config}, tag {tag} uses {kc.AGREEMENT_CONFIGS[word]}")
        cfg = yaml.safe_load((kc.REPO_ROOT / args.config).read_text(encoding="utf-8"))
        ref = yaml.safe_load((kc.REPO_ROOT / kc.AGREEMENT_CONFIGS[None]).read_text(encoding="utf-8"))
        # an agreement run takes the models from its config file; it has no batch and no depth of its own
        declared = {k: v for k, v in (kc.VARIANTS[word](0) if word else {}).items() if k.startswith("models.")}
        self.check_declared(where, cfg, ref, declared, set())
        self.note_models(where, cfg)
        rows = self.rows(args.split, cfg["dataset"])
        if args.num_prompts > rows:
            self.problems.add(where, f"{args.num_prompts} prompts asked, split {args.split} has {rows}")

    def check_declared(self, where: str, cfg: dict, ref: dict, declared: dict, free: set[str]) -> None:
        """Every key that differs from ref is in free (checked elsewhere) or declared by a word of the tag,
        and every declared key has exactly the declared value."""
        a, b = flatten(cfg), flatten(ref)
        for key in diff_keys(cfg, ref):
            if key not in free and key not in declared:
                self.problems.add(where, f"{key} = {a.get(key, '<absent>')!r}, 9 December: {b.get(key, '<absent>')!r}")
        for key, value in declared.items():
            if a.get(key, "<absent>") != value:
                self.problems.add(where, f"{key} = {a.get(key, '<absent>')!r}, the tag stands for {value!r}")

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
            self.problems.add(where, f"tag {tag} does not follow <mode>_<arm>_n<N>[_tail<T>][_<word>][_x<target>]_s<seed>[_repeat]")
            return
        if m["mode"] != mode:
            self.problems.add(where, f"tag says {m['mode']}, stage {stage} runs {mode}")
        tag_words = kc.tag_words(m)
        self.check_words(where, stage, tag_words, tag)
        combination = kc.words_problem("lag" if m["lag"] else "", tag_words)
        if combination:
            self.problems.add(where, f"tag {tag}: {combination}")
            return
        declared = kc.drawn_settings(int(m["seed"])) if kc.DRAWN in tag_words else {}
        for word in tag_words:
            if (
                m["depth"] is None
                and word not in kc.WAIT_WORDS
                and word not in kc.LAG_WORDS
                and word not in kc.RA_WORDS
                and word not in kc.S11_WORDS
                and word not in kc.SCALE_WORDS
                and word not in kc.S12_WORDS
                and word not in kc.CNN_WORDS
                and word not in kc.PROGRAM_WORDS
                and word not in kc.RUN_WORDS
                and word not in (kc.DRAWN, kc.BESIDE)
            ):
                self.problems.add(where, f"tag {tag}: the word {word} needs a static arm")
                return
            declared.update(kc.word_settings(stage, word, None if m["depth"] is None else int(m["depth"])))
        built = builder.build(common + words)
        if len(built) != 1:
            self.problems.add(where, f"the line builds {len(built)} runs, expected 1")
            return
        cfg = built[0]
        if stage in kc.PAPER_STAGES or stage in kc.LAG_STAGES or stage in kc.RA_STAGES or stage in kc.S11_STAGES:
            self.check_paper_run(where, stage, mode, m, cfg, declared, builder)
            return
        if m["wisp"] or m["lag"] or m["beta1"] or m["goodspeed"] or m["fixed"] == "fcfs" or m["x"]:
            self.problems.add(where, f"tag {tag}: this arm or target rate belongs to the stages {', '.join(kc.PAPER_STAGES)}")
            return
        arm = "lift" if m["lift"] else "static"
        ref_lines = [line for line in self.reference[REFERENCE_ARM[arm]] if f":{REFERENCE_N} " in line + " "]
        if len(ref_lines) != 1:
            raise RuntimeError(f"reference file: expected one {REFERENCE_ARM[arm]} line at N = {REFERENCE_N}")
        ref_common = kc.strip_out_dir(self.reference[REFERENCE_COMMON[mode]][0]).split()
        ref = builder.build(ref_common + kc.split_words(ref_lines[0]))[0]
        self.check_declared(where, cfg, ref, declared, WHITELIST)
        self.note_models(where, cfg)
        self.check_layout(where, stage, mode, m, cfg)

    # --- runs with the settings of the rows of the paper ----------------------
    def check_paper_run(self, where: str, stage: str, mode: str, m, cfg: dict, declared: dict, builder: YamlBuilder) -> None:
        """declared: the settings that the words of the tag stand for."""
        p = self.problems
        n = int(m["n"])
        if stage in kc.CNN_STAGES:
            self.note_models(where, cfg)
        is_lag_stage = stage in kc.LAG_STAGES
        is_ra_stage = stage in kc.RA_STAGES
        is_s11_stage = stage in kc.S11_STAGES
        is_smoke = stage in kc.LAG_SMOKE_STAGES or stage in kc.RA_SMOKE_STAGES or stage in kc.S11_SMOKE_STAGES or stage == kc.CNN_SMOKE
        is_dyn = stage in ("ra_fanout_dyn", "s11_dyn_fanout", "s11_dyn_native", "s11_dyn_native_cyc", "s11_g3_dynfair")
        use_train_layout = is_dyn or stage in (
            "ra_core_native", "ra_native_smoke", "s11_core_native64",
            "s11_gs_native128", "s11_llama_ra", "s11_dyn_native_cyc_smoke", kc.S12_LIMITS,
        ) or (
            stage == "s11_smoke" and (mode == "native" or "dynsmoke" in kc.tag_words(m))
        ) or (stage in kc.PLANS and kc.long_list(mode, kc.tag_words(m)))
        if m["lag"] and not (is_lag_stage or is_ra_stage or is_s11_stage):
            p.add(where, f"tag {m.group(0)}: lag arm belongs only to stages {', '.join(kc.LAG_STAGES + kc.RA_STAGES + kc.S11_STAGES)}")
            return
        if (m["beta1"] or m["goodspeed"]) and not (is_ra_stage or is_s11_stage):
            p.add(where, f"tag {m.group(0)}: this arm belongs only to stages {', '.join(kc.RA_STAGES + kc.S11_STAGES)}")
            return
        arm = (
            m["wisp"]
            or ("lag" if m["lag"] else "beta1" if m["beta1"] else "goodspeed" if m["goodspeed"]
                else "lift" if m["lift"] else f"{m['fixed']}_depth{m['depth']}")
        )
        # The stages in PLANNED_STAGES alone have other depths and target rates than the rows of the paper: exactly those of the arm
        # that the tag names. Their fixed depths are compared with the row at depth 4, the only one of the paper.
        s12_arm, tail = None, kc.PAPER_TAIL
        if stage in kc.PLANNED_STAGES:
            if m.group(0) not in kc.PLANNED_RUNS[stage]:
                return   # check_words has named the tag
            _, s12_arm = kc.PLANNED_RUNS[stage][m.group(0)]
            tail = s12_arm.tail
            if m["fixed"]:
                arm = f"{m['fixed']}_depth{kc.PAPER_DEPTH}"
        x = kc.paper_x(mode, n, arm)
        if x is None:
            p.add(where, f"no row of the paper at N = {n} with mode {mode}")
            return
        if s12_arm is not None:
            x = x if s12_arm.x is None else s12_arm.x
        elif m["x"]:    # an arm at its second target rate, which for lift can depend on the stage
            if is_s11_stage and arm == "wisp_stop":
                x = kc.S11_WISP_TUNED_X.get((mode, n))
            elif is_s11_stage and arm == "lift":
                x = kc.S11_LIFT_CONST_X.get((mode, n))
            elif is_dyn and arm == "lift":
                x = kc.RA_LIFT_DYN_X.get((mode, n))
            elif (is_lag_stage or is_ra_stage) and arm == "lift":
                x = kc.LAG_LIFT_TUNED_X.get((mode, n))
            else:
                x = kc.second_x(mode, n, arm, stage)
            if x is None or m["x"] != f"{x:g}":
                p.add(where, f"tag says x = {m['x']}, the second target rate of this arm and load is {x}")
                return
        layout = kc.layout_for_n(n) if use_train_layout else kc.paper_layout_for_n(n)
        split = kc.SPLIT if use_train_layout else kc.PAPER_SPLIT
        ref_lines = self.paper_reference.get(kc.paper_reference_key(mode, arm), [])
        if len(ref_lines) != 1:
            p.add(where, f"no row of the paper for arm {arm} with mode {mode}")
            return
        place = " ".join([*(f"--set simulation.{k}={v}" for k, v in layout.items()), f"--tag reference --cells {x}:{n} --seeds 1"])
        ref_common = kc.strip_out_dir(self.reference[REFERENCE_COMMON[mode]][0]).split()
        ref = builder.build(ref_common + kc.split_words(ref_lines[0]) + place.split())[0]
        allowed = PAPER_WHITELIST | (PAPER_WHITELIST_WISP if m["wisp"] else set()) | set(declared)
        if m["lag"]:
            allowed |= {"controller.lag_rule"}
        if m["beta1"]:
            allowed |= {"controller.beta_fair_ra"}
        if is_smoke or is_dyn or stage in kc.PLANS:
            allowed |= {"experiment.warmup_seconds", "capacity_search.warmup_seconds", "experiment.measurement_seconds"}
        if use_train_layout:
            allowed |= {"dataset.split"}
        if s12_arm is not None:
            allowed |= {"controller.gamma_choices", "simulation.gamma_max"} | ({"controller.fixed_gamma"} if m["fixed"] else set())
        for name in diff_keys(cfg, ref):
            if name not in allowed:
                p.add(where, f"{name} = {flatten(cfg).get(name, '<absent>')!r}, "
                             f"row of the paper: {flatten(ref).get(name, '<absent>')!r}")
        window = kc.run_window(stage, kc.tag_words(m)) if stage in kc.PLANNED_STAGES else \
            kc.SMOKE_WINDOW if is_smoke else kc.DYN_WINDOW if is_dyn else kc.WINDOW
        expected = {
            "dataset.name": "gsm8k", "dataset.split": split, "dataset.max_new_tokens": kc.MAX_NEW_TOKENS,
            "simulation.num_clients": n, "simulation.seed": int(m["seed"]), "simulation.min_interactivity_tps": x,
            "simulation.require_full_catalog": True, "simulation.nested_population": True,
            "experiment.warmup_seconds": window["warmup_seconds"],
            "experiment.measurement_seconds": window["measurement_seconds"],
            "controller.policy": (
                "wisp" if m["wisp"] else "goodspeed_orig" if m["goodspeed"]
                else "capacity_dpp" if (m["lift"] or m["lag"] or m["beta1"]) else "fixed_gamma"
            ),
            "verification_batching.scheduler": (
                "wisp" if m["wisp"] else "fcfs" if (m["fixed"] == "fcfs" or m["goodspeed"]) else "capacity_knapsack"
            ),
            "verification_batching.dispatch_mode": "continuous",
            "verification_batching.verify_token_budget": kc.PAPER_BUDGET,
            "verification_batching.max_batch_size": kc.PAPER_BATCH_LIMIT,
            **{f"simulation.{k}": v for k, v in layout.items()},
        }
        if m["lag"]:
            expected["controller.lag_rule"] = True
        elif is_lag_stage or is_ra_stage or is_s11_stage:
            expected["controller.lag_rule"] = "<absent>"
        if m["beta1"]:
            expected["controller.beta_fair_ra"] = True
        elif is_ra_stage or is_s11_stage:
            expected["controller.beta_fair_ra"] = "<absent>"
        if m["fixed"]:
            expected["controller.fixed_gamma"] = int(m["depth"])
        expected |= {f"verification_batching.{k}": "<absent>" for k in ("wisp_service_ms", "wisp_batch_time_ms", "wisp_stop")}
        if m["wisp"]:
            expected |= {"verification_batching.wisp_service_ms": kc.WISP_FULL_BATCH_MS[mode],
                         "verification_batching.wisp_batch_time_ms": kc.WISP_BATCH_TIME_MS[mode],
                         "verification_batching.wisp_stop": m["wisp"] == "wisp_stop"}
        expected |= declared
        if s12_arm is not None:
            expected |= {"controller.gamma_choices": list(range(s12_arm.largest + 1)), "simulation.gamma_max": s12_arm.largest}
        native = mode == "native"
        expected["models.target_native_tail"] = tail if native else "<absent>"
        have = flatten(cfg)
        for name, value in expected.items():
            found = have.get(name, "<absent>")
            if found != value or isinstance(found, bool) != isinstance(value, bool):
                p.add(where, f"{name} = {found!r}, expected {value!r}")
        if stage in kc.LAG_SMOKE_STAGES:
            allowed_seeds = kc.LAG_SMOKE_SEEDS
        elif stage in kc.LAG_EVAL_STAGES:
            allowed_seeds = kc.LAG_EVAL_SEEDS
        elif stage in kc.RA_SMOKE_STAGES:
            allowed_seeds = kc.RA_SMOKE_SEEDS
        elif stage in ("ra_wisp_diag", "ra_fanout_dyn"):
            allowed_seeds = kc.RA_DIAG_SEEDS
        elif is_ra_stage:
            allowed_seeds = kc.RA_EVAL_SEEDS
        elif stage in kc.S11_SMOKE_STAGES:
            allowed_seeds = kc.S11_SMOKE_SEEDS
        elif stage in ("s11_dyn_fanout", "s11_dyn_native", "s11_dyn_native_cyc", "s11_llama_ra"):
            allowed_seeds = kc.S11_DYN_SEEDS
        elif stage in ("s11_g1_fanout40", "s11_g2_fanout64"):
            allowed_seeds = kc.S11_G12_SEEDS
        elif stage == "s11_g3_dynfair":
            allowed_seeds = kc.S11_G3_SEEDS
        elif stage in kc.PLANNED_STAGES:
            allowed_seeds = tuple(seed for seeds in kc.JOB_SEEDS[stage].values() for seed in seeds)
        elif is_s11_stage:
            allowed_seeds = kc.S11_EVAL_SEEDS
        else:
            allowed_seeds = (1, 2, 3)
        if int(m["seed"]) not in allowed_seeds or m["repeat"]:
            seed_desc = ", ".join(str(s) for s in allowed_seeds)
            p.add(where, f"seeds are {seed_desc}, each once")
        if m["tail"] != (str(tail) if native else None):
            p.add(where, f"tag tail {m['tail']}: native runs have tail {tail}, fan-out runs none")
        if (have.get("models.target_verify_mode") == "v1_native") != native:
            p.add(where, f"{mode} run with verify mode {have.get('models.target_verify_mode')}")
        catalog = layout["questions_per_client"] * layout["population_n_max"]
        rows = self.rows(split, cfg["dataset"])
        if catalog > rows:
            p.add(where, f"catalog of {catalog} prompts, split {kc.split_name(cfg['dataset']['name'], split)} has {rows}")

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
    ap.add_argument("--split-rows", help="rows per split instead of the dataset cache: N, or train=N,test=M,cnn_dailymail/test=K")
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
    for note in pf.notes:
        print(note)
    for problem in pf.problems:
        print(f"!! {problem}")
    if pf.problems or pf.checked == 0:
        print(f"PREFLIGHT FAILED: {len(pf.problems)} problem(s) in {pf.checked} run(s)")
        return 1
    print(f"PREFLIGHT OK ({pf.checked} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
