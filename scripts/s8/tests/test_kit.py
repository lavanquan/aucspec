"""CPU tests of the s8 run kit: preflight, launcher, packaging, agreement alignment.

  uv run --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import package_runs as pr  # noqa: E402
import s8_common as kc  # noqa: E402

PREFLIGHT = [sys.executable, str(KIT / "preflight.py")]
SHELL_SCRIPTS = ["seq_slots_s8.sh", "submit_s8.sh", "python_env_s8.sh"]
# words that must never appear as a field of sanity.txt (red line: layout only)
OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted", "questions_done",
                 "questions_completed", "tokens_per", "throughput", "latency")


def run_preflight(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(PREFLIGHT + list(args), capture_output=True, text=True, cwd=str(REPO),
                          env={**os.environ, **(env or {})}, check=False)


# --- preflight ---------------------------------------------------------------

def test_preflight_passes_on_every_shipped_list():
    r = run_preflight("--split-rows", "7473")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "PREFLIGHT OK (81 runs)"


def test_shipped_lists_follow_the_stage_table():
    jobs = kc.read_stages()
    tags = {}
    for job in jobs:
        for name in (job.list_a, job.list_b):
            if name:
                tags.setdefault(job.stage, []).extend(
                    kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / name))
    assert {s: len(t) for s, t in tags.items()} == {
        "smoke": 1, "agreement": 2, "tailcheck": 2, "loadsweep": 16, "fanout_batchlog": 6,
        "depthpair": 6, "depthgrid": 48}
    assert tags["loadsweep"][0].endswith("_repeat")          # the repeat run opens list A
    first_b = kc.read_list(kc.LISTS_DIR / "loadsweep_1B.txt")[0]
    assert "_n56_" in kc.tag_of(kc.split_words(first_b))     # with a busy companion from the start
    for name in ("loadsweep_1A.txt", "loadsweep_1B.txt"):     # the long N = 96 runs start early in both
        order = [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / name)]
        assert all(i < 3 for i, t in enumerate(order) if "_n96_" in t), order
        assert "_n8_" in order[-1], order                            # a short run ends each slot
    loads = sorted({int(kc.TAG_RE.match(t)["n"]) for t in tags["loadsweep"] if not t.endswith("_repeat")})
    assert loads == [8, 32, 48, 56, 96]
    assert sorted(int(kc.TAG_RE.match(t)["tail"]) for t in tags["tailcheck"]) == [8, 16]
    assert [g.gate for g in jobs if g.stage in ("smoke", "agreement", "tailcheck")] == ["open"] * 3
    assert all(g.gate == "go" for g in jobs if g.stage not in ("smoke", "agreement", "tailcheck"))


def test_dropped_common_flag_fails(tmp_path):
    src = (REPO / "scripts/s7/seq_slots_wt_native.sh").read_text(encoding="utf-8")
    flag = " --set verification_batching.causal_release_bound=true"
    assert flag in src
    doctored = tmp_path / "launcher.sh"
    doctored.write_text(src.replace(flag, ""), encoding="utf-8")
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck",
                      env={"S8_TEST": "1", "S8_NATIVE_LAUNCHER": str(doctored)})
    assert r.returncode == 1
    assert "verification_batching.causal_release_bound" in r.stdout


def _lists_with(tmp_path: Path, name: str, edit) -> Path:
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path = lists / name
    lines = kc.read_list(path)
    lines[0] = edit(lines[0])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lists


BROKEN = {
    "a COMMON flag overridden": ("tailcheck_1A.txt", lambda s: s + " --set verification_batching.server_queue_work=none"),
    "old questions per client": ("tailcheck_1A.txt", lambda s: s.replace("questions_per_client=116", "questions_per_client=20")),
    "test split": ("tailcheck_1A.txt", lambda s: s.replace("dataset.split=train", "dataset.split=test")),
    "no full-catalog key": ("tailcheck_1A.txt", lambda s: s.replace(" --set simulation.require_full_catalog=true", "")),
    "wrong x": ("tailcheck_1A.txt", lambda s: s.replace("--cells 9.0:64", "--cells 9.5:64")),
    "tag and tail disagree": ("tailcheck_1A.txt", lambda s: s.replace("target_native_tail=8", "target_native_tail=16")),
    "three seeds on one line": ("tailcheck_1A.txt", lambda s: s.replace("--seeds 1", "--seeds 1,2,3")),
    "window changed": ("tailcheck_1A.txt", lambda s: s + " --measurement-seconds 60"),
    "tail too short for the depth": ("depthpair_1B.txt",
                                     lambda s: s.replace("target_native_tail=16", "target_native_tail=8").replace("tail16", "tail8")),
    "depth outside the depth set": ("tailcheck_1A.txt",
                                    lambda s: s.replace("fixed_gamma=4", "fixed_gamma=8").replace("depth4", "depth8")),
    "scheduler changed": ("tailcheck_1A.txt", lambda s: s.replace("scheduler=capacity_knapsack", "scheduler=fcfs")),
    "out-dir in the line": ("tailcheck_1A.txt", lambda s: s + " --out-dir results/x"),
    "shell syntax in the line": ("tailcheck_1A.txt", lambda s: s + " $(true)"),
    "agreement prompt count": ("agreement_1A.txt", lambda s: s.replace("7424", "7000")),
}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_broken_line_fails(tmp_path, case):
    name, edit = BROKEN[case]
    stage = name.rsplit("_", 1)[0]
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1, case + "\n" + r.stdout
    assert "PREFLIGHT FAILED" in r.stdout


def test_short_split_fails():
    r = run_preflight("--split-rows", "train=1319,test=1319", "--stage", "tailcheck")
    assert r.returncode == 1
    assert "catalog of 7424 prompts, split train has 1319" in r.stdout


def test_unknown_stage_fails():
    r = run_preflight("--split-rows", "7473", "--stage", "nosuchstage")
    assert r.returncode == 1


# --- shell scripts -----------------------------------------------------------

@pytest.mark.parametrize("name", SHELL_SCRIPTS)
def test_shell_syntax(name):
    r = subprocess.run(["bash", "-n", str(KIT / name)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_print_common_strips_the_out_dir():
    for mode in ("native", "fanout"):
        r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "--print-common", mode],
                           capture_output=True, text=True, check=True)
        common = r.stdout.strip()
        assert common.startswith("--config configs/") and "--out-dir" not in common and "$" not in common
        ref = kc.strip_out_dir(kc.read_reference()[f"common_{mode}"][0])
        assert common == ref  # today the public COMMON equals the 9 December one


FAKE_SMOKE = r"""#!/bin/bash
# stand-in for scripts/run_v2_smoke.sh: records its arguments, prints an outcome line, writes a summary
out=""; tag=""; prev=""
for a in "$@"; do [ "$prev" = --out-dir ] && out=$a; [ "$prev" = --tag ] && tag=$a; prev=$a; done
echo "ARGS $*"
echo "ENV VLLM_USE_V1=$VLLM_USE_V1 ROCR=$ROCR_VISIBLE_DEVICES"
echo 'SMOKE {"min_rate_tps": 11.9, "goodput_tps": 760.0, "mean_batch": 21.0}'
code=0; case "$tag" in *fail*) code=3 ;; esac
mkdir -p "$out"; printf '[\n {\n  "exit": %s,\n  "goodput_tps": 760.0\n }\n]' "$code" > "$out/smoke_summary.json"
echo "=== V2_SMOKE_DONE exit=0 ==="
"""


def _fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts/s7").mkdir(parents=True)
    shutil.copy2(REPO / "scripts/s7/seq_slots_wt_native.sh", repo / "scripts/s7/")
    (repo / "scripts/run_v2_smoke.sh").write_text(FAKE_SMOKE, encoding="utf-8")
    (repo / "a.txt").write_text("--set x=1 --tag run_ok_s1\n--set x=2 --tag run_fail_s2\n", encoding="utf-8")
    (repo / "b.txt").write_text("--set x=3 --tag run_ok_s3\n--set y=[cuda:1] --tag run_noglob_s4\n", encoding="utf-8")
    (repo / "y=c").write_text("glob bait\n", encoding="utf-8")
    return repo


def _launch(repo: Path, *lists: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1", "S8_SLOT_STAGGER": "0"}
    return subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", *lists],
                          capture_output=True, text=True, env=env, check=False)


def test_launcher_prints_exit_codes_only(tmp_path):
    repo = _fake_repo(tmp_path)
    r = _launch(repo, "a.txt", "b.txt")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[-1] == "=== SEQ_SLOTS_S8_DONE ==="
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+ exit=\d+", line) for line in lines[:-1]), lines
    assert sorted(lines[:-1]) == ["run_fail_s2 exit=3", "run_noglob_s4 exit=0", "run_ok_s1 exit=0", "run_ok_s3 exit=0"]
    assert "goodput" not in r.stdout + r.stderr and "SMOKE" not in r.stdout + r.stderr
    log = (repo / "out/runs/run_ok_s1.log").read_text(encoding="utf-8")
    assert "SMOKE" in log  # the outcome stays in the run log
    common = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "--print-common", "native"],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert f"ARGS {common} --set x=1 --tag run_ok_s1 --out-dir out/runs/run_ok_s1" in log
    assert "ENV VLLM_USE_V1=1 ROCR=0,1,2,3" in log
    assert "--set y=[cuda:1]" in (repo / "out/runs/run_noglob_s4.log").read_text(encoding="utf-8")
    assert "ROCR=4,5,6,7" in (repo / "out/runs/run_ok_s3.log").read_text(encoding="utf-8")
    meta = pr.read_keyvalues(repo / "out/runs/run_fail_s2.meta")
    assert meta["exit"] == "3" and meta["slot"] == "A" and meta["job"] == "4242"
    slot = (repo / "out/logs/run_meta_4242_B.txt").read_text(encoding="utf-8")
    assert "other_tags=run_ok_s1 run_fail_s2" in slot and "commit=" in slot


def test_launcher_never_overwrites_a_run(tmp_path):
    repo = _fake_repo(tmp_path)
    assert _launch(repo, "a.txt").returncode == 0
    r = _launch(repo, "a.txt")
    assert sorted(r.stdout.strip().splitlines()[:-1]) == ["run_fail_s2 exit=97", "run_ok_s1 exit=97"]


def test_launcher_rejects_an_absolute_outdir(tmp_path):
    repo = _fake_repo(tmp_path)
    env = {**os.environ, "AUCSPEC_REPO": str(repo)}
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", str(tmp_path / "out"), "a.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 2


def test_submit_refuses_a_go_stage_without_go(tmp_path):
    env = {**os.environ, "AUCSPEC_REPO": str(REPO)}
    r = subprocess.run(["bash", str(KIT / "submit_s8.sh"), "loadsweep"], capture_output=True, text=True,
                       env=env, check=False)
    assert r.returncode == 2 and "go message" in r.stderr


# --- packaging ---------------------------------------------------------------

PROMPTS = [f"prompt {i}" for i in range(12)]
QPC, N = 3, 2


def _rounds(tag_depth: int = 4) -> pd.DataFrame:
    """Two clients, each three questions of 10 tokens, depth 4 with the last-round cut."""
    rows = []
    for cid in range(N):
        t = 30000.0 + cid
        for q in range(QPC):
            idx = cid * QPC + q
            generated, rid = 0, 0
            while generated < 10:
                gamma = min(tag_depth, 10 - generated - 1)
                useful = min(gamma + 1, 10 - generated)
                generated += useful
                t += 1000.0
                rows.append({
                    "client_id": cid, "sample_id": f"gsm8k-train-{idx}", "prompt": PROMPTS[idx], "round_id": rid,
                    "population_fingerprint": "fp1", "verification_batch_id": len(rows),
                    "verification_batch_size": 2, "verification_batch_token_cost": 10,
                    "verification_batch_service_ms": 100.0, "verification_batch_measured_service_ms": 100.0,
                    "selected_gamma": tag_depth, "gamma": gamma, "accepted_length": gamma,
                    "acceptance_right_censored": False, "useful_tokens": useful,
                    "generated_for_sample": generated, "max_new_tokens": 10, "reached_eos": False,
                    "draft_latency_ms": 1.0, "upload_ms": 1.0, "download_ms": 1.0, "server_arrival_ms": t - 5,
                    "batch_ready_ms": t - 4, "batch_start_ms": t - 3, "verify_finish_ms": t - 2,
                    "client_receive_ms": t, "wall_clock_time_ms": t, "rtt_ms": 20.0 + cid,
                    "draft_tokens_per_second": 40.0, "draft_fixed_latency_ms": 10.0,
                    "experiment_warmup_end_ms": 30000.0, "experiment_measurement_end_ms": 150000.0,
                    "in_measurement_window": True, "committed_token_ids": "[1, 2]",
                    "proposed_token_ids": "[1]", "committed_text": "x", "goodput_like_extra": 1,
                })
                rid += 1
    return pd.DataFrame(rows)


def _fake_stage(tmp_path: Path, stage: str, tags: list[str], df: pd.DataFrame | None = None) -> tuple[Path, Path, Path]:
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "x_1A.txt").write_text("".join(f"--tag {t}\n" for t in tags), encoding="utf-8")
    stages = tmp_path / "stages.txt"
    stages.write_text(f"{stage} 1 native 01:00:00 open x_1A.txt -\n", encoding="utf-8")
    outdir = tmp_path / "out"
    (outdir / "logs").mkdir(parents=True)
    (outdir / "logs/run_meta_7_A.txt").write_text(
        "commit=abc\njob=7\nslot=A\nstatus_rc=0\nstatus_short_begin\nstatus_short_end\n", encoding="utf-8")
    for i, tag in enumerate(tags):
        _write_raw(outdir / "runs" / tag, tag, df)
        (outdir / "runs" / tag / "smoke_summary.json").write_text('[{"exit": 0}]', encoding="utf-8")
        (outdir / "runs" / f"{tag}.log").write_text("SMOKE goodput\n", encoding="utf-8")
        (outdir / "runs" / f"{tag}.meta").write_text(
            f"tag={tag}\njob=7\nslot=A\nnode=n1\nstart_epoch={100 * i}\nend_epoch={100 * i + 50}\nexit=0\n",
            encoding="utf-8")
    return stages, lists, outdir


def _write_raw(run_dir: Path, tag: str, df: pd.DataFrame | None = None) -> None:
    """The files a v2_smoke run leaves in its out-dir: rounds CSV, run YAML, summary."""
    m = kc.TAG_RE.match(tag)
    raw = run_dir / "raw"
    raw.mkdir(parents=True)
    cfg = {"simulation": {"num_clients": N, "seed": 1, "questions_per_client": QPC, "population_n_max": N,
                          "require_full_catalog": True},
           "dataset": {"name": "gsm8k", "split": "train"},
           "models": {"target_verify_mode": "v1_native", "target_native_tail": 8},
           "controller": {"policy": "fixed_gamma", "fixed_gamma": int(m["depth"]) if m else 4}}
    (raw / "label.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (df if df is not None else _rounds()).to_csv(raw / "label.csv", index=False)
    (raw / "label_artifacts").mkdir()
    (raw / "label_artifacts/summary.json").write_text('{"goodput": 1}', encoding="utf-8")


def _package(tmp_path, stage, tags, df=None, population=None):
    stages, lists, outdir = _fake_stage(tmp_path, stage, tags, df)
    dest = tmp_path / "packages"
    status = pr.package_stage(stage, outdir, dest, population, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    return status, dest


def _members(tarball: Path) -> dict[str, bytes]:
    with tarfile.open(tarball) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def _sanity(members: dict[str, bytes], tag: str, stage: str, group: str = "all") -> dict[str, str]:
    text = members[f"s8_{stage}_{group}/{tag}/sanity.txt"].decode()
    return dict(line.split("=", 1) for line in text.splitlines())


def test_package_reduces_and_seals(tmp_path, capsys):
    tag = "native_static_depth4_n64_tail8_s1"
    status, dest = _package(tmp_path, "tailcheck", [tag])
    assert status == 0
    tarball = dest / "s8_tailcheck_all.tar.gz"
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    assert (dest / "s8_tailcheck_all.tar.gz.sha256").read_text().split()[0] == digest
    members = _members(tarball)
    prefix = f"s8_tailcheck_all/{tag}/"
    for name in ("rounds_reduced.csv.gz", "sanity.txt", "run.log", "run.meta", "run.yaml",
                 "summary.json", "smoke_summary.json"):
        assert prefix + name in members
    assert "s8_tailcheck_all/logs/run_meta_7_A.txt" in members
    reduced = pd.read_csv(gzip.open(io.BytesIO(members[prefix + "rounds_reduced.csv.gz"])))
    assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS
    assert set(reduced["N"]) == {N} and set(reduced["seed"]) == {1}
    out = capsys.readouterr().out.strip().splitlines()
    assert out[0] == f"{tag} packaged exit=0"
    assert out[1].startswith(f"wrote {tarball} sha256=")
    assert len(out) == 2


def test_sanity_is_layout_only(tmp_path):
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag])
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    for key in sanity:
        assert not any(word in key for word in OUTCOME_WORDS), key
    assert sanity["prompt_catalog_sha256"] == kc.prompt_catalog_sha256(PROMPTS[:N * QPC])
    assert sanity["rows_prompt_not_in_catalog"] == "0"
    assert sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "0"
    assert sanity["clients_catalog_ran_out"] == str(N)  # the synthetic clients finish their 3 questions
    assert sanity["clients_last_receive_over_5s_before_window_end"] == str(N)
    assert sanity["tail"] == "8" and sanity["split"] == "train" and sanity["tree_clean"] == "yes"
    assert sanity["commit"] == "abc" and sanity["population_fingerprint"] == "fp1"
    assert sanity["problems"] == "none"


def test_sanity_counts_a_wrong_depth(tmp_path):
    df = _rounds()
    df.loc[0, "gamma"] = 3
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], df=df)
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "1"


def test_sanity_counts_a_prompt_from_another_catalog(tmp_path):
    df = _rounds()
    df.loc[df["sample_id"] == "gsm8k-train-0", "prompt"] = "another prompt"
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], df=df)
    assert _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")["rows_prompt_not_in_catalog"] == "1"


def test_population_check(tmp_path):
    pop = tmp_path / "population.csv"
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 99.0], "dfix": [10.0, 10.0], "tau_d": [25.0, 25.0]}).to_csv(pop, index=False)
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], population=pop)
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["clients_checked"] == "2" and sanity["clients_param_mismatch"] == "1"
    assert sanity["clients_not_in_population_file"] == "0"


def test_loadsweep_repeat_run_is_packed_alone(tmp_path):
    tags = ["native_static_depth4_n16_tail8_s1_repeat", "native_static_depth4_n8_tail8_s1"]
    status, dest = _package(tmp_path, "loadsweep", tags)
    assert status == 0
    repeat = _members(dest / "s8_loadsweep_repeat.tar.gz")
    main = _members(dest / "s8_loadsweep_main.tar.gz")
    assert any(tags[0] in name for name in repeat) and not any(tags[1] in name for name in repeat)
    assert any(tags[1] in name for name in main) and not any(tags[0] in name for name in main)
    reduced = pd.read_csv(gzip.open(io.BytesIO(
        main[f"s8_loadsweep_main/{tags[1]}/rounds_reduced.csv.gz"])))
    assert "committed_token_ids" not in reduced.columns  # token ids only for the deeper-depth stages


def test_missing_run_and_existing_tarball(tmp_path, capsys):
    stages, lists, outdir = _fake_stage(tmp_path, "tailcheck", ["native_static_depth4_n64_tail8_s1"])
    (lists / "x_1A.txt").write_text("--tag native_static_depth4_n64_tail8_s1\n--tag native_static_depth4_n64_tail16_s1\n")
    dest = tmp_path / "packages"
    status = pr.package_stage("tailcheck", outdir, dest, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    assert status == 3
    assert "native_static_depth4_n64_tail16_s1 missing" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not overwritten"):
        pr.package_stage("tailcheck", outdir, dest, stages_file=stages, lists_dir=lists,
                         catalog_fn=lambda ds, count: PROMPTS[:count])


def test_missing_column_is_reported(tmp_path):
    df = _rounds().drop(columns=["batch_ready_ms"])
    status, dest = _package(tmp_path, "tailcheck", ["native_static_depth4_n64_tail8_s1"], df=df)
    assert status == 1
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), "native_static_depth4_n64_tail8_s1", "tailcheck")
    assert sanity["missing_columns"] == "batch_ready_ms"


# --- shared definitions and agreement ------------------------------------------------

def test_prompt_catalog_hash_definition():
    assert kc.prompt_catalog_sha256(["a", "é"]) == hashlib.sha256('["a","é"]'.encode()).hexdigest()


def test_catalog_index():
    assert kc.catalog_index("gsm8k-train-7423") == 7423
    with pytest.raises(ValueError):
        kc.catalog_index("gsm8k-train-x")


def test_layout_by_load():
    assert kc.layout_for_n(64) == {"questions_per_client": 116, "population_n_max": 64}
    assert kc.layout_for_n(96) == {"questions_per_client": 58, "population_n_max": 128}
    assert 116 * 64 == 58 * 128 == 7424 <= 7473


def test_draft_argmax_alignment():
    """The draft token at continuation position p is the argmax after context + continuation[:p]."""
    torch = pytest.importorskip("torch")
    from agreement_by_position import draft_argmax

    class NextIsPlusOne:
        def __call__(self, input_ids, use_cache, return_dict):
            vocab = 64
            logits = torch.full((1, input_ids.shape[1], vocab), -1.0)
            for i, t in enumerate(input_ids[0].tolist()):
                logits[0, i, (t + 1) % vocab] = 1.0
            return type("Out", (), {"logits": logits})()

    context, continuation = [5, 6, 7], [8, 9, 30, 31]
    assert draft_argmax(NextIsPlusOne(), "cpu", context, continuation) == [8, 9, 10, 31]
    assert draft_argmax(NextIsPlusOne(), "cpu", context, []) == []


def test_package_agreement_stage(tmp_path, capsys):
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "a_1A.txt").write_text("--split train --num-prompts 7424 --tag agreement_train\n", encoding="utf-8")
    stages = tmp_path / "stages.txt"
    stages.write_text("agreement 1 agreement 01:00:00 open a_1A.txt -\n", encoding="utf-8")
    outdir = tmp_path / "out"
    run = outdir / "runs" / "agreement_train"
    run.mkdir(parents=True)
    (run / "gsm8k_train_agreement_by_position.csv.gz").write_bytes(gzip.compress(b"split,pos\ntrain,0\n"))
    (run / "meta.json").write_text('{"split": "train", "num_prompts": 7424, "prompt_catalog_sha256": "h", '
                                   '"max_tokens": 192, "tree_clean": true}', encoding="utf-8")
    (outdir / "runs/agreement_train.log").write_text("wrote x\n", encoding="utf-8")
    (outdir / "runs/agreement_train.meta").write_text("tag=agreement_train\njob=1\nslot=A\nexit=0\n", encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage("agreement", outdir, dest, stages_file=stages, lists_dir=lists) == 0
    members = _members(dest / "s8_agreement_all.tar.gz")
    assert "s8_agreement_all/agreement_train/gsm8k_train_agreement_by_position.csv.gz" in members
    sanity = _sanity(members, "agreement_train", "agreement")
    assert sanity["num_prompts"] == "7424" and sanity["exit"] == "0" and sanity["problems"] == "none"


# --- clean-tree field in a real git repository ---------------------------------

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false"]


def _git_repo(path: Path) -> Path:
    subprocess.run(GIT + ["init", "-q", str(path)], check=True)
    subprocess.run(GIT + ["add", "-A"], cwd=path, check=True)
    subprocess.run(GIT + ["commit", "-q", "-m", "base"], cwd=path, check=True)
    return path


def test_status_pathspec_is_the_same_in_bash_and_python():
    assert kc.STATUS_PATHSPEC == ("--", ".", ":(exclude)results/s8")
    text = (KIT / "seq_slots_s8.sh").read_text(encoding="utf-8")
    assert "git status --short -- . ':(exclude)results/s8'" in text
    assert "results/s8" == kc.RESULTS_DIR


def test_tree_clean_ignores_only_the_kit_output(tmp_path):
    repo = tmp_path / "repo"
    (repo / "legacy/src").mkdir(parents=True)
    (repo / "legacy/src/mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "results").mkdir()
    (repo / "results/old.txt").write_text("tracked result\n", encoding="utf-8")
    _git_repo(repo)
    assert kc.git_tree_clean(repo) is True
    (repo / "results/s8/smoke/jobs").mkdir(parents=True)
    (repo / "results/s8/smoke/jobs/smoke_1_123.out").write_text("smoke exit=0\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is True                   # the kit's own output
    (repo / "legacy/src/stray.py").write_text("y = 2\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # an untracked module still shows
    (repo / "legacy/src/stray.py").unlink()
    (repo / "results/s8_other.txt").write_text("z\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # only results/s8 itself is left out
    (repo / "results/s8_other.txt").unlink()
    (repo / "legacy/src/mod.py").write_text("x = 3\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # a changed tracked file shows
    plain = tmp_path / "plain"
    plain.mkdir()
    assert kc.git_tree_clean(plain) == "unknown"            # not a repository: never reported clean


@pytest.mark.parametrize("stray", [False, True])
def test_tree_clean_reaches_sanity_from_a_real_launch(tmp_path, stray):
    """Slurm creates results/s8/<stage>/jobs/<job>.out before the launcher runs: the run must still
    read tree_clean=yes in sanity.txt, and a stray file elsewhere must read no."""
    repo = _git_repo(_fake_repo(tmp_path))
    out = "results/s8/tailcheck"
    (repo / out / "jobs").mkdir(parents=True)
    (repo / out / "jobs/tailcheck_1_4242.out").write_text("", encoding="utf-8")
    tag = "native_static_depth4_n64_tail8_s1"
    (repo / "c.txt").write_text(f"--set x=1 --tag {tag}\n", encoding="utf-8")
    subprocess.run(GIT + ["add", "c.txt"], cwd=repo, check=True)
    subprocess.run(GIT + ["commit", "-q", "-m", "list"], cwd=repo, check=True)
    if stray:
        (repo / "legacy").mkdir()
        (repo / "legacy/stray.py").write_text("y = 2\n", encoding="utf-8")
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1", "S8_SLOT_STAGGER": "0"}
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", out, "c.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.stdout.splitlines()[0] == f"{tag} exit=0", r.stdout + r.stderr
    _write_raw(repo / out / "runs" / tag, tag)
    lists = tmp_path / "lists"
    lists.mkdir()
    shutil.copy2(repo / "c.txt", lists / "c_1A.txt")
    stages = tmp_path / "stages.txt"
    stages.write_text("tailcheck 1 native 01:00:00 open c_1A.txt -\n", encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage("tailcheck", repo / out, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS[:count]) == 0
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["tree_clean"] == ("no" if stray else "yes")
    assert len(sanity["commit"]) == 40


@pytest.mark.parametrize("text, expected", [
    ("status_rc=0\nstatus_short_begin\nstatus_short_end\n", "yes"),
    ("status_rc=0\nstatus_short_begin\n?? stray.py\nstatus_short_end\n", "no"),
    ("status_rc=128\nstatus_short_begin\nfatal: not a git repository\nstatus_short_end\n", "unknown"),
    ("status_short_begin\nstatus_short_end\n", "unknown"),  # no exit code recorded
])
def test_slot_meta_tree_clean(tmp_path, text, expected):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/run_meta_7_A.txt").write_text("job=7\nslot=A\n" + text, encoding="utf-8")
    assert pr.slot_meta(tmp_path, "7", "A")["tree_clean"] == expected


def test_launcher_records_unknown_when_git_fails(tmp_path):
    """Outside a git repository the shell side must give what git_tree_clean gives: unknown."""
    repo = _fake_repo(tmp_path)
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1",
           "S8_SLOT_STAGGER": "0", "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0, r.stderr
    meta = pr.slot_meta(repo / "out", "4242", "A")
    assert meta["status_rc"] != "0"
    assert meta["tree_clean"] == "unknown" == kc.git_tree_clean(repo)


def test_test_hooks_need_s8_test(tmp_path):
    repo = _fake_repo(tmp_path)
    for var in ("S8_NATIVE_LAUNCHER", "S8_FANOUT_LAUNCHER", "S8_SLOT_STAGGER"):
        env = {k: v for k, v in os.environ.items() if k != "S8_TEST"}
        env.update({"AUCSPEC_REPO": str(repo), var: "x"})
        r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"],
                           capture_output=True, text=True, env=env, check=False)
        assert r.returncode == 2 and "test-only" in r.stderr, var
        assert not (repo / "out").exists()


def test_launcher_exports_match_9_december():
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck")
    assert r.returncode == 0
    import preflight as pf
    assert pf.launcher_exports("native") == {"export VLLM_USE_V1=1", "export VLLM_ENABLE_V1_MULTIPROCESSING=0"}
    assert pf.launcher_exports("fanout") == set()


def test_dropped_export_fails(tmp_path):
    src = (REPO / "scripts/s7/seq_slots_wt_native.sh").read_text(encoding="utf-8")
    doctored = tmp_path / "launcher.sh"
    doctored.write_text(src.replace("export VLLM_ENABLE_V1_MULTIPROCESSING=0\n", ""), encoding="utf-8")
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck",
                      env={"S8_TEST": "1", "S8_NATIVE_LAUNCHER": str(doctored)})
    assert r.returncode == 1
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" in r.stdout
