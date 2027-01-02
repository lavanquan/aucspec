"""Unit and dry-run integration tests for s25 (isolated 32B N=128 + Cell D stateless up to g=16)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT_DIR), str(KIT_DIR.parent / "s22"), str(KIT_DIR.parent / "s19")]
import s25_common as s25  # noqa: E402


def test_lists_match_definition():
    lists = s25.job_lists()
    assert len(lists["first.txt"]) == 1
    assert len(lists["m3.txt"]) == 5
    assert sum(len(lists[f"32b_{i}.txt"]) for i in range(1, 6)) == 5
    for name, lines in lists.items():
        path = s25.LISTS_DIR / name
        assert path.exists(), f"missing {path}"
        actual = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert actual == [ln.text() for ln in lines]


def test_cell_d_patches_and_all_seven_arms():
    sys.path.insert(0, str(KIT_DIR.parent / "s18"))
    import cell_d_loop  # noqa: E402
    import ordinary_decoding as od  # noqa: E402
    import placement_loop as pl  # noqa: E402
    import s19_common as s19  # noqa: E402
    import step_timing as st  # noqa: E402

    cell_d_loop.install_patches()
    assert st.DRAFTS == 16
    for seed in (5200, 5201, 5202, 5203, 5204, 5205):
        arms = s19.arms_for("today", 64, "kind", seed, all_arms=True)
        assert set(arms) == set(s25.CELL_D_ARMS)
        assert len(arms) == 7

    # Run pl.drafted_loop on server12 and clients16 (the two new max lengths) at N=64
    clk = [0.0]

    def timer():
        clk[0] += 0.01
        return clk[0]

    class _MockTarget:
        end_token_ids = frozenset({2})
        def __init__(self): self._open = {}
        def set_drafts(self, d): self.drafts = d
        def reset_prefix_cache(self): return True
        def preempted(self): return 0
        def unfinished(self): return len(self._open)
        def close(self, keys):
            for k in keys: self._open.pop(k, None)
        def step_all(self, new_q, checks):
            out = {}
            for k, p, lim in new_q:
                self._open[k] = 1
                out[k] = ([10], " a", False, None, 0)
            for k, ctx, d, rem in checks:
                toks = list(d[:max(1, len(d) - 1)]) + [20]
                self._open[k] = self._open.get(k, 0) + len(toks)
                done = self._open[k] >= 40
                if done: self._open.pop(k, None)
                out[k] = (toks, " x" * len(toks), done, "stop" if done else None, 0)
            return out

    class _MockDraft:
        def preempted(self): return 0
        def unfinished(self): return 0
        def close(self, keys): pass
        def draft_round(self, items, drafts, t):
            return {k: [30 + i for i in range(drafts)] for k, _ in items}, 0.1, 0.2, 0.2, drafts

    profile = s19.CLIENT_PROFILES["kind"]
    for arm in ("server12", "clients16"):
        placement, drafts = s19.arm_spec(arm)
        tgt = _MockTarget()
        prompts = [
            pl.ClientPrompts([(f"p-{c}-{j}", [5] * 32) for j in range(40)], pl.SharedReserve([]))
            for c in range(64)
        ]
        log = pl.drafted_loop(
            tgt, _MockDraft(), placement, drafts, profile, prompts, 40,
            lambda c, r, t, s: None, timer, od.CollectionLog(), end_ms=500.0,
        )
        tgt.close(log.open_ids)
        assert tgt.unfinished() == 0
        assert len(log.rounds) > 0 and len(log.token_id) > 0
        assert not log.problems


def test_preflight_gate_and_env_invariants(monkeypatch, tmp_path):
    import preflight_s25  # noqa: E402
    import s22_common as s22  # noqa: E402

    monkeypatch.setattr(s22, "heads_dir", lambda: tmp_path)
    monkeypatch.setattr(s22, "head_problem", lambda name, folder: None if folder == tmp_path / name else "wrong path")
    assert preflight_s25.preflight() == 0

    res = subprocess.run(
        [sys.executable, str(KIT_DIR / "preflight_s25.py"), "--gate", "--base", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode != 0 and "GATE CLOSED" in res.stderr

    slots_txt = (KIT_DIR / "run_slots.sh").read_text(encoding="utf-8")
    assert "VLLM_USE_V1=1" in slots_txt
    assert "VLLM_ENABLE_V1_MULTIPROCESSING=0" in slots_txt
    assert 'ROCR_VISIBLE_DEVICES="$DEV"' in slots_txt
    assert 'HIP_VISIBLE_DEVICES="$DEV"' not in slots_txt
