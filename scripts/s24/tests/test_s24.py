"""Unit, numerical PyTorch equivalence, and dry-run integration tests for s24 (M1 v2 + M2 N=128)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = KIT_DIR.parents[1]
sys.path[:0] = [str(KIT_DIR), str(KIT_DIR.parent / "s22"), str(KIT_DIR.parent / "s19")]
import s24_common as s24  # noqa: E402


def test_lists_match_definition():
    lists = s24.job_lists()
    assert len(lists["first.txt"]) == 3
    assert sum(len(lists[f"m1_{i}.txt"]) for i in range(1, 6)) == 40
    assert sum(len(lists[f"m2_{i}.txt"]) for i in range(1, 3)) == 10
    for name, lines in lists.items():
        path = s24.LISTS_DIR / name
        assert path.exists(), f"missing {path}"
        actual = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert actual == [ln.text() for ln in lines]


@pytest.mark.parametrize("target,clients,arms", [
    ("7b", 128, "pilot"),
    ("14b", 64, "pilot"),
    ("32b", 128, "pilot"),
])
def test_dry_run_pilots_all_three_regimes(tmp_path, target, clients, arms):
    out_dir = tmp_path / f"pilot_{target}_n{clients}_s5201"
    res = subprocess.run(
        [sys.executable, str(KIT_DIR / "head_loop.py"),
         "--target", target, "--clients", str(clients), "--seed", "5201",
         "--arms", arms, "--out-dir", str(out_dir), "--dry-run"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr + "\n" + (out_dir / "check.txt").read_text(encoding="utf-8")
    assert (out_dir / "check.txt").read_text(encoding="utf-8").startswith("OK")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["arms"].keys()) == set(s24.PILOT_ARMS)
    for arm, info in meta["arms"].items():
        assert info["floor_tok_s"] > 0.0
        assert (out_dir / arm / "tokens.csv.gz").exists()
        assert (out_dir / arm / "rounds.csv.gz").exists()


def test_gate_must_fail_when_pilot_missing(tmp_path):
    res = subprocess.run(
        [sys.executable, str(KIT_DIR / "preflight_s24.py"), "--gate", "--base", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode != 0
    assert "GATE CLOSED" in res.stderr


def test_preflight_env_and_code_invariants(monkeypatch, tmp_path):
    import preflight_s24  # noqa: E402
    import s22_common as s22  # noqa: E402

    monkeypatch.setattr(s22, "heads_dir", lambda: tmp_path)
    monkeypatch.setattr(s22, "head_problem", lambda name, folder: None if folder == tmp_path / name else "wrong path")
    assert preflight_s24.preflight() == 0

    slots_txt = (KIT_DIR / "run_slots.sh").read_text(encoding="utf-8")
    assert "VLLM_USE_V1=1" in slots_txt
    assert "VLLM_ENABLE_V1_MULTIPROCESSING=0" in slots_txt
    assert 'ROCR_VISIBLE_DEVICES="$DEV"' in slots_txt
    assert 'HIP_VISIBLE_DEVICES="$DEV"' not in slots_txt
    assert 'CUDA_VISIBLE_DEVICES="$DEV"' not in slots_txt

    loop_txt = (KIT_DIR / "head_loop.py").read_text(encoding="utf-8")
    assert '"legacy" / "src"' in loop_txt
    assert 'os.environ["PYTHONPATH"]' in loop_txt
    assert loop_txt.index("from edge_specsim.target_client import _hf_token") < loop_txt.index("from vllm import LLM")
    assert 'd_args["worker_extension_cls"] = "fast_head.FastHeadWorker"' in loop_txt
    assert "enable_prefix_caching=True" in loop_txt
    assert "cache_size = 2048" in loop_txt


def test_fast_head_cache_and_prefix_reconstruction_bit_exact():
    torch = pytest.importorskip("torch")
    import fast_head  # noqa: E402
    import head_model as hm  # noqa: E402

    torch.manual_seed(7)
    cfg = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "vocab_size": 128,
        "draft_vocab_size": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": 1,
    }
    shape = hm.Shape.of(cfg)
    tensors = {}
    for name, sz in shape.tensors().items():
        if name == "d2t":
            tensors[name] = torch.zeros(sz, dtype=torch.long)
        elif name == "t2d":
            t2d = torch.zeros(sz, dtype=torch.bool)
            t2d[:shape.draft_vocabulary] = True
            tensors[name] = t2d
        else:
            tensors[name] = torch.randn(sz, dtype=torch.float32) * 0.05
    emb = torch.randn(shape.vocabulary, shape.hidden, dtype=torch.float32) * 0.05
    head = hm.Head(shape, tensors, emb, torch.float32, torch.device("cpu"), places=256)

    # 1. Verify FastHeadCache on non-contiguous rows [0, 2, 4, 7] matches s22.HeadCache row-by-row bit-for-bit
    ref_cache = hm.HeadCache(head, rows=8, size=256)
    fast_cache = fast_head.FastHeadCache(head, rows=8, size=256)

    # Prime rows 0..7 identically with random prefixes
    init_states = torch.randn(8 * 20, 3 * shape.hidden)
    init_toks = [[(r * 7 + i) % 100 for i in range(20)] for r in range(8)]
    ref_cache.first_pass(list(range(8)), init_states, init_toks)
    fast_cache.first_pass(list(range(8)), init_states, init_toks)

    # Now advance NON-CONTIGUOUS subset [0, 2, 4, 7] with ragged lengths [1, 3, 2, 4]
    active_rows = [0, 2, 4, 7]
    lens = [1, 3, 2, 4]
    step_states = [torch.randn(L, 3 * shape.hidden) for L in lens]
    step_toks = [[(r * 13 + j) % 100 for j in range(L)] for r, L in zip(active_rows, lens)]

    fast_cache.first_pass(active_rows, torch.cat(step_states, dim=0), step_toks)
    fast_drafted = fast_cache.further_steps(5)

    ref_drafted = []
    for r, st_t, tk in zip(active_rows, step_states, step_toks):
        ref_cache.first_pass([r], st_t, [tk])
        ref_drafted.append(ref_cache.further_steps(5)[0])

    assert fast_drafted == ref_drafted, f"mismatch: {fast_drafted} != {ref_drafted}"

    # 2. Verify prefix-cache reconstruction (cached=0 vs cached=32 and cached=48 with diverging token at idx 48!)
    shared_prefix = [5 + (i % 40) for i in range(48)]
    prompt_a = shared_prefix + [90, 91, 92, 93, 94, 95, 96, 97]  # len 56
    prompt_b = shared_prefix + [80, 81, 82, 83, 84, 85]          # len 54, diverges at idx 48!
    first_a, first_b = 11, 12

    # True hidden states at layers 0,1,2: shared_prefix produces identical hidden states on positions 0..47!
    shared_h = [torch.randn(48, shape.hidden) for _ in range(3)]
    tail_a_h = [torch.randn(8, shape.hidden) for _ in range(3)]
    tail_b_h = [torch.randn(6, shape.hidden) for _ in range(3)]

    full_a = [torch.cat([s, t], dim=0) for s, t in zip(shared_h, tail_a_h)]
    full_b = [torch.cat([s, t], dim=0) for s, t in zip(shared_h, tail_b_h)]

    # Simulate round 0 (prompt_a uncached, cached=0) then round 1 (prompt_b cached=48 -> forward pass has ONLY tail_b_h!)
    prefix_blocks: dict[tuple[int, ...], torch.Tensor] = {}
    st_a, hits_a = fast_head.assemble_states_with_prefix_cache(
        full_a, {"req_a": (0, 56)},
        [("req_a", 0, 0, prompt_a[1:] + [first_a], prompt_a)],
        prefix_blocks,
    )
    assert hits_a == 0 and st_a.shape == (56, 3 * shape.hidden)
    assert len(prefix_blocks) == 3  # blocks at 16, 32, 48

    st_b_reconstructed, hits_b = fast_head.assemble_states_with_prefix_cache(
        tail_b_h, {"req_b": (0, 6)},
        [("req_b", 1, 0, prompt_b[1:] + [first_b], prompt_b)],
        prefix_blocks,
    )
    st_b_true = torch.cat(full_b, dim=-1)
    assert hits_b == 1
    assert torch.equal(st_b_reconstructed, st_b_true)

    # Confirm drafted tokens from reconstructed states match true uncached states BIT-FOR-BIT!
    c1 = fast_head.FastHeadCache(head, rows=2, size=256)
    c2 = fast_head.FastHeadCache(head, rows=2, size=256)
    c1.first_pass([0], st_b_reconstructed, [prompt_b[1:] + [first_b]])
    c2.first_pass([0], st_b_true, [prompt_b[1:] + [first_b]])
    assert c1.further_steps(5) == c2.further_steps(5)

    # 3. Verify high-cardinality 48-token prefix store (300 prompts sharing 46-token header) never overflows
    assert fast_head.MAX_PREFIX_TOKENS == 64
    assert fast_head.MAX_PREFIX_BLOCKS >= 16384
    base46 = [5 + (i % 40) for i in range(46)]
    big_blocks: dict[tuple[int, ...], torch.Tensor] = {}
    for idx in range(300):
        # 150 distinct 48-token prefixes, each seen twice (2nd time with cached=48!)
        pair = idx % 150
        p_ids = base46 + [200 + pair, 500 + pair] + [900 + idx, 901 + idx, 902 + idx, 903 + idx]
        if idx < 150:
            if idx == 0:
                # Completely uncached (cached=0)
                h = [torch.randn(52, shape.hidden) for _ in range(3)]
                fast_head.assemble_states_with_prefix_cache(
                    h, {"q": (0, 52)}, [("q", 0, 0, p_ids[1:] + [1], p_ids)], big_blocks
                )
            else:
                # First 32 tokens cached (cached=32), novel block at offset 32 (tokens 32..47)
                h = [torch.randn(20, shape.hidden) for _ in range(3)]
                fast_head.assemble_states_with_prefix_cache(
                    h, {"q": (0, 20)}, [("q", 0, 0, p_ids[1:] + [1], p_ids)], big_blocks
                )
        else:
            # Second time seeing same 48-token prefix -> cached=48!
            h = [torch.randn(4, shape.hidden) for _ in range(3)]
            assembled, hits = fast_head.assemble_states_with_prefix_cache(
                h, {"q": (0, 4)}, [("q", 0, 0, p_ids[1:] + [1], p_ids)], big_blocks
            )
            assert hits == 1 and assembled.shape == (52, 3 * shape.hidden)
    assert len(big_blocks) == 2 + 150  # 2 shared blocks (0..15, 16..31) + 150 offset-32 blocks
