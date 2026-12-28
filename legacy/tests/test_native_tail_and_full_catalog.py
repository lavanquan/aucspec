"""CPU-only tests of two opt-in keys: models.target_native_tail (the tail of
the v1_native verify patch, default 8) and simulation.require_full_catalog
(refuse a run whose prompt catalog is short, default off).

torch / transformers / vllm are stubbed when missing. Every stub and every
module imported under a stub is removed again after each test, so the
collection of the other test modules is the same with or without this file.
"""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.util
import inspect
import sys
import types
import warnings
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

LEGACY = Path(__file__).resolve().parents[1]
REPO = LEGACY.parent
TARGET_CLIENT = LEGACY / "src" / "edge_specsim" / "target_client.py"

CALL_SITES = [
    "legacy/src/edge_specsim/simulator.py",
    "legacy/scripts/probe_verifier_cache.py",
    "legacy/scripts/profile_target.py",
    "legacy/scripts/trace_sample.py",
    "legacy/scripts/validate_correctness.py",
    "scripts/collect_trace.py",
    "scripts/s7/native_check.py",
    "scripts/s18/step_timing.py",
]
PASSES_TAIL = {"legacy/src/edge_specsim/simulator.py", "scripts/s18/step_timing.py"}


class _Blocks:
    def __init__(self, groups):
        self.blocks = tuple(tuple(g) for g in groups)


class _KVCacheManager:
    block_size = 16

    def get_computed_blocks(self, request):
        n_blocks = request.cached_tokens // self.block_size
        return _Blocks([list(range(n_blocks))]), n_blocks * self.block_size


class _Rows(list):
    """A list with the .shape[0] of a tensor, enough for the patch."""

    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, item):
        out = super().__getitem__(item)
        return _Rows(out) if isinstance(item, slice) else out


_Tensors = namedtuple("_Tensors", "token_ids logprobs ranks")


class _LogprobsProcessor:
    def _update_prompt_logprobs(self, tensors):
        self.prompt_logprobs.extend(list(tensors[1]))


def _module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return mod


def _is_installed(top: str) -> bool:
    """True for a real package; False when absent or when only another test's
    stub (a module without __file__) stands in sys.modules."""
    if top in sys.modules:
        return getattr(sys.modules[top], "__file__", None) is not None
    return importlib.util.find_spec(top) is not None


def _install_stubs() -> None:
    """Stub the GPU stack where it is missing (fresh stubs, replacing any other
    test's stubs until the test ends); always stub the vLLM V1 internals that
    the native patch rewrites, so no real class is touched."""
    missing = {top for top in ("torch", "transformers", "vllm") if not _is_installed(top)}
    for name in ("torch", "transformers", "transformers.models", "transformers.models.auto",
                 "transformers.models.auto.configuration_auto", "vllm", "vllm.inputs"):
        if name.split(".")[0] in missing:
            sys.modules[name] = _module(name)
    if "transformers" in missing:
        tr = sys.modules["transformers"]
        for attr in ("AutoConfig", "AutoTokenizer", "AutoModelForCausalLM", "DynamicCache"):
            setattr(tr, attr, object)
        sys.modules["transformers.models.auto.configuration_auto"].CONFIG_MAPPING = SimpleNamespace(
            register=lambda *a, **k: None)
    if "vllm" in missing:
        vllm = sys.modules["vllm"]
        vllm.LLM = object
        vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)
        sys.modules["vllm.inputs"].TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    kvm = _module("vllm.v1.core.kv_cache_manager")
    kvm.KVCacheManager = type("KVCacheManager", (_KVCacheManager,), {})
    lp = _module("vllm.v1.engine.logprobs")
    lp.LogprobsProcessor = type("LogprobsProcessor", (_LogprobsProcessor,), {})
    sys.modules["vllm.v1"] = _module("vllm.v1")
    sys.modules["vllm.v1.core"] = _module("vllm.v1.core")
    sys.modules["vllm.v1.core"].kv_cache_manager = kvm
    sys.modules["vllm.v1.core.kv_cache_manager"] = kvm
    sys.modules["vllm.v1.engine"] = _module("vllm.v1.engine")
    sys.modules["vllm.v1.engine"].logprobs = lp
    sys.modules["vllm.v1.engine.logprobs"] = lp


def _ours(name: str) -> bool:
    return name == "edge_specsim" or name.startswith("edge_specsim.")


@pytest.fixture
def isolated_modules():
    """Remove, after the test, the stubs and every edge_specsim module loaded
    under them. Real third-party modules imported meanwhile stay loaded:
    dropping half of torch from sys.modules breaks its next import."""
    before = dict(sys.modules)
    try:
        _install_stubs()
        stubs = {name for name, mod in sys.modules.items() if before.get(name) is not mod}
        yield
    finally:
        for name in list(sys.modules):
            if name in stubs or (_ours(name) and before.get(name) is not sys.modules[name]):
                del sys.modules[name]
        for name, mod in before.items():
            if name in stubs or _ours(name):
                sys.modules[name] = mod


@pytest.fixture
def tc(isolated_modules):
    """The real target_client module, loaded under a private name."""
    spec = importlib.util.spec_from_file_location("edge_specsim._target_client_tail_test", TARGET_CLIENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sim(isolated_modules):
    for name in [n for n in sys.modules if _ours(n)]:
        del sys.modules[name]
    return importlib.import_module("edge_specsim.simulator")


# --- target_client: the tail of the patch ------------------------------------

def test_default_tail_is_eight(tc):
    assert tc.NATIVE_TAIL == 8
    sig = inspect.signature(tc.VLLMCandidateVerifier.__init__)
    assert sig.parameters["native_tail"].default == 8
    assert inspect.signature(tc._patch_vllm_v1_for_native_verify).parameters["tail"].default == 8
    tc._patch_vllm_v1_for_native_verify()
    patched = sys.modules["vllm.v1.core.kv_cache_manager"].KVCacheManager.get_computed_blocks
    assert patched._native_patched is True
    assert patched._native_tail == 8


def test_tail_reaches_the_cache_cap(tc):
    tc._patch_vllm_v1_for_native_verify(16)
    manager = sys.modules["vllm.v1.core.kv_cache_manager"].KVCacheManager()
    sp = SimpleNamespace(prompt_logprobs=2)
    # 100 tokens, 96 cached: tail 16 caps the cache at 84 -> 5 whole blocks of 16
    blocks, n = manager.get_computed_blocks(SimpleNamespace(sampling_params=sp, num_tokens=100,
                                                            cached_tokens=96))
    assert n == 80 and len(blocks.blocks[0]) == 5
    assert sp.prompt_logprobs == 2
    proc = sys.modules["vllm.v1.engine.logprobs"].LogprobsProcessor()
    proc.prompt_logprobs = []
    rows = _Rows(range(40))
    proc._update_prompt_logprobs(_Tensors(rows, rows, rows))
    assert proc.prompt_logprobs == [None] * 24 + list(range(24, 40))


def test_same_tail_twice_is_accepted(tc):
    tc._patch_vllm_v1_for_native_verify(16)
    tc._patch_vllm_v1_for_native_verify(16)
    patched = sys.modules["vllm.v1.core.kv_cache_manager"].KVCacheManager.get_computed_blocks
    assert patched._native_tail == 16


def test_second_different_tail_raises(tc):
    tc._patch_vllm_v1_for_native_verify(16)
    with pytest.raises(RuntimeError, match="already applied with tail=16"):
        tc._patch_vllm_v1_for_native_verify(8)
    with pytest.raises(RuntimeError, match="already applied with tail=16"):
        tc._patch_vllm_v1_for_native_verify()


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_invalid_tail_raises(tc, bad):
    with pytest.raises(ValueError):
        tc._patch_vllm_v1_for_native_verify(bad)


def test_verifier_passes_its_tail_to_the_patch(tc, monkeypatch):
    seen = []

    def fake_patch(tail=tc.NATIVE_TAIL):
        seen.append(tail)
        raise RuntimeError("stop before model loading")

    monkeypatch.setattr(tc, "_patch_vllm_v1_for_native_verify", fake_patch)
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    for kwargs, expected in (({}, 8), ({"native_tail": 16}, 16)):
        with pytest.raises(RuntimeError, match="stop before model loading"):
            tc.VLLMCandidateVerifier("m", verify_mode="v1_native", **kwargs)
        assert seen[-1] == expected


def _verifier_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name == "VLLMCandidateVerifier":
                calls.append(node)
    return calls


def test_every_call_site_binds_with_the_new_signature(tc):
    sig = inspect.signature(tc.VLLMCandidateVerifier.__init__)
    found = []
    for rel in CALL_SITES:
        calls = _verifier_calls(REPO / rel)
        assert len(calls) == 1, rel
        call = calls[0]
        assert not any(isinstance(a, ast.Starred) for a in call.args), rel
        assert all(k.arg is not None for k in call.keywords), rel
        bound = sig.bind(object(), *[object()] * len(call.args), **{k.arg: object() for k in call.keywords})
        found.append(rel)
        passes_tail = "native_tail" in bound.arguments
        assert passes_tail == (rel in PASSES_TAIL), rel
    assert found == CALL_SITES


def test_call_site_list_is_complete():
    hits = []
    for path in sorted(REPO.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith(("legacy/tests/", "tests/", "scripts/s8/", "scripts/s18/tests/")) or "/." in "/" + rel:
            continue
        if "VLLMCandidateVerifier(" in path.read_text(encoding="utf-8", errors="ignore"):
            hits.append(rel)
    assert sorted(hits) == sorted(CALL_SITES)


def test_native_check_keeps_the_default_tail(tc, monkeypatch):
    """scripts/s7/native_check.py builds a v1_native verifier without a tail:
    it must still get the patch with tail 8."""
    call = _verifier_calls(REPO / "scripts/s7/native_check.py")[0]
    assert "native_tail" not in {k.arg for k in call.keywords}
    seen = []
    monkeypatch.setattr(tc, "_patch_vllm_v1_for_native_verify",
                        lambda tail=tc.NATIVE_TAIL: (seen.append(tail), (_ for _ in ()).throw(RuntimeError("stop"))))
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with pytest.raises(RuntimeError, match="stop"):
        tc.VLLMCandidateVerifier("m", enable_prefix_caching=True, sampling_temperature=0.0, seed=0,
                                 verify_mode="v1_native")
    assert seen == [8]


# --- simulator: start-up check of the tail -----------------------------------

def test_tail_check_raises_only_with_the_key_set(sim):
    with pytest.raises(ValueError, match="target_native_tail >= 13"):
        sim.resolve_native_tail({"target_native_tail": 8}, "v1_native", list(range(13)))
    with pytest.raises(ValueError, match="target_native_tail >= 9"):
        sim.resolve_native_tail({"target_native_tail": 8}, "v1_native", list(range(9)))
    with pytest.warns(RuntimeWarning, match="target_native_tail >= 13"):
        assert sim.resolve_native_tail({}, "v1_native", list(range(13))) == 8


def test_tail_check_passes_when_long_enough(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sim.resolve_native_tail({}, "v1_native", [0, 1, 2, 3, 4]) == 8
        assert sim.resolve_native_tail({"target_native_tail": 8}, "v1_native", list(range(8))) == 8
        assert sim.resolve_native_tail({"target_native_tail": 16}, "v1_native", list(range(13))) == 16
        # other verify modes do not use the tail and are never checked
        assert sim.resolve_native_tail({}, "prefix_fanout", list(range(13))) == 8
        assert sim.resolve_native_tail({"target_native_tail": 8}, "prefix_fanout", list(range(13))) == 8


@pytest.mark.parametrize("bad", [0, -4, True, "16", 16.0])
def test_tail_key_must_be_a_positive_integer(sim, bad):
    with pytest.raises(ValueError, match="positive integer"):
        sim.resolve_native_tail({"target_native_tail": bad}, "v1_native", [0, 1])


# --- simulator: full-catalog check -------------------------------------------

def test_full_catalog_check(sim):
    sim.check_full_catalog(7424, 7424, True)
    sim.check_full_catalog(7473, 7424, True)
    with pytest.raises(ValueError, match="population_n_max x questions_per_client asks for 7424"):
        sim.check_full_catalog(1319, 7424, True)
    with pytest.raises(ValueError, match="dataset.num_questions asks for 300"):
        sim.check_full_catalog(10, 300, False)


class _StopAtTarget(Exception):
    pass


def _simulator_config(tmp_path: Path, **sets) -> str:
    cfg = yaml.safe_load((REPO / "configs" / "capacity_frontier_v2_screen.yaml").read_text(encoding="utf-8"))
    cfg["simulation"]["seed"] = 1
    cfg["simulation"]["num_clients"] = 2
    cfg["simulation"]["population_n_max"] = 2
    cfg["simulation"]["questions_per_client"] = 3
    cfg["simulation"]["output_csv"] = str(tmp_path / "out.csv")
    cfg["experiment"]["measurement_seconds"] = 10.0
    cfg["models"]["draft_devices"] = ["cpu"]
    for key, value in sets.items():
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = value
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _stub_target(sim, monkeypatch, seen, stop=True):
    def fake_verifier(**kwargs):
        seen.append(kwargs)
        if stop:
            raise _StopAtTarget()
        return SimpleNamespace(tokenizer=None, vocab_size=8, native_tail=kwargs.get("native_tail"))

    monkeypatch.setattr(sim, "VLLMCandidateVerifier", fake_verifier)


def test_simulator_checks_the_tail_before_loading_the_target(sim, monkeypatch, tmp_path):
    seen = []
    _stub_target(sim, monkeypatch, seen)
    cfg = _simulator_config(tmp_path, **{"models.target_verify_mode": "v1_native",
                                         "controller.gamma_choices": list(range(13)),
                                         "models.target_native_tail": 8})
    with pytest.raises(ValueError, match="target_native_tail >= 13"):
        sim.EdgeSpecSimulator(cfg)
    assert seen == []


def test_simulator_passes_the_tail_key(sim, monkeypatch, tmp_path):
    seen = []
    _stub_target(sim, monkeypatch, seen)
    cfg = _simulator_config(tmp_path, **{"models.target_verify_mode": "v1_native",
                                         "controller.gamma_choices": list(range(13)),
                                         "models.target_native_tail": 16})
    with pytest.raises(_StopAtTarget):
        sim.EdgeSpecSimulator(cfg)
    assert seen[-1]["native_tail"] == 16 and seen[-1]["verify_mode"] == "v1_native"


def test_simulator_default_is_unchanged(sim, monkeypatch, tmp_path):
    """No key: tail 8 is passed and a deep native config only warns."""
    seen = []
    _stub_target(sim, monkeypatch, seen)
    cfg = _simulator_config(tmp_path, **{"models.target_verify_mode": "v1_native",
                                         "controller.gamma_choices": list(range(13))})
    with pytest.warns(RuntimeWarning, match="target_native_tail >= 13"):
        with pytest.raises(_StopAtTarget):
            sim.EdgeSpecSimulator(cfg)
    assert seen[-1]["native_tail"] == 8
    seen.clear()
    cfg = _simulator_config(tmp_path)  # the screen config as is: prefix_fanout, depths 0 to 4
    with pytest.raises(_StopAtTarget):
        sim.EdgeSpecSimulator(cfg)
    assert seen[-1]["native_tail"] == 8 and seen[-1]["verify_mode"] == "prefix_fanout"


def _run_to_catalog(sim, monkeypatch, tmp_path, n_loaded, **sets):
    seen = []
    _stub_target(sim, monkeypatch, seen, stop=False)
    monkeypatch.setattr(sim, "DraftWorker", lambda *a, **k: SimpleNamespace())
    requested = []

    def fake_load_samples(cfg):
        requested.append(int(cfg["num_questions"]))
        return [SimpleNamespace(sample_id=f"s{i}", prompt=f"p{i}", max_new_tokens=96)
                for i in range(n_loaded)]

    class _Loaded(Exception):
        pass

    def stop_make_clients(self, samples, num_clients):
        raise _Loaded(len(samples))

    monkeypatch.setattr(sim, "load_samples", fake_load_samples)
    monkeypatch.setattr(sim.EdgeSpecSimulator, "_make_clients", stop_make_clients)
    cfg = _simulator_config(tmp_path, **sets)
    return cfg, requested, _Loaded


def test_full_catalog_guard_raises_on_a_short_catalog(sim, monkeypatch, tmp_path):
    cfg, requested, loaded = _run_to_catalog(sim, monkeypatch, tmp_path, 5,
                                             **{"simulation.require_full_catalog": True})
    with pytest.raises(ValueError, match="loaded 5 prompts.*asks for 6"):
        sim.EdgeSpecSimulator(cfg)
    assert requested == [6]


def test_full_catalog_guard_passes_a_full_catalog(sim, monkeypatch, tmp_path):
    cfg, requested, loaded = _run_to_catalog(sim, monkeypatch, tmp_path, 6,
                                             **{"simulation.require_full_catalog": True})
    with pytest.raises(loaded):
        sim.EdgeSpecSimulator(cfg)


def test_full_catalog_guard_is_silent_by_default(sim, monkeypatch, tmp_path):
    cfg, requested, loaded = _run_to_catalog(sim, monkeypatch, tmp_path, 5)
    with pytest.raises(loaded):
        sim.EdgeSpecSimulator(cfg)
    cfg, requested, loaded = _run_to_catalog(sim, monkeypatch, tmp_path, 5,
                                             **{"simulation.require_full_catalog": False})
    with pytest.raises(loaded):
        sim.EdgeSpecSimulator(cfg)
