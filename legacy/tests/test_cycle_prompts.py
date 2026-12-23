"""Unit tests for simulation.cycle_prompts and ClientProfile.start_next_sample()."""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import deque
from pathlib import Path

import pytest
import yaml

for _name, _attrs in (
    ("edge_specsim.target_client", {"VLLMCandidateVerifier": object, "NATIVE_TAIL": 8}),
    ("edge_specsim.draft_worker", {"DraftKVState": object, "DraftRequest": object, "DraftWorker": object}),
):
    if importlib.util.find_spec("torch") is None and _name not in sys.modules:
        _stub = types.ModuleType(_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_name] = _stub

import edge_specsim.simulator as sim_mod  # noqa: E402
from edge_specsim.models import ClientProfile, PromptSample  # noqa: E402


def _make_profile(prompts: list[PromptSample], *, cycle_prompts: bool = False) -> ClientProfile:
    return ClientProfile(
        client_id=0,
        prompt_queue=deque(prompts),
        draft_model_id="draft",
        draft_device_class="default",
        draft_tokens_per_second=40.0,
        draft_fixed_latency_ms=10.0,
        rtt_ms=20.0,
        uplink_mbps=25.0,
        downlink_mbps=50.0,
        uplink_base_snr_db=12.0,
        downlink_base_snr_db=14.0,
        uplink_snr_jitter_db=2.0,
        downlink_snr_jitter_db=2.0,
        snr_period_ms=1000.0,
        snr_phase_rad=0.0,
        wireless_weight=1.0,
        packet_loss=0.0,
        cycle_prompts=cycle_prompts,
    )


def _sample(idx: int) -> PromptSample:
    return PromptSample(
        sample_id=f"gsm8k-train-{idx}",
        dataset_name="gsm8k",
        prompt=f"Question {idx}",
        max_new_tokens=96,
    )


def test_start_next_sample_default_stops_after_q_prompts():
    prompts = [_sample(0), _sample(1), _sample(2)]
    client = _make_profile(prompts, cycle_prompts=False)

    seen = []
    while client.start_next_sample():
        assert client.current_sample is not None
        seen.append(client.current_sample.sample_id)

    assert seen == ["gsm8k-train-0", "gsm8k-train-1", "gsm8k-train-2"]
    assert client.current_sample is None
    assert len(client.prompt_queue) == 0


def test_start_next_sample_cycle_prompts_wraps_deterministically():
    prompts = [_sample(0), _sample(1)]
    client = _make_profile(prompts, cycle_prompts=True)

    seen = []
    for _ in range(6):
        assert client.start_next_sample() is True
        assert client.current_sample is not None
        seen.append(client.current_sample.sample_id)
        client.history_token_ids.append(42)
        client.generated_for_sample = 5

    assert seen == [
        "gsm8k-train-0",
        "gsm8k-train-1",
        "gsm8k-train-0",
        "gsm8k-train-1",
        "gsm8k-train-0",
        "gsm8k-train-1",
    ]
    assert len(client.prompt_queue) == 2

    empty = _make_profile([], cycle_prompts=True)
    assert empty.start_next_sample() is False
    assert empty.current_sample is None


def _write_minimal_cfg(
    tmp_path: Path,
    *,
    cycle_prompts=False,
    stop_at_measurement_end: bool = True,
    include_cycle_key: bool = True,
) -> Path:
    sim_section: dict[str, object] = {
        "seed": 1,
        "num_clients": 2,
        "gamma_max": 2,
        "controller_v": 50.0,
        "min_interactivity_tps": 5.0,
        "server_price_scale": 0.02,
        "nested_population": True,
        "questions_per_client": 2,
        "population_n_max": 2,
        "output_csv": str(tmp_path / "out.csv"),
    }
    if include_cycle_key:
        sim_section["cycle_prompts"] = cycle_prompts
    cfg = {
        "decoding": {"mode": "greedy", "temperature": 0.0},
        "models": {
            "target": "stub-target",
            "draft": "stub-draft",
            "draft_devices": ["cpu"],
            "target_verify_mode": "prefix_fanout",
            "target_native_tail": 8,
        },
        "dataset": {"name": "gsm8k", "split": "train", "num_questions": 4, "max_new_tokens": 16},
        "simulation": sim_section,
        "experiment": {
            "warmup_seconds": 5.0,
            "measurement_seconds": 10.0,
            "stop_at_measurement_end": stop_at_measurement_end,
        },
        "controller": {"policy": "fixed_gamma", "gamma_choices": [0, 1, 2], "fixed_gamma": 2},
        "verification_batching": {"scheduler": "fcfs", "max_batch_size": 4, "verify_token_budget": 12},
        "clients": {
            "rtt_ms_range": [20.0, 20.0],
            "uplink_mbps_range": [20.0, 20.0],
            "downlink_mbps_range": [20.0, 20.0],
        },
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_simulator_cycle_prompts_requires_stop_at_measurement_end(tmp_path):
    cfg_path = _write_minimal_cfg(
        tmp_path, cycle_prompts=True, stop_at_measurement_end=False
    )
    with pytest.raises(
        ValueError,
        match=r"simulation\.cycle_prompts: true requires experiment\.stop_at_measurement_end: true",
    ):
        sim_mod.EdgeSpecSimulator(str(cfg_path))


@pytest.mark.parametrize("bad_value", ["true", 1, 0, None])
def test_simulator_cycle_prompts_rejects_non_bool(tmp_path, bad_value):
    cfg_path = _write_minimal_cfg(
        tmp_path, cycle_prompts=bad_value, stop_at_measurement_end=True
    )
    with pytest.raises(ValueError, match=r"simulation\.cycle_prompts must be a boolean"):
        sim_mod.EdgeSpecSimulator(str(cfg_path))


@pytest.mark.parametrize("cycle_flag", [False, True])
def test_simulator_wires_cycle_prompts_to_clients(tmp_path, monkeypatch, cycle_flag):
    class _StubTarget:
        vocab_size = 32000

        def __init__(self, **kwargs):
            pass

    class _StubWorker:
        def __init__(self, worker_id, model_name, device, enable_kv_cache=True):
            self.device = device

    monkeypatch.setattr(sim_mod, "VLLMCandidateVerifier", _StubTarget)
    monkeypatch.setattr(sim_mod, "DraftWorker", _StubWorker)
    monkeypatch.setattr(
        sim_mod,
        "load_samples",
        lambda ds_cfg: [_sample(i) for i in range(int(ds_cfg["num_questions"]))],
    )

    cfg_path = _write_minimal_cfg(
        tmp_path, cycle_prompts=cycle_flag, stop_at_measurement_end=True
    )
    simulator = sim_mod.EdgeSpecSimulator(str(cfg_path))
    assert simulator._cycle_prompts is cycle_flag
    assert len(simulator.clients) == 2
    assert all(client.cycle_prompts is cycle_flag for client in simulator.clients)
