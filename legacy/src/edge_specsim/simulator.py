from __future__ import annotations

import asyncio
import csv
import gc
import json
import math
import platform
import random
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from .controller import OnlineController, load_known_alpha_profile
from .dataset import load_samples, shard_round_robin
from .draft_worker import DraftRequest, DraftWorker
from .draft_timing import (
    draft_queue_wait_ms,
    normalize_draft_execution_mode,
    resolve_effective_draft_latency_ms,
)
from .channel import current_snr_db, spectral_efficiency_from_snr_db
from .models import ClientProfile, DraftResult
from .network import (
    estimate_downlink_bytes,
    estimate_downlink_bytes_from_token_count,
    estimate_uplink_bytes,
    estimate_uplink_bytes_from_gamma,
    paper_square_root_allocation_weight,
)
from .lag_rule import (
    FILL_EMA_W,
    BetaFairRAState,
    LagRuleState,
    beta_fair_ra_setting,
    lag_rule_aging_only_setting,
    lag_rule_depth_form_setting,
    lag_rule_first_requests_setting,
    lag_rule_hold_back_mode_setting,
    lag_rule_price_profile_setting,
    lag_rule_setting,
    lag_rule_shared_acceptance_setting,
    lag_rule_shorten_to_fit_setting,
    lag_rule_surplus_cap_setting,
    lift_join_active_mean_setting,
    membership_event_setting,
    stall_repair_setting,
)
from .metrics import summarize_round_csv
from .roofline_budget import RooflineBudgetModel
from .target_client import VLLMCandidateVerifier
from .verification_batcher import VerificationBatcher, wait_for_all_drafts_setting
from .verification_queue import WispSettings, wisp_expected_tokens
from .work_timer import WorkTimer


def resolve_native_tail(model_cfg: dict, verify_mode: str, gamma_choices: list[int]) -> int:
    """Tail of the native verify patch for this run (models.target_native_tail).

    Without the key the tail is NATIVE_TAIL, as before. Native verification
    needs tail >= max(gamma_choices) + 1: with the key set a shorter tail is
    an error at start-up, without it only a warning, so that existing
    configs run as they always did.
    """
    explicit = model_cfg.get("target_native_tail")
    if explicit is None:
        # imported here: several tests stub target_client with VLLMCandidateVerifier only
        from .target_client import NATIVE_TAIL

        tail = NATIVE_TAIL
    else:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError(
                f"models.target_native_tail must be a positive integer, got {explicit!r}"
            )
        tail = explicit
    if verify_mode == "v1_native" and gamma_choices:
        needed = max(int(g) for g in gamma_choices) + 1
        if tail < needed:
            message = (
                f"v1_native with tail={tail} cannot verify depth {needed - 1}: "
                f"set models.target_native_tail >= {needed}"
            )
            if explicit is not None:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return tail


def check_full_catalog(loaded: int, requested: int, nested: bool) -> None:
    """simulation.require_full_catalog: refuse a run whose catalog is short.

    load_samples stops silently at the end of the split, so without this a
    short catalog shows up only as clients that run out of questions.
    """
    if loaded < requested:
        what = "population_n_max x questions_per_client" if nested else "dataset.num_questions"
        raise ValueError(
            f"simulation.require_full_catalog: loaded {loaded} prompts, "
            f"{what} asks for {requested}"
        )


def wisp_round_deadline_ms(
    round_start_ms: float, expected_tokens: float, min_tps: float, rtt_ms: float
) -> float:
    """Time by which the verification of one round must end for the round to reach
    min_tps (WISP Eq. 4 to 7 and 13): arrival + (expected tokens / min_tps - draft
    time - network time). The arrival already holds the draft time, the upload and
    half the round trip, so only the way back is left. The download time of the
    tokens is not known yet and is left out. The budget is the one of this round:
    it starts at the round and counts the tokens of the round only."""
    if min_tps <= 0.0:
        raise ValueError(f"scheduler wisp needs a positive min_interactivity_tps, got {min_tps!r}")
    return round_start_ms + 1000.0 * expected_tokens / min_tps - rtt_ms / 2.0


@dataclass(frozen=True)
class StallEvent:
    """simulation.stall_event: one request of one client reaches the server late."""

    client: int
    start_ms: float
    delay_ms: float | None  # None: never within the measurement window


def stall_event_setting(
    sim_cfg: dict, num_clients: int, window_start_ms: float, window_end_ms: float | None
) -> StallEvent | None:
    """Parse optional simulation.stall_event (default none): client, start_ms and
    delay_ms (or never). The event starts within the measurement window: not
    before window_start_ms, the end of the warmup. window_end_ms is the time at
    which the clients stop, or None for a run without stop_at_measurement_end,
    which cannot have the event."""
    raw = (sim_cfg or {}).get("stall_event")
    if raw is None or raw == "none":
        return None

    def is_time(value) -> bool:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)

    if not isinstance(raw, dict) or set(raw) != {"client", "start_ms", "delay_ms"}:
        raise ValueError(f"simulation.stall_event must have client, start_ms and delay_ms, got {raw!r}")
    if window_end_ms is None:
        raise ValueError(
            "simulation.stall_event requires experiment.stop_at_measurement_end: true "
            "and a finite experiment.measurement_seconds"
        )
    client, start, delay = raw["client"], raw["start_ms"], raw["delay_ms"]
    if isinstance(client, bool) or not isinstance(client, int) or not 0 <= client < num_clients:
        raise ValueError(f"simulation.stall_event.client must be a client of the run, got {client!r}")
    if not is_time(start) or not window_start_ms <= start < window_end_ms:
        raise ValueError(
            "simulation.stall_event.start_ms must lie within the measurement window, "
            f"from {window_start_ms:g} to {window_end_ms:g} ms, got {start!r}"
        )
    if delay != "never" and (not is_time(delay) or delay <= 0.0):
        raise ValueError(f"simulation.stall_event.delay_ms must be > 0 or never, got {delay!r}")
    return StallEvent(client, float(start), None if delay == "never" else float(delay))


def draft_speed_factors_setting(
    clients_cfg: dict, num_clients: int, draft_execution_mode: str
) -> tuple[float, ...] | None:
    """Parse optional clients.draft_speed_factors (default none), for example
    [2.0, 0.5]. The clients are split by number into as many equal blocks as there
    are factors, and the drafting speed (tokens per second) of block j is
    multiplied by factor j. No random number is used. It needs
    simulation.draft_execution_mode: device_model, the one mode in which a round
    takes the drafting time of the client's own speed."""
    if "draft_speed_factors" not in (clients_cfg or {}):
        return None
    raw = clients_cfg["draft_speed_factors"]
    if not isinstance(raw, list) or not raw or not all(
        not isinstance(f, bool) and isinstance(f, (int, float)) and math.isfinite(f) and f > 0.0 for f in raw
    ):
        raise ValueError(
            f"clients.draft_speed_factors must be a list of finite numbers > 0, got {raw!r}"
        )
    if num_clients % len(raw) != 0:
        raise ValueError(
            f"clients.draft_speed_factors: {len(raw)} equal blocks do not divide {num_clients} clients"
        )
    if draft_execution_mode != "device_model":
        raise ValueError(
            "clients.draft_speed_factors requires simulation.draft_execution_mode: device_model, "
            f"got {draft_execution_mode!r}"
        )
    return tuple(float(f) for f in raw)


class EdgeSpecSimulator:
    def __init__(
        self,
        config_path: str,
        dataset_name: str | None = None,
        num_questions: int | None = None,
        split: str | None = None,
        math_subject: str | None = None,
        target_model: str | None = None,
        draft_model: str | None = None,
        num_clients: int | None = None,
        detailed_log: bool = False,
    ) -> None:
        self.config_path = str(config_path)
        with open(config_path, "r", encoding="utf-8") as handle:
            self.cfg = yaml.safe_load(handle)

        dataset_cfg = self.cfg.setdefault("dataset", {})
        if dataset_name is not None:
            dataset_cfg["name"] = dataset_name
        if num_questions is not None:
            dataset_cfg["num_questions"] = num_questions
        if split is not None:
            dataset_cfg["split"] = split
        if math_subject is not None:
            dataset_cfg["math_subject"] = math_subject

        random.seed(self.cfg["simulation"]["seed"])
        sim = self.cfg["simulation"]
        controller_cfg = self.cfg.setdefault("controller", {})
        self.learning_cfg = controller_cfg.setdefault("learning", {})
        control_cfg = self.cfg.setdefault("control", {})
        experiment_cfg = self.cfg.setdefault("experiment", {})
        gamma_choices = controller_cfg.get("gamma_choices")
        if gamma_choices is None:
            gamma_max = int(sim.get("gamma_max", 0))
            gamma_choices = list(range(gamma_max + 1))
            controller_cfg["gamma_choices"] = gamma_choices
        gamma_choices = sorted({int(choice) for choice in gamma_choices})
        if not gamma_choices:
            raise ValueError("controller.gamma_choices must not be empty")
        if gamma_choices[0] < 0:
            raise ValueError("controller.gamma_choices cannot contain negative values")
        if 0 not in gamma_choices:
            raise ValueError("controller.gamma_choices must include 0 for target-only mode")
        decoding_cfg = self.cfg.setdefault("decoding", {})
        decoding_mode = str(decoding_cfg.get("mode", "greedy")).lower()
        decoding_temperature = float(
            decoding_cfg.get("temperature", sim.get("temperature", 0.0))
        )
        if decoding_mode not in {"greedy", "sampling"}:
            raise ValueError(
                "decoding.mode must be one of: greedy, sampling"
            )
        if decoding_mode == "greedy" and decoding_temperature != 0.0:
            raise ValueError(
                "Greedy decoding requires "
                "`decoding.temperature: 0.0`."
            )
        if decoding_mode == "sampling" and decoding_temperature <= 0.0:
            raise ValueError(
                "Sampling decoding requires `decoding.temperature > 0.0`."
            )
        self.sampling_temperature = decoding_temperature
        model_cfg = self.cfg["models"]
        if target_model is not None:
            model_cfg["target"] = target_model
        if draft_model is not None:
            model_cfg["draft"] = draft_model
        draft_devices = list(model_cfg.get("draft_devices", []))
        if not draft_devices:
            raise ValueError("models.draft_devices must contain at least one draft device")
        verify_mode = str(model_cfg.get("target_verify_mode", "prompt_logprobs"))
        native_tail = resolve_native_tail(model_cfg, verify_mode, gamma_choices)
        wisp_settings = WispSettings.from_config(self.cfg.get("verification_batching", {}))
        wait_for_all_drafts = wait_for_all_drafts_setting(self.cfg.get("verification_batching", {}))
        lag_rule_enabled = lag_rule_setting(controller_cfg, self.cfg.get("verification_batching", {}))
        lag_hold_back_mode = lag_rule_hold_back_mode_setting(controller_cfg, lag_rule_enabled)
        lag_aging_only = lag_rule_aging_only_setting(controller_cfg, lag_rule_enabled)
        lag_surplus_cap = lag_rule_surplus_cap_setting(controller_cfg, lag_rule_enabled)
        lag_depth_form = lag_rule_depth_form_setting(controller_cfg, lag_rule_enabled)
        lag_first_requests = lag_rule_first_requests_setting(controller_cfg, lag_rule_enabled)
        lag_price_profile = lag_rule_price_profile_setting(
            controller_cfg, lag_rule_enabled, self.cfg.get("verification_batching", {})
        )
        lag_shared_acceptance = lag_rule_shared_acceptance_setting(controller_cfg, lag_rule_enabled, verify_mode)
        lag_shorten_to_fit = lag_rule_shorten_to_fit_setting(
            controller_cfg, lag_rule_enabled, lag_price_profile,
            self._parse_value_acceptance(self.cfg.get("verification_batching", {})),
        )
        beta_fair_cfg = beta_fair_ra_setting(controller_cfg, self.cfg.get("verification_batching", {}))
        stall_repair = stall_repair_setting(controller_cfg, self.cfg.get("verification_batching", {}))
        self._lift_join_active_mean = lift_join_active_mean_setting(controller_cfg)
        membership_event, join_at_ms, leave_at_ms = membership_event_setting(
            sim, self.cfg.get("verification_batching", {})
        )
        self.stop_at_measurement_end = bool(
            experiment_cfg.get("stop_at_measurement_end", False)
        )
        warmup_ms = 1000.0 * max(0.0, float(experiment_cfg.get("warmup_seconds", 0.0)))
        measured_s = experiment_cfg.get("measurement_seconds")
        self._stall_event = stall_event_setting(
            sim,
            int(sim["num_clients"] if num_clients is None else num_clients),
            warmup_ms,
            warmup_ms + 1000.0 * max(0.0, float(measured_s))
            if self.stop_at_measurement_end and measured_s is not None
            else None,
        )
        self._stall_done = False
        self._draft_speed_factors = draft_speed_factors_setting(
            self.cfg.get("clients", {}),
            int(sim["num_clients"] if num_clients is None else num_clients),
            normalize_draft_execution_mode(sim.get("draft_execution_mode", "simulation")),
        )
        raw_cycle = sim.get("cycle_prompts", False)
        if not isinstance(raw_cycle, bool):
            raise ValueError(
                f"simulation.cycle_prompts must be a boolean, got {raw_cycle!r}"
            )
        if raw_cycle and (
            not self.stop_at_measurement_end
            or experiment_cfg.get("measurement_seconds") is None
        ):
            raise ValueError(
                "simulation.cycle_prompts: true requires experiment.stop_at_measurement_end: true "
                "and a finite experiment.measurement_seconds"
            )
        self._cycle_prompts = raw_cycle
        # Initialize the target first so vLLM reserves GPU 0.
        self.target = VLLMCandidateVerifier(
            model_name=model_cfg["target"],
            gpu_memory_utilization=float(model_cfg.get("target_gpu_memory_utilization", 0.88)),
            max_model_len=int(model_cfg.get("target_max_model_len", 8192)),
            dtype=str(model_cfg.get("target_dtype", "auto")),
            enforce_eager=bool(model_cfg.get("target_enforce_eager", False)),
            enable_prefix_caching=bool(model_cfg.get("target_enable_prefix_caching", True)),
            verify_mode=verify_mode,
            native_tail=native_tail,
            sampling_temperature=self.sampling_temperature,
            seed=int(sim["seed"]),
        )
        self.workers = [
            DraftWorker(
                i,
                model_cfg["draft"],
                device,
                enable_kv_cache=bool(model_cfg.get("draft_enable_kv_cache", True)),
            )
            for i, device in enumerate(draft_devices)
        ]
        batching = self.cfg.get("verification_batching", {})
        self.batch_wait_ms = float(batching.get("batch_wait_ms", 3.0))
        batch_scheduler = str(batching.get("scheduler", "fcfs")).lower()
        batch_utility_lambda = float(batching.get("utility_lambda", 0.0))
        target_replication_factor = int(batching.get("target_replication_factor", 1))
        budget_mode = str(batching.get("budget_mode", "fixed")).lower()
        verify_token_budget = int(
            batching.get(
                "verify_token_budget",
                int(batching.get("max_batch_size", 16)) * (max(gamma_choices) + 1),
            )
        )
        roofline_budget_model = None
        if budget_mode == "roofline_knee":
            roofline_summary_path = batching.get(
                "roofline_summary_path",
                "results/target_profile_summary.json",
            )
            roofline_budget_model = RooflineBudgetModel.from_summary_json(roofline_summary_path)
        self.verifier = VerificationBatcher(
            self.target,
            max_batch_size=int(batching.get("max_batch_size", 16)),
            batch_wait_ms=self.batch_wait_ms,
            verify_token_budget=verify_token_budget,
            scheduler_name=batch_scheduler,
            utility_lambda=batch_utility_lambda,
            scheduler_seed=int(sim["seed"]),
            roofline_budget_model=roofline_budget_model,
            target_replication_factor=target_replication_factor,
            service_time_model=str(batching.get("service_time_model", "per_request_average")),
            bill_controller_work=bool(
                batching.get("bill_controller_work", sim.get("bill_controller_work", False))
            ),
            isolate_gc=bool(sim.get("isolate_gc", False)),
        )
        self._isolate_gc = bool(sim.get("isolate_gc", False))
        self.verifier.server_queue.wisp = wisp_settings
        self.verifier.theta_f_signal = str(batching.get("theta_f_signal", "none")).lower()
        if self.verifier.theta_f_signal not in {"none", "measured", "fixed"}:
            raise ValueError("verification_batching.theta_f_signal must be none, measured or fixed")
        self.verifier.theta_f_fixed_ms = float(batching.get("theta_f_fixed_ms", 0.0))
        # Work charged to the server virtual queue Q_s per batch.
        # "wall" (default, every run before 2026-11-03): batch_token_cost x
        # the batch's own theta_f, which without a roofline model is the
        # whole batch wall time / tokens (a_mem included). Under continuous
        # dispatch the verifier is ~100% busy, so Q_s then random-walks up
        # regardless of gamma. "theta_f": batch_token_cost x the SAME
        # theta_f the controller prices with (theta_f_signal), i.e. only
        # the marginal per-token work that gamma controls.
        self.verifier.causal_release_bound = bool(batching.get("causal_release_bound", False))
        self.verifier.wait_for_all_drafts = wait_for_all_drafts
        self.verifier.clients_at_work = self._clients_at_work
        self._age_weights = bool(batching.get("age_weights", False))
        # verification_batching.value_acceptance: acceptance estimate used for the
        # batch value v_i = w_i * E[useful](phi_i). "point" (default, all results
        # so far) uses alpha_hat; "ucb" uses the optimistic profile, which avoids
        # the starvation trap where a client with alpha_hat~0 is never batched
        # and so never updates alpha_hat.
        self.value_acceptance = self._parse_value_acceptance(batching)
        self.server_queue_work = str(batching.get("server_queue_work", "wall")).lower()
        if self.server_queue_work not in {"wall", "theta_f", "backlog"}:
            raise ValueError(
                "verification_batching.server_queue_work must be wall, theta_f or backlog"
            )
        self.verifier.server_queue.capacity_work_conserving = bool(
            batching.get("capacity_work_conserving", False)
        )
        self.verifier.server_queue.capacity_scheduler_theta_f = bool(
            batching.get("capacity_scheduler_theta_f", True)
        )
        self._awaiting_verify: set[int] = set()
        self._done_clients: set[int] = set()
        self.causal_batching = bool(batching.get("causal_batching", False))
        if self.causal_batching:
            self.verifier.arrival_lower_bound = self._next_arrival_lower_bound
        self.verifier.early_close = bool(batching.get("early_close_when_all_waiting", False))
        self.verifier.dispatch_mode = str(batching.get("dispatch_mode", "window")).lower()
        if self.verifier.dispatch_mode not in {"window", "continuous"}:
            raise ValueError("verification_batching.dispatch_mode must be window or continuous")
        self.barrier_sync = bool(batching.get("barrier_sync", False))
        if self.barrier_sync:
            if not self.causal_batching:
                raise ValueError("verification_batching.barrier_sync requires causal_batching: true")
            # no time window: the causal gate waits until every active
            # client has submitted, then one batch verifies all of them.
            self.verifier.batch_wait_ms = float("inf")
        self.verifier.all_clients_waiting = self._all_clients_waiting
        proposal_distribution_payload = (
            "delta_proposal" if self.sampling_temperature <= 0.0 else "full_vocab_logprobs"
        )
        self.controller = OnlineController(
            gamma_choices=gamma_choices,
            V=float(controller_cfg.get("V", controller_cfg.get("v", sim["controller_v"]))),
            min_tps=float(controller_cfg.get("min_interactivity_tps", sim["min_interactivity_tps"])),
            server_price_scale=float(
                controller_cfg.get("server_price_scale", sim["server_price_scale"])
            ),
            verifier_price_lambda=float(controller_cfg.get("verifier_price_lambda", 1.0)),
            draft_latency_weight=float(controller_cfg.get("draft_latency_weight", 0.0)),
            uplink_latency_weight=float(controller_cfg.get("uplink_latency_weight", 0.0)),
            policy=str(controller_cfg.get("policy", "adaptive_ucb")).lower(),
            fixed_gamma=int(controller_cfg.get("fixed_gamma", 0)),
            seed=int(sim["seed"]),
            slot_ms=float(control_cfg.get("slot_ms", 100.0)),
            min_exploration_rounds=int(controller_cfg.get("min_exploration_rounds", 0)),
            exploration_gamma=int(controller_cfg.get("exploration_gamma", 1)),
            exploration_epsilon=float(controller_cfg.get("exploration_epsilon", 0.0)),
            use_virtual_queues=bool(controller_cfg.get("use_virtual_queues", True)),
            proposal_distribution_payload=proposal_distribution_payload,
            proposal_vocab_size=self.target.vocab_size,
            known_alpha_profile=load_known_alpha_profile(controller_cfg),
        )
        self.controller.device_service_accounting = str(
            controller_cfg.get("device_service_accounting", "lumped")
        ).lower()
        if self.controller.device_service_accounting not in {"lumped", "spread"}:
            raise ValueError("controller.device_service_accounting must be lumped or spread")
        dpp_cfg = controller_cfg.get("capacity_dpp", {}) or {}
        self.controller.capacity_dpp_acceptance_estimate = str(
            dpp_cfg.get("acceptance_estimate", "ucb")
        ).lower()
        if self.controller.capacity_dpp_acceptance_estimate not in {"ucb", "point"}:
            raise ValueError("controller.capacity_dpp.acceptance_estimate must be ucb or point")
        self.controller.capacity_dpp_quadratic_drift_weight = max(
            0.0, float(dpp_cfg.get("quadratic_drift_weight", 0.0))
        )
        self.controller.capacity_dpp_z_weight = max(
            0.0, float(dpp_cfg.get("z_weight", 1.0))
        )
        self.controller.capacity_dpp_z_relative = bool(dpp_cfg.get("z_relative", False))
        self.controller.capacity_dpp_exploration = bool(dpp_cfg.get("exploration", False))
        self.controller.capacity_dpp_objective_weight = str(dpp_cfg.get("objective_weight", "deficit")).lower()
        if self.controller.capacity_dpp_objective_weight not in {"deficit", "uniform", "beta_fair"}:
            raise ValueError("controller.capacity_dpp.objective_weight must be deficit, uniform or beta_fair")
        self.controller.capacity_dpp_beta = float(dpp_cfg.get("beta", 0.5))
        self.controller.turbospec_exploration = bool(
            controller_cfg.get("turbospec_exploration", False)
        )
        self.controller.fixed_slo_mode = str(controller_cfg.get("fixed_slo_mode", "round_time")).lower()
        if self.controller.fixed_slo_mode not in {"round_time", "rate_floor"}:
            raise ValueError("controller.fixed_slo_mode must be round_time or rate_floor")
        self.controller.capacity_dpp_benefit_floor = max(
            0.0, float(dpp_cfg.get("benefit_floor", 0.0))
        )
        self.controller.capacity_dpp_load_price = bool(dpp_cfg.get("load_price", False))
        self.controller.capacity_dpp_load_price_ref = float(dpp_cfg.get("load_price_ref", 1.0))
        self.controller.capacity_dpp_load_price_min = float(dpp_cfg.get("load_price_min", 0.25))
        self.controller.capacity_dpp_load_price_max = float(dpp_cfg.get("load_price_max", 1.0))
        self.controller.capacity_dpp_load_ema = float(dpp_cfg.get("load_ema", 0.05))
        self.controller.capacity_dpp_z_load_damping = max(
            0.0, float(dpp_cfg.get("z_load_damping", 0.0))
        )
        # verification_batching.service_weight_v: the V used in the batch
        # weight w_i = V_s + w_z Z_i, decoupled from the controller V that
        # prices gamma. None (default) = controller V (old behaviour). When
        # verify_token_budget binds, a large V makes the knapsack rank by
        # alpha only and lagging low-alpha clients wait longest.
        sw_v = (self.cfg.get("verification_batching", {}) or {}).get("service_weight_v")
        self.service_weight_v = None if sw_v is None else float(sw_v)
        if getattr(self, "_age_weights", False):
            self.verifier.weight_refresh = self._aged_service_weight
        gs_cfg = controller_cfg.get("goodspeed_orig", {}) or {}
        self.controller.goodspeed_budget_tokens = int(gs_cfg.get("budget_tokens", 24))
        self.controller.goodspeed_beta = float(gs_cfg.get("beta", 0.5))
        self.controller.goodspeed_eta = float(gs_cfg.get("eta", 0.1))
        self.controller.goodspeed_alpha0 = float(gs_cfg.get("alpha0", 0.5))
        self.controller.goodspeed_goodput_unit = str(gs_cfg.get("goodput_unit", "per_second"))
        self.records: list[dict[str, object]] = []
        self.detailed_log = detailed_log
        self.total_rounds = 0
        self.wall_clock_start = time.perf_counter()
        self.virtual_system_time_ms = 0.0
        self.virtual_target_available_at_ms = 0.0
        self.draft_execution_mode = normalize_draft_execution_mode(
            sim.get("draft_execution_mode", "simulation")
        )
        self.warmup_seconds = max(0.0, float(experiment_cfg.get("warmup_seconds", 0.0)))
        measurement_seconds = experiment_cfg.get("measurement_seconds")
        self.measurement_seconds = (
            None if measurement_seconds is None else max(0.0, float(measurement_seconds))
        )
        self.measurement_start_ms = self.warmup_seconds * 1000.0
        self.measurement_end_ms = (
            None
            if self.measurement_seconds is None
            else self.measurement_start_ms + self.measurement_seconds * 1000.0
        )
        # CAPACITY_AUC_NSTAR_IMPLEMENTATION.md Section 4: nested-population
        # mode for the N* capacity search. When enabled, every candidate
        # concurrency N is a prefix of the SAME frozen catalog: client i
        # always gets prompt block [i*Q : (i+1)*Q] (not a round-robin shard
        # that shifts with N), and per-client params are already
        # index-deterministic because the RNG is seeded once and consumed
        # in client-index order. We therefore load population_n_max * Q
        # prompts regardless of the requested num_clients.
        self._nested_population = bool(sim.get("nested_population", False))
        self._nested_qpc = int(sim.get("questions_per_client", 5))
        self._nested_n_max = int(sim.get("population_n_max", sim["num_clients"]))
        self.population_fingerprint = ""
        if self._nested_population:
            self.cfg["dataset"] = dict(self.cfg["dataset"])
            self.cfg["dataset"]["num_questions"] = self._nested_n_max * self._nested_qpc
        samples = load_samples(self.cfg["dataset"])
        if bool(sim.get("require_full_catalog", False)):
            dataset_cfg = self.cfg["dataset"]
            requested = int(dataset_cfg.get("num_questions", dataset_cfg.get("number_questions", 10)))
            check_full_catalog(len(samples), requested, self._nested_population)
        self.samples = list(samples)
        self.clients = self._make_clients(self.samples, num_clients=num_clients)
        self._clients_by_id = {int(c.client_id): c for c in self.clients}
        self._membership_event = membership_event
        self._join_at_ms = dict(join_at_ms)
        self._leave_at_ms = dict(leave_at_ms)
        self._pending_joiners: set[int] = set(join_at_ms)
        self._join_events: dict[int, asyncio.Event] = {}
        for cid, t_join in self._join_at_ms.items():
            if cid in self._clients_by_id:
                self._clients_by_id[cid].virtual_time_ms = float(t_join)
            else:
                self._pending_joiners.discard(cid)
        self.controller.capacity_dpp_clients = list(self.clients)
        if self._membership_event != "none":
            self._active_client_ids: set[int] | None = {
                c.client_id for c in self.clients if c.client_id not in self._pending_joiners
            }
        else:
            self._active_client_ids = None
        self.controller.capacity_dpp_active_client_ids = self._active_client_ids
        self._lag_rule: LagRuleState | None = None
        if lag_rule_enabled or beta_fair_cfg is not None:
            draft_profiles = {
                c.client_id: (
                    max(0.0, float(c.draft_fixed_latency_ms)),
                    1000.0 / max(1e-6, float(c.draft_tokens_per_second)),
                )
                for c in self.clients
            }
            if lag_rule_enabled:
                lag_target_rate_x = (
                    float(
                        controller_cfg.get(
                            "target_rate_x",
                            controller_cfg.get("min_interactivity_tps", sim["min_interactivity_tps"]),
                        )
                    )
                    if lag_aging_only
                    else None
                )
                self._lag_rule = LagRuleState(
                    client_ids=[c.client_id for c in self.clients],
                    theta=float(self.verifier.theta_f_fixed_ms),
                    gmax=max(gamma_choices),
                    budget=verify_token_budget,
                    bmax=int(batching.get("max_batch_size", 16)),
                    client_draft_profiles=draft_profiles,
                    join_at=self._join_at_ms,
                    leave_at=self._leave_at_ms,
                    hold_back_mode=lag_hold_back_mode,
                    aging_only=lag_aging_only,
                    target_rate_x=lag_target_rate_x,
                    surplus_cap=lag_surplus_cap,
                    stall_repair=stall_repair,
                    depth_form=lag_depth_form,
                    first_requests=lag_first_requests,
                    price_profile=lag_price_profile,
                    shared_acceptance=lag_shared_acceptance,
                    shorten_to_fit=lag_shorten_to_fit,
                    adaptive_t_out=bool(controller_cfg.get("lag_rule_adaptive_t_out", False)),
                )
                if lag_shared_acceptance:
                    self.controller.shared_acceptance_bounds = lambda client, gamma: client.shared_acceptance_bounds(
                        self.clients, gamma, self.total_rounds
                    )
            else:
                assert beta_fair_cfg is not None
                self._lag_rule = BetaFairRAState(
                    client_ids=[c.client_id for c in self.clients],
                    theta=float(self.verifier.theta_f_fixed_ms),
                    gmax=max(gamma_choices),
                    budget=verify_token_budget,
                    bmax=int(batching.get("max_batch_size", 16)),
                    client_draft_profiles=draft_profiles,
                    beta=beta_fair_cfg["beta"],
                    eps=beta_fair_cfg["eps"],
                    scale=beta_fair_cfg["scale"],
                    alpha_age=beta_fair_cfg["alpha_age"],
                    rate_window_ms=beta_fair_cfg["rate_window_ms"],
                    join_warmup_ms=beta_fair_cfg["join_warmup_ms"],
                    join_at=self._join_at_ms,
                    leave_at=self._leave_at_ms,
                    stall_repair=stall_repair,
                )
            self.controller.lag_rule = self._lag_rule
            self.controller.capacity_dpp_load_ema = FILL_EMA_W
            self.verifier.server_queue.lag_rule = self._lag_rule
            self.verifier.weight_refresh = None
            info = self._lag_rule.startup_info()
            if lag_rule_enabled:
                options = ""   # only those that are on, so that the line of other runs stays as it was
                if lag_depth_form is not None:
                    options += (
                        f" depth_form_reaction={lag_depth_form.reaction}"
                        f" depth_form_half_round={lag_depth_form.half_round}"
                    )
                if lag_first_requests:
                    options += f" first_requests={lag_first_requests}"
                if lag_shared_acceptance:
                    options += " shared_acceptance=True"
                if lag_shorten_to_fit:
                    options += " shorten_to_fit=True"
                if lag_price_profile is not None:
                    options += (
                        f" price_profile={lag_price_profile.fixed_ms},{lag_price_profile.per_request_ms},"
                        f"{lag_price_profile.per_position_ms} price_ratio={info['price_ratio']} "
                        f"quiet_batches={info['quiet_batches']}"
                    )
                print(
                    f"lag_rule enabled=true theta={info['theta']} b={info['b']} "
                    f"K0={info['K0']} m_guard_cw={info['m_guard_cw']} "
                    f"hold_back_mode={info['hold_back_mode']} aging_only={info['aging_only']} "
                    f"surplus_cap={info['surplus_cap']} n_i_timing_mode={info['n_i_timing_mode']}{options}"
                )
            else:
                print(
                    f"beta_fair_ra enabled=true mode={info['controller_mode']} "
                    f"beta={info['beta']} eps={info['eps']} scale={info['scale']} "
                    f"alpha_age={info['alpha_age']} rate_window_ms={info['rate_window_ms']} "
                    f"join_warmup_ms={info['join_warmup_ms']} "
                    f"theta={info['theta']} K0={info['K0']} m_guard_cw={info['m_guard_cw']}"
                )
        if self._draft_speed_factors is not None:
            print("draft_speed_factors=" + ",".join(str(factor) for factor in self._draft_speed_factors))

    @staticmethod
    def _prefix_hash(token_ids: list[int]) -> int:
        return hash(tuple(token_ids))

    @staticmethod
    def _sample_range(cfg: dict, key: str, default: list[float]) -> float:
        values = cfg.get(key, default)
        return random.uniform(*values)

    def _sample_client_class(self, client_cfg: dict) -> tuple[str, dict]:
        class_cfgs = client_cfg.get("client_classes")
        if not class_cfgs:
            return "default", {}
        names = list(class_cfgs.keys())
        probabilities = [float(class_cfgs[name].get("probability", 0.0)) for name in names]
        total_probability = sum(probabilities)
        if total_probability <= 0.0:
            raise ValueError("clients.client_classes probabilities must sum to a positive value")
        normalized = [probability / total_probability for probability in probabilities]
        selected_name = random.choices(names, weights=normalized, k=1)[0]
        return selected_name, class_cfgs[selected_name]

    @staticmethod
    def _parse_value_acceptance(batching: dict) -> str:
        value = str(batching.get("value_acceptance", "point")).lower()
        if value not in {"point", "ucb"}:
            raise ValueError("verification_batching.value_acceptance must be point or ucb")
        return value

    def _value_acceptance_profile(self, client, gamma: int) -> list[float]:
        """Acceptance profile behind the batch value E[useful] (see value_acceptance)."""
        return self.controller.decision_acceptance_profile(
            client, gamma, use_ucb=getattr(self, "value_acceptance", "point") == "ucb"
        )

    def _aged_service_weight(self, request, now_ms: float) -> float:
        """verification_batching.age_weights: w_i = m_i (V_s + w_z Z_i(t)),
        with Z_i(t) = Z_i + min_tps * wait, the deficit the client accrues
        while its request sits unserved (Z only updates on completions)."""
        client = self._clients_by_id[int(request.client_id)]
        ctrl = self.controller
        v_s = ctrl.V if self.service_weight_v is None else self.service_weight_v
        mode = getattr(ctrl, "capacity_dpp_objective_weight", "deficit")
        if mode != "deficit":
            # objective_weight uniform / beta_fair: no deficit and no aging term
            return client.diagnostic_priority_multiplier * v_s * ctrl.capacity_dpp_objective_multiplier(client)
        z = ctrl.capacity_dpp_weighted_z(client)
        if ctrl.use_virtual_queues:
            wait_s = max(0.0, float(now_ms) - float(request.arrival_time)) / 1000.0
            z += ctrl.capacity_dpp_z_weight * ctrl.min_tps * wait_s
        return client.diagnostic_priority_multiplier * (v_s + z)

    @staticmethod
    def _transfer_time_ms(payload_bytes: float, rate_mbps: float, packet_loss: float) -> float:
        effective_bandwidth = max(1e-6, rate_mbps) * max(1e-6, 1.0 - packet_loss)
        payload_bits = payload_bytes * 8.0
        return payload_bits / (effective_bandwidth * 1_000_000) * 1000.0

    def _active_clients(self) -> list[ClientProfile]:
        if getattr(self, "_membership_event", "none") != "none":
            done = getattr(self, "_done_clients", ())
            pending = getattr(self, "_pending_joiners", ())
            return [
                client
                for client in self.clients
                if client.client_id not in done
                and client.client_id not in pending
                and client.current_sample is not None
                and client.remaining_tokens > 0
            ]
        return [
            client
            for client in self.clients
            if client.current_sample is not None and client.remaining_tokens > 0
        ]

    def _allocate_shared_bandwidth(
        self,
        client: ClientProfile,
        direction: str,
        time_ms: float,
        payload_bytes: int,
    ) -> tuple[float, float, float, float, str]:
        wireless_cfg = self.cfg["clients"].get("shared_wireless", {})
        active_clients = self._active_clients()
        if not active_clients:
            active_clients = [client]
        baseline = str(
            wireless_cfg.get(
                f"{direction}_allocator",
                wireless_cfg.get("allocator", "proportional"),
            )
        ).lower()

        total_bandwidth_mhz = float(
            wireless_cfg.get(
                f"total_{direction}_bandwidth_mhz",
                wireless_cfg.get("total_bandwidth_mhz", 20.0),
            )
        )
        raw_scores: dict[int, float] = {}
        for active_client in active_clients:
            demand_bytes = self._estimate_active_payload_bytes(
                active_client,
                direction,
                current_client=client,
                current_payload_bytes=payload_bytes,
            )
            raw_scores[active_client.client_id] = self._bandwidth_allocation_score(
                active_client,
                baseline,
                direction,
                demand_bytes,
                time_ms,
            )
        total_raw = sum(max(1e-6, score) for score in raw_scores.values())
        client_bandwidth_mhz = (
            total_bandwidth_mhz
            * max(1e-6, raw_scores.get(client.client_id, 1.0))
            / total_raw
        )
        snr_db = self._current_snr_db(client, direction, time_ms)
        spectral_efficiency = self._spectral_efficiency_from_snr_db(snr_db)
        rate_mbps = client_bandwidth_mhz * spectral_efficiency
        return client_bandwidth_mhz, rate_mbps, snr_db, spectral_efficiency, baseline

    def _estimate_active_payload_bytes(
        self,
        client: ClientProfile,
        direction: str,
        current_client: ClientProfile,
        current_payload_bytes: int,
    ) -> int:
        if client.client_id == current_client.client_id:
            return current_payload_bytes
        if direction == "uplink":
            return estimate_uplink_bytes_from_gamma(
                max(0, client.gamma),
                distribution_payload=self.controller.proposal_distribution_payload,
                vocab_size=self.controller.proposal_vocab_size,
            )
        token_count = max(1, min(client.gamma + 1, client.remaining_tokens))
        return estimate_downlink_bytes_from_token_count(token_count)

    def _bandwidth_allocation_score(
        self,
        client: ClientProfile,
        baseline: str,
        direction: str,
        payload_bytes: int,
        time_ms: float,
    ) -> float:
        weight = max(1e-6, client.wireless_weight)
        if baseline == "equal":
            return 1.0
        if baseline == "proportional":
            return weight
        if baseline == "queue-weighted":
            queue_signal = client.z_queue if direction == "downlink" else client.device_queue
            return weight * max(1.0, 1.0 + queue_signal)
        if baseline == "square-root":
            if direction == "uplink":
                spectral_efficiency = self._spectral_efficiency_from_snr_db(
                    self._current_snr_db(client, direction, time_ms)
                )
                payload_bits_per_token = 0.0
                if client.gamma > 0:
                    payload_bits_per_token = (8.0 * max(0.0, float(payload_bytes))) / float(
                        client.gamma
                    )
                paper_weight = paper_square_root_allocation_weight(
                    queue_price=client.device_queue,
                    payload_bits_per_token=payload_bits_per_token,
                    gamma=client.gamma,
                    spectral_efficiency=spectral_efficiency,
                )
                if paper_weight > 0.0:
                    return paper_weight
            return weight * math.sqrt(max(1.0, payload_bytes))
        raise ValueError(
            "shared_wireless allocator must be one of: "
            "equal, proportional, queue-weighted, square-root"
        )

    @staticmethod
    def _spectral_efficiency_from_snr_db(snr_db: float) -> float:
        return spectral_efficiency_from_snr_db(snr_db)

    @staticmethod
    def _current_snr_db(client: ClientProfile, direction: str, time_ms: float) -> float:
        return current_snr_db(client, direction, time_ms)

    def _stalled_arrival_ms(
        self, client: ClientProfile, round_start_ms: float, server_arrival_ms: float
    ) -> float:
        """Arrival of the request of this round, later than its own time in the one
        round of simulation.stall_event: the first of the client that starts at or
        after the start of the event."""
        event = getattr(self, "_stall_event", None)
        if (
            event is None
            or self._stall_done
            or client.client_id != event.client
            or round_start_ms < event.start_ms
        ):
            return server_arrival_ms
        self._stall_done = True
        if event.delay_ms is None:
            return max(server_arrival_ms, self.measurement_end_ms)
        return server_arrival_ms + event.delay_ms

    def _advance_virtual_timeline(
        self,
        client: ClientProfile,
        draft_latency_ms: float,
        upload_ms: float,
        download_ms: float,
        server_arrival_ms: float,
        batch_ready_ms: float,
        batch_start_ms: float,
        verify_finish_ms: float,
        stall_delay_ms: float = 0.0,
    ) -> dict[str, float]:
        draft_start_ms = client.virtual_time_ms
        draft_finish_ms = draft_start_ms + draft_latency_ms
        uplink_start_ms = draft_finish_ms
        expected_server_arrival_ms = uplink_start_ms + client.rtt_ms / 2.0 + upload_ms + stall_delay_ms
        assert abs(server_arrival_ms - expected_server_arrival_ms) <= 1e-6
        assert batch_ready_ms + 1e-6 >= server_arrival_ms
        assert batch_start_ms + 1e-6 >= batch_ready_ms
        assert verify_finish_ms + 1e-6 >= batch_start_ms
        self.virtual_target_available_at_ms = verify_finish_ms
        client_receive_ms = verify_finish_ms + client.rtt_ms / 2.0 + download_ms
        client.virtual_start_time_ms = draft_start_ms
        client.virtual_time_ms = client_receive_ms
        self.virtual_system_time_ms = max(self.virtual_system_time_ms, client_receive_ms)
        return {
            "draft_start_ms": draft_start_ms,
            "draft_finish_ms": draft_finish_ms,
            "uplink_start_ms": uplink_start_ms,
            "server_arrival_ms": server_arrival_ms,
            "batch_ready_ms": batch_ready_ms,
            "batch_start_ms": batch_start_ms,
            "verify_finish_ms": verify_finish_ms,
            "client_receive_ms": client_receive_ms,
            "virtual_round_latency_ms": client_receive_ms - draft_start_ms,
        }

    def _make_clients(self, samples, num_clients: int | None = None) -> list[ClientProfile]:
        c = self.cfg["clients"]
        configured_num_clients = int(self.cfg["simulation"]["num_clients"])
        num_clients = int(num_clients) if num_clients is not None else configured_num_clients
        if num_clients <= 0:
            raise ValueError("simulation.num_clients must be greater than zero")

        # eq. (formulation) heterogeneous acceptance diagnostic: client_classes may each
        # declare their own dataset override (client_classes.<name>.dataset), so different
        # groups of clients get genuinely different real measured acceptance rates instead
        # of all sharing one global sample pool.
        assigned_names: list[str] = []
        assigned_cfgs: list[dict] = []
        for i in range(num_clients):
            name, cfg = self._sample_client_class(c)
            assigned_names.append(name)
            assigned_cfgs.append(cfg)

        shards: list = [None] * num_clients

        if self._nested_population:
            # Section 4: fixed per-client prompt block, so the client set
            # for N is a strict prefix of the client set for any N' > N.
            # Homogeneous single-dataset only (pilot / Exp1 "start
            # homogeneous"). Per-client params are already index-deterministic
            # (RNG seeded once, consumed in client-index order below), so
            # only the prompt assignment needs to change here.
            from collections import deque as _deque
            import hashlib as _hashlib
            import json as _json

            qpc = self._nested_qpc
            for i in range(num_clients):
                shards[i] = _deque(samples[i * qpc : (i + 1) * qpc])
            # simulation.nested_class_datasets: honour client_classes.<name>.dataset
            # in nested mode (default False = old behaviour: every client draws
            # from the global dataset). Client i of class k gets block
            # rank_k(i) of class k's own pool, where rank_k(i) counts earlier
            # clients of the same class, so the assignment of client i does not
            # depend on clients after it.
            if bool(self.cfg["simulation"].get("nested_class_datasets", False)):
                class_pools: dict[str, list] = {}
                class_rank: dict[str, int] = {}
                for i in range(num_clients):
                    override = assigned_cfgs[i].get("dataset")
                    if not override:
                        continue
                    name = assigned_names[i]
                    if name not in class_pools:
                        class_dataset_cfg = dict(self.cfg["dataset"])
                        class_dataset_cfg.update(override)
                        class_dataset_cfg["num_questions"] = self._nested_n_max * qpc
                        class_pools[name] = list(load_samples(class_dataset_cfg))
                        self.samples.extend(class_pools[name])
                    rank = class_rank.get(name, 0)
                    class_rank[name] = rank + 1
                    block = class_pools[name][rank * qpc : (rank + 1) * qpc]
                    if len(block) < qpc:
                        raise ValueError(
                            f"class {name}: pool too small for nested block {rank} (qpc={qpc})"
                        )
                    shards[i] = _deque(block)
            fp_payload = _json.dumps(
                {
                    "seed": int(self.cfg["simulation"]["seed"]),
                    "n_max": self._nested_n_max,
                    "qpc": qpc,
                    "clients": [
                        {
                            "i": i,
                            "class": assigned_names[i],
                            "prompt_ids": [str(s.sample_id) for s in list(shards[i])],
                        }
                        for i in range(num_clients)
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self.population_fingerprint = _hashlib.sha256(
                fp_payload.encode("utf-8")
            ).hexdigest()[:16]
        else:
            default_indices = [
                i for i in range(num_clients) if not assigned_cfgs[i].get("dataset")
            ]
            if default_indices:
                default_shards = shard_round_robin(samples, len(default_indices))
                for slot, i in enumerate(default_indices):
                    shards[i] = default_shards[slot]

            override_groups: dict[str, list[int]] = {}
            for i, cfg in enumerate(assigned_cfgs):
                override = cfg.get("dataset")
                if override:
                    override_groups.setdefault(assigned_names[i], []).append(i)
            for class_name, indices in override_groups.items():
                class_dataset_cfg = dict(self.cfg["dataset"])
                class_dataset_cfg.update(assigned_cfgs[indices[0]]["dataset"])
                class_samples = load_samples(class_dataset_cfg)
                self.samples.extend(class_samples)
                class_shards = shard_round_robin(class_samples, len(indices))
                for slot, i in enumerate(indices):
                    shards[i] = class_shards[slot]

        speed_factors = getattr(self, "_draft_speed_factors", None)
        clients: list[ClientProfile] = []
        for i in range(num_clients):
            draft_device = self.workers[i % len(self.workers)].device
            client_class_name, class_cfg = assigned_names[i], assigned_cfgs[i]
            draft_slowdown = float(class_cfg.get("draft_slowdown", 1.0))
            base_draft_tps = self._sample_range(
                c, "draft_tokens_per_second_range", [20.0, 60.0]
            )
            if speed_factors is not None:
                base_draft_tps *= speed_factors[i * len(speed_factors) // num_clients]
            clients.append(
                ClientProfile(
                    client_id=i,
                    prompt_queue=shards[i],
                    draft_model_id=str(self.cfg["models"]["draft"]),
                    draft_device_class=client_class_name,
                    draft_tokens_per_second=base_draft_tps / max(1e-6, draft_slowdown),
                    draft_fixed_latency_ms=self._sample_range(
                        class_cfg, "draft_fixed_latency_ms_range", c.get("draft_fixed_latency_ms_range", [5.0, 20.0])
                    ),
                    rtt_ms=self._sample_range(class_cfg, "rtt_ms", c["rtt_ms_range"]),
                    uplink_mbps=self._sample_range(class_cfg, "uplink_mbps", c["uplink_mbps_range"]),
                    downlink_mbps=self._sample_range(
                        class_cfg,
                        "downlink_mbps",
                        c.get("downlink_mbps_range", c["uplink_mbps_range"]),
                    ),
                    packet_loss=self._sample_range(
                        class_cfg, "packet_loss", c.get("packet_loss_range", [0.0, 0.0])
                    ),
                    channel_model=str(
                        class_cfg.get(
                            "channel_model",
                            c.get("channel_model", "iid_block_fading"),
                        )
                    ).lower(),
                    uplink_base_snr_db=self._sample_range(
                        class_cfg,
                        "uplink_base_snr_db",
                        c.get("uplink_base_snr_db_range", [8.0, 18.0]),
                    ),
                    downlink_base_snr_db=self._sample_range(
                        class_cfg,
                        "downlink_base_snr_db",
                        c.get("downlink_base_snr_db_range", [10.0, 20.0]),
                    ),
                    uplink_snr_jitter_db=self._sample_range(
                        class_cfg,
                        "uplink_snr_jitter_db",
                        c.get("uplink_snr_jitter_db_range", [1.0, 4.0]),
                    ),
                    downlink_snr_jitter_db=self._sample_range(
                        class_cfg,
                        "downlink_snr_jitter_db",
                        c.get("downlink_snr_jitter_db_range", [1.0, 4.0]),
                    ),
                    snr_period_ms=self._sample_range(
                        class_cfg,
                        "snr_period_ms",
                        c.get("snr_period_ms_range", [500.0, 3000.0]),
                    ),
                    snr_block_duration_ms=self._sample_range(
                        class_cfg,
                        "snr_block_duration_ms",
                        c.get("snr_block_duration_ms_range", [100.0, 100.0]),
                    ),
                    snr_phase_rad=random.uniform(0.0, 2.0 * math.pi),
                    channel_seed=int(self.cfg["simulation"]["seed"]),
                    wireless_weight=float(class_cfg.get("wireless_weight", 1.0)),
                    diagnostic_priority_multiplier=float(
                        c.get("diagnostic_priority_multiplier", {}).get(
                            client_class_name, 1.0
                        )
                    ),
                    alpha_prior_success=float(self.learning_cfg.get("alpha_prior_success", 1.0)),
                    alpha_prior_failure=float(self.learning_cfg.get("alpha_prior_failure", 1.0)),
                    alpha_ucb_scale=float(
                        self.learning_cfg.get(
                            "ucb_coefficient",
                            self.learning_cfg.get("alpha_ucb_scale", 1.0),
                        )
                    ),
                    alpha_discount=float(self.learning_cfg.get("discount", 1.0)),
                    alpha_learning_mode=str(
                        self.learning_cfg.get("mode", "bernstein_censored")
                    ).lower().replace("discounted_ucb", "bernstein_censored_discounted"),
                    alpha_profile_mode=str(
                        self.learning_cfg.get("profile_mode", "position")
                    ).lower(),
                    alpha_window_size=int(self.learning_cfg.get("window_size", 0)),
                    alpha_confidence_delta=float(
                        self.learning_cfg.get("confidence_delta", 0.05)
                    ),
                    alpha_min_value=float(self.learning_cfg.get("alpha_min", 1e-6)),
                    alpha_max_value=float(self.learning_cfg.get("alpha_max", 1.0 - 1e-6)),
                    draft_speed_multiplier=draft_slowdown,
                    cycle_prompts=bool(getattr(self, "_cycle_prompts", False)),
                )
            )
        return clients

    async def run(self) -> None:
        if getattr(self, "_pending_joiners", None):
            self._join_events = {cid: asyncio.Event() for cid in self._pending_joiners}
        gc_was_enabled = gc.isenabled()
        if getattr(self, "_isolate_gc", False):
            gc.collect()
            gc.freeze()
            gc.disable()
        await self.verifier.start()
        try:
            await asyncio.gather(*(self._run_client(client) for client in self.clients))
        finally:
            await self.verifier.close()
            if getattr(self, "_isolate_gc", False) and gc_was_enabled:
                gc.enable()
        self._write_results()

    def _past_measurement_end(self, client: ClientProfile) -> bool:
        return (
            self.stop_at_measurement_end
            and self.measurement_end_ms is not None
            and client.virtual_time_ms >= self.measurement_end_ms
        )

    def _all_clients_waiting(self) -> bool:
        pending = getattr(self, "_pending_joiners", ())
        return all(
            client.client_id in self._done_clients
            or client.client_id in self._awaiting_verify
            or client.client_id in pending
            for client in self.clients
        )

    def _wake_ready_joiners(self) -> None:
        pending = getattr(self, "_pending_joiners", None)
        if not pending:
            return
        join_at = getattr(self, "_join_at_ms", {})
        join_events = getattr(self, "_join_events", {})
        verifier = getattr(self, "verifier", None)
        free_ms = float(getattr(verifier, "server_available_at_ms", 0.0)) if verifier is not None else 0.0
        waiting = getattr(getattr(verifier, "server_queue", None), "waiting", None) or []
        head_ms = float(waiting[0].arrival_time) if waiting else None
        all_others_done = all(
            c.client_id in self._done_clients or c.client_id in pending for c in self.clients
        )
        other_bound = float("inf")
        for c in self.clients:
            if c.client_id in self._done_clients or c.client_id in self._awaiting_verify or c.client_id in pending:
                continue
            other_bound = min(other_bound, float(c.virtual_time_ms))
        released_bound = getattr(verifier, "_released_bound", None) or {}
        for rcid, rbound in released_bound.items():
            if int(rcid) not in pending:
                other_bound = min(other_bound, float(rbound))
        min_pending_t = min(float(join_at.get(cid, float("inf"))) for cid in pending)
        for cid in list(pending):
            t_join = float(join_at.get(cid, float("inf")))
            if (all_others_done and t_join <= min_pending_t) or free_ms >= t_join or (
                head_ms is not None and head_ms >= t_join and other_bound >= t_join
            ):
                ev = join_events.get(cid)
                if ev is not None and not ev.is_set():
                    ev.set()

    def _next_arrival_lower_bound(self) -> float:
        """A client that is not waiting on the verifier will next arrive at
        the server no earlier than its current virtual time."""
        self._wake_ready_joiners()
        bound = float("inf")
        for client in self.clients:
            if client.client_id in self._done_clients or client.client_id in self._awaiting_verify:
                continue
            bound = min(bound, client.virtual_time_ms)
        return bound

    def _clients_at_work(self) -> list[int]:
        """Clients that are neither waiting on the verifier nor done."""
        pending = getattr(self, "_pending_joiners", ())
        return [
            client.client_id
            for client in self.clients
            if client.client_id not in self._done_clients
            and client.client_id not in self._awaiting_verify
            and client.client_id not in pending
        ]

    def _init_joiner_active_mean_z(self, client: ClientProfile) -> None:
        """Initialize a Target-LIFT joiner's deficit Z at the active-set mean with clean slot state."""
        active_ids = getattr(self, "_active_client_ids", None)
        if active_ids is None:
            peers = [c for c in self.clients if c.client_id != client.client_id]
        else:
            peers = [
                self._clients_by_id[cid]
                for cid in sorted(active_ids)
                if cid != client.client_id and cid in self._clients_by_id
            ]
        if peers:
            client.z_queue = math.fsum(float(c.z_queue) for c in peers) / len(peers)
            self.controller._slot_state.pop(client.client_id, None)

    async def _run_client(self, client: ClientProfile) -> None:
        try:
            pending = getattr(self, "_pending_joiners", None)
            if pending and client.client_id in pending:
                ev = getattr(self, "_join_events", {}).get(client.client_id)
                if ev is not None:
                    self._wake_ready_joiners()
                    await ev.wait()
                pending.discard(client.client_id)
                if getattr(self, "_lift_join_active_mean", False):
                    self._init_joiner_active_mean_z(client)
                if getattr(self, "_active_client_ids", None) is not None:
                    self._active_client_ids.add(client.client_id)
                client.virtual_time_ms = float(
                    getattr(self, "_join_at_ms", {}).get(client.client_id, client.virtual_time_ms)
                )
            await self._run_client_rounds(client)
        finally:
            pending = getattr(self, "_pending_joiners", None)
            if pending:
                pending.discard(client.client_id)
            if getattr(self, "_active_client_ids", None) is not None:
                self._active_client_ids.discard(client.client_id)
            self._done_clients.add(client.client_id)
            self._wake_ready_joiners()
            exited = getattr(self.verifier, "client_exited", None)
            if exited is not None:
                exited(client.client_id)
            else:
                self.verifier.notify()

    async def _run_client_rounds(self, client: ClientProfile) -> None:
        while not self._past_measurement_end(client) and client.start_next_sample():
            assert client.current_sample is not None
            worker = self.workers[client.client_id % len(self.workers)]
            await worker.reset_client(client.client_id)
            self.target.set_confirmed_prefix(client.client_id, [])
            sample_round = 0
            while client.remaining_tokens > 0:
                if self._past_measurement_end(client):
                    print(
                        f"client={client.client_id:02d} stopped at measurement end "
                        f"virtual_ms={client.virtual_time_ms:.1f}"
                    )
                    return
                reached_eos = await self._run_round(client, sample_round)
                sample_round += 1
                leave_t = getattr(self, "_leave_at_ms", {}).get(client.client_id)
                if leave_t is not None and client.virtual_time_ms >= leave_t:
                    lag_rule = getattr(self, "_lag_rule", None)
                    if lag_rule is not None:
                        lag_rule.stays(client.client_id, client.virtual_time_ms)
                    if getattr(self, "_active_client_ids", None) is not None:
                        self._active_client_ids.discard(client.client_id)
                    if reached_eos or client.remaining_tokens <= 0:
                        client.samples_completed += 1
                    return
                if reached_eos:
                    break
            client.samples_completed += 1
            print(
                f"client={client.client_id:02d} completed sample={client.current_sample.sample_id} "
                f"tokens={client.generated_for_sample} rounds={sample_round}"
            )

    async def _run_round(self, client: ClientProfile, round_id: int) -> bool:
        assert client.current_sample is not None
        self.total_rounds += 1
        context_token_ids = self.target.build_context_token_ids(
            client.current_sample.prompt, client.history_token_ids
        )
        (
            estimated_verifier_budget,
            estimated_verifier_regime,
            estimated_theta_f_ms_per_token,
        ) = self.verifier.estimate_verify_budget_signal(
            context_length=len(context_token_ids),
            incoming_requests=1,
        )
        self.controller.set_verifier_budget_signal(estimated_verifier_budget)
        self.controller.set_verifier_regime_signal(estimated_verifier_regime)
        self.controller.set_verifier_theta_f_signal(estimated_theta_f_ms_per_token)
        self.controller.set_active_client_signal(len(self._active_clients()))
        remaining = client.remaining_tokens
        # Section 4.2: capture the causal rate signal actually consumed by
        # THIS gamma decision, before this round's own allocation updates
        # it for the next round.
        gamma_rate_signal_mbps = self.controller.estimated_uplink_rate_mbps(client)
        gamma_rate_signal_age_rounds = self.controller.uplink_rate_signal_age_rounds(client)
        server_queue_before = self.controller.server_queue
        self.controller.last_decision_terms = {}
        self.controller.goodspeed_population = [c.client_id for c in self._active_clients()]
        depth_work, request_work, receipt_work = WorkTimer(), WorkTimer(), WorkTimer()
        with depth_work:
            selected_gamma = self.controller.choose_gamma(client, self.total_rounds)
        decision_terms = dict(self.controller.last_decision_terms)
        gamma = min(selected_gamma, max(0, remaining - 1))
        client.gamma = gamma
        worker = self.workers[client.client_id % len(self.workers)]
        round_start = time.perf_counter()

        if gamma > 0:
            draft_confirmed_length = await worker.confirmed_length(client.client_id)
            if draft_confirmed_length is not None:
                assert draft_confirmed_length == len(context_token_ids)
            draft_wall_start = time.perf_counter()
            draft = await worker.generate(
                DraftRequest(
                    client_id=client.client_id,
                    context_token_ids=context_token_ids,
                    gamma=gamma,
                    temperature=self.sampling_temperature,
                )
            )
            draft_wall_latency_ms = (time.perf_counter() - draft_wall_start) * 1000.0
        else:
            draft = DraftResult(
                client.client_id,
                [],
                [],
                "",
                0.0,
                -1,
                distribution_payload="delta_proposal",
            )
            draft_wall_latency_ms = 0.0

        upload_ms = 0.0
        download_ms = 0.0
        upload_bytes = 0
        download_bytes = 0
        uplink_bandwidth_mhz = 0.0
        downlink_bandwidth_mhz = 0.0
        uplink_rate_mbps = client.uplink_mbps
        downlink_rate_mbps = client.downlink_mbps
        uplink_allocator = "proportional"
        downlink_allocator = "proportional"
        uplink_snr_db = client.uplink_base_snr_db
        downlink_snr_db = client.downlink_base_snr_db
        uplink_spectral_efficiency = 0.0
        downlink_spectral_efficiency = 0.0
        draft_edge_latency_ms = resolve_effective_draft_latency_ms(
            mode=self.draft_execution_mode,
            measured_gpu_latency_ms=draft.latency_ms,
            measured_wall_latency_ms=draft_wall_latency_ms,
            fixed_latency_ms=client.draft_fixed_latency_ms,
            speed_multiplier=client.draft_speed_multiplier,
            draft_tokens=gamma,
            draft_tokens_per_second=client.draft_tokens_per_second,
        )
        draft_wait_ms = draft_queue_wait_ms(
            measured_gpu_latency_ms=draft.latency_ms,
            measured_wall_latency_ms=draft_wall_latency_ms,
        )
        if gamma > 0:
            upload_bytes = estimate_uplink_bytes(draft, vocab_size=self.target.vocab_size)
            (
                uplink_bandwidth_mhz,
                uplink_rate_mbps,
                uplink_snr_db,
                uplink_spectral_efficiency,
                uplink_allocator,
            ) = self._allocate_shared_bandwidth(
                client,
                "uplink",
                client.virtual_time_ms + draft_edge_latency_ms,
                upload_bytes,
            )
            # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 4.2:
            # feed the REALIZED allocation back to the controller so the
            # NEXT gamma decision for this client uses it as r_tilde_i
            # (causal -- this round's own decision already happened).
            self.controller.observe_uplink_allocation(client.client_id, uplink_rate_mbps)
            upload_ms = self._transfer_time_ms(
                upload_bytes, uplink_rate_mbps, client.packet_loss
            )

        draft_start_ms = client.virtual_time_ms
        draft_finish_ms = draft_start_ms + draft_edge_latency_ms
        own_arrival_ms = draft_finish_ms + client.rtt_ms / 2.0 + upload_ms
        # The request is handed over at once in real time, also in the round of a
        # stall event. Only its arrival on the virtual clock is later, so the
        # batcher never waits for the stalled client.
        server_arrival_ms = self._stalled_arrival_ms(client, draft_start_ms, own_arrival_ms)
        stall_delay_ms = server_arrival_ms - own_arrival_ms
        # WISP Eq. 6 estimates the accepted tokens of a round as acceptance x drafted tokens,
        # so its acceptance is per drafted token. Every other scheduler keeps alpha_hat.
        is_wisp = getattr(self.verifier, "scheduler_name", "") == "wisp"
        acceptance_rate = client.accepted_per_drafted() if is_wisp else client.alpha_hat
        with request_work:   # what the batch choice reads of this request
            # AUC_ACHIEVABLE_REGION_DIAGNOSTIC.md eq. in Section 4:
            # w_i = m_{c(i)} * (V + Z_i). diagnostic_priority_multiplier
            # defaults to 1.0 (no-op) unless clients.diagnostic_priority_multiplier
            # is set in config, so this does not change any prior experiment.
            weight = client.diagnostic_priority_multiplier * (
                (self.controller.V if self.service_weight_v is None else self.service_weight_v)
                + self.controller.capacity_dpp_weighted_z(client)
            )
            acceptance_profile = self._value_acceptance_profile(client, gamma)
        # no await between this add and the queue put inside submit(), so
        # the batcher never sees the client as neither drafting nor queued
        self._awaiting_verify.add(client.client_id)
        batch_metadata, verification = await self.verifier.submit(
            client_id=client.client_id,
            context_token_ids=context_token_ids,
            draft=draft,
            remaining_tokens=remaining,
            server_arrival_ms=server_arrival_ms,
            weight=weight,
            deadline=(
                wisp_round_deadline_ms(
                    draft_start_ms,
                    wisp_expected_tokens(acceptance_rate, gamma),
                    self.controller.min_tps,
                    client.rtt_ms,
                )
                if is_wisp
                else None
            ),
            expected_acceptance_rate=acceptance_rate,
            expected_acceptance_profile=acceptance_profile,
            # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6:
            # only used by the capacity_knapsack value_fn (0.0 default is a
            # no-op for every legacy scheduler, see verification_queue.py).
            server_queue_price=self.controller.server_queue,
            theta_f_ms_per_token=self.controller.current_verifier_theta_f_ms_per_token,
            starts_question=round_id == 0,
        )
        self._awaiting_verify.discard(client.client_id)
        batch_id = batch_metadata.batch_id
        verification_batch_size = batch_metadata.batch_size

        # The answer of the verifier tells the client how many of its drafted tokens were verified: all of them, unless
        # controller.lag_rule_shorten_to_fit dropped some. The acceptance counts see the verified ones only.
        dropped_by_client = batch_metadata.lag_rule_dropped_by_client
        own_dropped = 0 if dropped_by_client is None else dict(dropped_by_client)[int(client.client_id)]
        verified_gamma = gamma - own_dropped

        committed = verification.committed_token_ids
        await worker.commit(client.client_id, committed)
        client.history_token_ids.extend(committed)
        self.target.set_confirmed_prefix(client.client_id, client.history_token_ids)
        committed_length = await worker.confirmed_length(client.client_id)
        if committed_length is not None:
            assert committed_length == len(
                self.target.build_context_token_ids(
                    client.current_sample.prompt, client.history_token_ids
                )
            )
        target_prefix_hash = self.target.confirmed_prefix_hash(client.client_id)
        assert target_prefix_hash == self._prefix_hash(client.history_token_ids)
        useful = verification.useful_token_count
        if useful > 0:
            download_bytes = estimate_downlink_bytes(verification)
            (
                downlink_bandwidth_mhz,
                downlink_rate_mbps,
                downlink_snr_db,
                downlink_spectral_efficiency,
                downlink_allocator,
            ) = self._allocate_shared_bandwidth(
                client,
                "downlink",
                batch_metadata.verify_finish_ms,
                download_bytes,
            )
            download_ms = self._transfer_time_ms(
                download_bytes, downlink_rate_mbps, client.packet_loss
            )
        client.generated_for_sample += useful
        client.generated_tokens += useful
        with receipt_work:
            if gamma > 0:
                client.observe_acceptance_feedback(
                    proposed_tokens=verified_gamma,
                    accepted_length=verification.accepted_length,
                    inspected_tokens=len(verification.acceptance_probabilities),
                )
                client.speculative_rounds += 1
            client.refresh_learning_stats(self.total_rounds)
        client.drafted_tokens += gamma
        client.accepted_tokens += verification.accepted_length
        client.useful_tokens += useful
        client.rounds_completed += 1

        wall_round_latency_ms = (time.perf_counter() - round_start) * 1000.0
        virtual_timing = self._advance_virtual_timeline(
            client=client,
            draft_latency_ms=draft_edge_latency_ms,
            upload_ms=upload_ms,
            download_ms=download_ms,
            server_arrival_ms=server_arrival_ms,
            batch_ready_ms=batch_metadata.batch_ready_ms,
            batch_start_ms=batch_metadata.batch_start_ms,
            verify_finish_ms=batch_metadata.verify_finish_ms,
            stall_delay_ms=stall_delay_ms,
        )
        with receipt_work:
            self.controller.observe_batch_fill(
                batch_id=batch_id,
                token_cost=batch_metadata.batch_token_cost,
                budget=batch_metadata.batch_token_budget,
            )
            if self.server_queue_work == "backlog":
                lambda_price = self.controller.observe_server_backlog(
                    batch_id=batch_id,
                    backlog_ms=self.controller.current_verifier_theta_f_ms_per_token
                    * batch_metadata.backlog_token_cost,
                )
            else:
                lambda_price = self.controller.observe_server_batch(
                    batch_id=batch_id,
                    verify_finish_ms=batch_metadata.verify_finish_ms,
                    theta_f_ms_per_token=(
                        self.controller.current_verifier_theta_f_ms_per_token
                        if self.server_queue_work == "theta_f"
                        else batch_metadata.theta_f_ms_per_token
                    ),
                    verifier_token_cost=batch_metadata.batch_token_cost,
                )
            lag_rule = getattr(self, "_lag_rule", None)
            lag_obs_n = None
            if lag_rule is not None:
                lag_obs_n = lag_rule.on_receipt(
                    client_id=client.client_id,
                    n_tok=useful,
                    rec_t=virtual_timing["client_receive_ms"],
                    arrival_ms=server_arrival_ms,
                    uplink_ms=client.rtt_ms / 2.0 + upload_ms,
                )
        round_latency_ms = virtual_timing["virtual_round_latency_ms"]
        edge_finish_ms = virtual_timing["uplink_start_ms"] + upload_ms
        tau_d_ms = self.controller._draft_time_ms_per_token(client)
        kappa_bits_per_token = self.controller._uplink_kappa_bits_per_token()
        kappa_over_r_ms = self.controller._network_time_ms_for_kappa_bits(
            client=client,
            kappa_bits_per_token=kappa_bits_per_token,
            rate_mbps=uplink_rate_mbps,
        )
        paper_edge_service_ms = gamma * (tau_d_ms + kappa_over_r_ms)
        with receipt_work:
            slot_observation = self.controller.update(
                client,
                useful_tokens=useful,
                client_receive_ms=virtual_timing["client_receive_ms"],
                edge_finish_ms=edge_finish_ms,
                gamma=gamma,
                tau_d_ms=tau_d_ms,
                kappa_over_r_ms=kappa_over_r_ms,
            )

        record: dict[str, object] = {
            "client_id": client.client_id,
            "sample_id": client.current_sample.sample_id,
            "dataset_name": client.current_sample.dataset_name,
            "prompt": client.current_sample.prompt,
            "sample_start_time_ms": client.sample_start_time_ms,
            "experiment_warmup_end_ms": self.measurement_start_ms,
            "experiment_measurement_end_ms": self.measurement_end_ms,
            "round_id": round_id,
            "verification_batch_id": batch_id,
            "verification_batch_size": verification_batch_size,
            "verification_batch_token_cost": batch_metadata.batch_token_cost,
            "verification_batch_token_budget": batch_metadata.batch_token_budget,
            "estimated_verifier_budget": estimated_verifier_budget,
            "estimated_verifier_regime": estimated_verifier_regime,
            "verification_scheduler": batch_metadata.scheduler_name,
            "batch_scheduler": batch_metadata.scheduler_name,
            "verification_batch_service_ms": batch_metadata.modeled_batch_service_ms,
            "verification_batch_measured_service_ms": batch_metadata.measured_batch_service_ms,
            "verification_batch_eligible": batch_metadata.eligible_requests,
            "verification_batch_clients_drafting": batch_metadata.clients_drafting,
            # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6.3
            "batch_fill_ratio": (
                batch_metadata.batch_token_cost / batch_metadata.batch_token_budget
                if batch_metadata.batch_token_budget else 0.0
            ),
            "sum_capacity_value": batch_metadata.sum_capacity_value,
            "server_queue_before": server_queue_before,
            "server_queue_after": self.controller.server_queue,
            "forced_service": batch_metadata.forced_service,
            "controller_policy": self.controller.policy,
            "controller_V": self.controller.V,
            "population_fingerprint": self.population_fingerprint,
            "n_active": len(self.clients),
            "x_requirement": self.controller.min_tps,
            "control_slot_ms": self.controller.slot_ms,
            "control_slot_index": slot_observation.slot_index,
            "slot_useful_tokens": slot_observation.slot_useful_tokens,
            "worker_id": draft.worker_id,
            "selected_gamma": selected_gamma,
            "gamma": gamma,
            "accepted_length": verification.accepted_length,
            "committed_token_count": verification.useful_token_count,
            "committed_correction_token": verification.correction_token_id is not None,
            "committed_bonus_token": verification.bonus_token_id is not None,
            "acceptance_observed_tokens": len(verification.acceptance_probabilities),
            "acceptance_right_censored": (
                verified_gamma > 0
                and len(verification.acceptance_probabilities) == verified_gamma
                and verification.accepted_length == verified_gamma
            ),
            "useful_tokens": useful,
            "generated_for_sample": client.generated_for_sample,
            "max_new_tokens": client.current_sample.max_new_tokens,
            "reached_eos": verification.reached_eos,
            "finish_reason": verification.finish_reason,
            "alpha_hat": client.alpha_hat,
            "alpha_ucb": client.alpha_ucb,
            "speculative_rounds": client.speculative_rounds,
            "controller_forced_exploration": client.last_forced_exploration,
            "controller_exploration_reason": client.last_exploration_reason,
            "alpha_observed_tokens": client.alpha_observed_tokens,
            "alpha_censored_rounds": client.alpha_censored_rounds,
            "alpha_failure_events": client.alpha_failure_events,
            "z_queue": client.z_queue,
            "device_queue": client.device_queue,
            **decision_terms,
            "server_queue": self.controller.server_queue,
            "lambda_price": lambda_price,
            "rtt_ms": client.rtt_ms,
            "uplink_bandwidth_mhz": uplink_bandwidth_mhz,
            "downlink_bandwidth_mhz": downlink_bandwidth_mhz,
            "uplink_allocator": uplink_allocator,
            "downlink_allocator": downlink_allocator,
            "uplink_rate_mbps": uplink_rate_mbps,
            "realized_uplink_rate_mbps": uplink_rate_mbps,
            "gamma_rate_signal_mbps": gamma_rate_signal_mbps,
            "gamma_rate_signal_age_rounds": gamma_rate_signal_age_rounds,
            "downlink_rate_mbps": downlink_rate_mbps,
            "upload_bytes": upload_bytes,
            "upload_ms": upload_ms,
            "edge_service_ms": paper_edge_service_ms,
            "download_bytes": download_bytes,
            "download_ms": download_ms,
            "downlink_mbps": client.downlink_mbps,
            "uplink_base_snr_db": client.uplink_base_snr_db,
            "downlink_base_snr_db": client.downlink_base_snr_db,
            "uplink_snr_db": uplink_snr_db,
            "downlink_snr_db": downlink_snr_db,
            "uplink_snr_jitter_db": client.uplink_snr_jitter_db,
            "downlink_snr_jitter_db": client.downlink_snr_jitter_db,
            "snr_period_ms": client.snr_period_ms,
            "snr_block_duration_ms": client.snr_block_duration_ms,
            "channel_model": client.channel_model,
            "uplink_spectral_efficiency": uplink_spectral_efficiency,
            "downlink_spectral_efficiency": downlink_spectral_efficiency,
            "wireless_weight": client.wireless_weight,
            "packet_loss": client.packet_loss,
            "draft_model_id": client.draft_model_id,
            "draft_execution_mode": self.draft_execution_mode,
            "draft_device_class": client.draft_device_class,
            "draft_tokens_per_second": client.draft_tokens_per_second,
            "draft_fixed_latency_ms": client.draft_fixed_latency_ms,
            "draft_measured_latency_ms": draft.latency_ms,
            "draft_measured_wall_latency_ms": draft_wall_latency_ms,
            "draft_queue_wait_ms": draft_wait_ms,
            "draft_latency_ms": draft_edge_latency_ms,
            "target_latency_ms": verification.target_latency_ms,
            "round_latency_ms": round_latency_ms,
            "wall_round_latency_ms": wall_round_latency_ms,
            "wall_clock_time_ms": (time.perf_counter() - self.wall_clock_start) * 1000.0,
            # Real time of the server's own work (work_timer.py): elapsed, and processor time of this thread. The two
            # pairs of the batch are the same in every round of the batch.
            "work_depth_ms": depth_work.elapsed_ms,
            "work_depth_cpu_ms": depth_work.cpu_ms,
            "work_request_ms": request_work.elapsed_ms,
            "work_request_cpu_ms": request_work.cpu_ms,
            "work_receipt_ms": receipt_work.elapsed_ms,
            "work_receipt_cpu_ms": receipt_work.cpu_ms,
            "work_batch_ms": batch_metadata.work_batch_ms,
            "work_batch_cpu_ms": batch_metadata.work_batch_cpu_ms,
            "work_batch_update_ms": batch_metadata.work_batch_update_ms,
            "work_batch_update_cpu_ms": batch_metadata.work_batch_update_cpu_ms,
            "virtual_system_time_ms": self.virtual_system_time_ms,
            "virtual_target_available_at_ms": self.virtual_target_available_at_ms,
            "committed_text": verification.committed_text,
        }
        record.update(virtual_timing)
        if getattr(self, "_stall_event", None) is not None:
            record["stall_delay_ms"] = stall_delay_ms
        if lag_rule is not None:
            skipped_map = dict(batch_metadata.lag_rule_skipped_by_client)
            record["lag_skipped_batches"] = skipped_map.get(int(client.client_id), 0)
            record["lag_guard_fired"] = batch_metadata.lag_rule_guard_fired
            record["lag_guard_overdue_placed"] = batch_metadata.lag_rule_overdue_placed
            record["lag_batch_active_set_size"] = batch_metadata.lag_rule_active_set_size
            record["lag_Tbar"] = batch_metadata.lag_rule_tbar
            record["lag_Pbar"] = batch_metadata.lag_rule_pbar
            record["lag_kbar"] = batch_metadata.lag_rule_kbar
            record["lag_obs_n"] = lag_obs_n
            record["lag_batch_complete_time_ms"] = float(batch_metadata.verify_finish_ms)
            if dropped_by_client is not None:   # the first two are of the batch, the last one of this request
                dropped = sum(tokens for _, tokens in dropped_by_client)
                record["lag_shorten_acted"] = dropped > 0
                record["lag_shorten_dropped"] = dropped
                record["lag_shorten_own_dropped"] = own_dropped
        client_receive_ms = float(record["client_receive_ms"])
        in_measurement_window = client_receive_ms >= self.measurement_start_ms
        if self.measurement_end_ms is not None:
            in_measurement_window = (
                in_measurement_window and client_receive_ms <= self.measurement_end_ms
            )
        record["in_warmup_window"] = client_receive_ms < self.measurement_start_ms
        record["in_measurement_window"] = in_measurement_window
        if self.detailed_log:
            record.update(
                {
                    "history_token_ids": list(client.history_token_ids),
                    "context_token_ids": list(context_token_ids),
                    "proposed_token_ids": list(draft.token_ids),
                    "proposed_text": draft.text,
                    "committed_token_ids": list(committed),
                    "target_greedy_token_ids": verification.target_greedy_token_ids,
                    "target_greedy_text": self.target.tokenizer.decode(
                        verification.target_greedy_token_ids,
                        skip_special_tokens=True,
                    ),
                    "draft_cached_clients": (
                        self.workers[draft.worker_id].cache_stats()["cached_clients"]
                        if draft.worker_id >= 0
                        else 0
                    ),
                    "draft_cached_tokens": (
                        self.workers[draft.worker_id].cache_stats()["cached_tokens"]
                        if draft.worker_id >= 0
                        else 0
                    ),
                }
            )
        self.records.append(record)
        if self.detailed_log:
            print(
                f"client={client.client_id:02d} sample={client.current_sample.sample_id} "
                f"round={round_id} batch={batch_id}/{verification_batch_size} gamma={gamma} "
                f"accepted={verification.accepted_length} useful={useful} "
                f"proposed={draft.token_ids} committed={committed} "
                f"progress={client.generated_for_sample}/{client.current_sample.max_new_tokens}"
            )
        else:
            print(
                f"client={client.client_id:02d} sample={client.current_sample.sample_id} "
                f"round={round_id} gamma={gamma} accepted={verification.accepted_length} "
                f"useful={useful} progress={client.generated_for_sample}/{client.current_sample.max_new_tokens}"
            )
        return verification.reached_eos or useful == 0

    def _write_results(self) -> None:
        output = Path(self.cfg["simulation"]["output_csv"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            return
        output_stem = output.stem
        artifacts_dir = output.parent / f"{output_stem}_artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            # union of keys: decision-term diagnostics are absent on some rows
            fieldnames = list(dict.fromkeys(k for record in self.records for k in record))
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)
        df = pd.DataFrame(self.records)
        rounds_parquet = artifacts_dir / "rounds.parquet"
        events_jsonl = artifacts_dir / "events.jsonl"
        run_config_json = artifacts_dir / "run_config.json"
        summary_json = artifacts_dir / "summary.json"
        try:
            df.to_parquet(rounds_parquet, index=False)
        except Exception as exc:
            with (artifacts_dir / "rounds_parquet_error.txt").open("w", encoding="utf-8") as handle:
                handle.write(f"{type(exc).__name__}: {exc}\n")
        decisions = getattr(self.verifier, "wisp_decisions", None)
        if decisions:
            pd.DataFrame(decisions).to_csv(artifacts_dir / "wisp_decisions.csv", index=False)
        self._write_events_jsonl(events_jsonl, df)
        self._write_run_config_json(run_config_json, output_csv=output, artifacts_dir=artifacts_dir)
        self._write_summary_json(summary_json, df, output_csv=output, artifacts_dir=artifacts_dir)
        print(f"Wrote {len(self.records)} records to {output}")

    @staticmethod
    def _triton_version() -> str | None:
        # the imported module, not the dist metadata: the overlay in
        # scripts/setonix_vllm_env.sh shadows the userbase triton
        try:
            import triton

            return f"{triton.__version__} {triton.__file__}"
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _package_version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _git_commit() -> str | None:
        try:
            return (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                .strip()
            )
        except Exception:
            return None

    def _write_run_config_json(
        self,
        path: Path,
        *,
        output_csv: Path,
        artifacts_dir: Path,
    ) -> None:
        payload = {
            "run_id": f"{output_csv.stem}-{int(time.time() * 1000)}",
            "git_commit": self._git_commit(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_path": self.config_path,
            "output_csv": str(output_csv),
            "artifacts_dir": str(artifacts_dir),
            "models": self.cfg.get("models", {}),
            "dataset": self.cfg.get("dataset", {}),
            "dataset_prompt_ids": [sample.sample_id for sample in self.samples],
            "seed": int(self.cfg["simulation"]["seed"]),
            "simulation": self.cfg.get("simulation", {}),
            "controller": self.cfg.get("controller", {}),
            "control": self.cfg.get("control", {}),
            "verification_batching": self.cfg.get("verification_batching", {}),
            "clients": self.cfg.get("clients", {}),
            "experiment": self.cfg.get("experiment", {}),
            "hardware": {
                "platform": platform.platform(),
                "python": sys.version,
                "draft_devices": list(self.cfg.get("models", {}).get("draft_devices", [])),
                "target_replication_factor": int(
                    self.cfg.get("verification_batching", {}).get("target_replication_factor", 1)
                ),
            },
            "verifier_service_time_model": self.verifier.service_time_model,
            "target_verify_mode": getattr(getattr(self, "target", None), "verify_mode", None),
            "causal_batching": getattr(self, "causal_batching", False),
            "stop_at_measurement_end": getattr(self, "stop_at_measurement_end", False),
            "target_enable_prefix_caching": getattr(
                getattr(self, "target", None), "enable_prefix_caching", None
            ),
            "software_versions": {
                "python": platform.python_version(),
                "pandas": self._package_version("pandas"),
                "pyarrow": self._package_version("pyarrow"),
                "torch": self._package_version("torch"),
                "transformers": self._package_version("transformers"),
                "vllm": self._package_version("vllm"),
                "triton": self._triton_version(),
            },
        }
        if getattr(self, "_lag_rule", None) is not None:
            payload["lag_rule_startup"] = self._lag_rule.startup_info()
        if getattr(self, "_lift_join_active_mean", False):
            payload["lift_join_active_mean"] = True
        if getattr(self, "_membership_event", "none") != "none":
            payload["membership_event"] = self._membership_event
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _event_wall_time_ms(
        self,
        record: dict[str, object],
        event_virtual_ms: float,
    ) -> float:
        wall_end_ms = float(record.get("wall_clock_time_ms", 0.0))
        wall_round_latency_ms = max(0.0, float(record.get("wall_round_latency_ms", 0.0)))
        virtual_start_ms = float(record.get("draft_start_ms", 0.0))
        virtual_round_latency_ms = max(0.0, float(record.get("round_latency_ms", 0.0)))
        wall_start_ms = wall_end_ms - wall_round_latency_ms
        if virtual_round_latency_ms <= 1e-9:
            return wall_end_ms
        progress = (event_virtual_ms - virtual_start_ms) / virtual_round_latency_ms
        progress = min(1.0, max(0.0, progress))
        return wall_start_ms + progress * wall_round_latency_ms

    def _write_events_jsonl(self, path: Path, df: pd.DataFrame) -> None:
        event_specs = [
            ("draft_start", "draft_start_ms"),
            ("draft_finish", "draft_finish_ms"),
            ("uplink_start", "uplink_start_ms"),
            ("uplink_finish", None),
            ("server_arrival", "server_arrival_ms"),
            ("batch_start", "batch_start_ms"),
            ("batch_finish", "verify_finish_ms"),
            ("downlink_finish", "client_receive_ms"),
            ("request_complete", "client_receive_ms"),
        ]
        with path.open("w", encoding="utf-8") as handle:
            for record in df.to_dict(orient="records"):
                rtt_half_ms = float(record.get("rtt_ms", 0.0)) / 2.0
                upload_ms = float(record.get("upload_ms", 0.0))
                for event_type, column in event_specs:
                    if event_type == "uplink_finish":
                        event_virtual_ms = float(record.get("uplink_start_ms", 0.0)) + upload_ms
                    else:
                        value = record.get(column) if column is not None else None
                        if value is None or (isinstance(value, float) and math.isnan(value)):
                            continue
                        event_virtual_ms = float(value)
                    event = {
                        "timestamp_virtual_ms": event_virtual_ms,
                        "timestamp_wall_ms": self._event_wall_time_ms(record, event_virtual_ms),
                        "event_type": event_type,
                        "client_id": int(record["client_id"]),
                        "session_id": str(record["sample_id"]),
                        "prompt_id": str(record["sample_id"]),
                        "round_id": int(record["round_id"]),
                        "batch_id": int(record["verification_batch_id"]),
                    }
                    if event_type == "server_arrival":
                        event["uplink_finish_ms"] = event_virtual_ms - rtt_half_ms
                    if event_type == "downlink_finish":
                        event["downlink_start_ms"] = float(record.get("verify_finish_ms", 0.0)) + rtt_half_ms
                    handle.write(json.dumps(event) + "\n")

    def _write_summary_json(
        self,
        path: Path,
        df: pd.DataFrame,
        *,
        output_csv: Path,
        artifacts_dir: Path,
    ) -> None:
        summary = summarize_round_csv(df)
        per_sample = summary.pop("per_sample")
        per_client = summary.pop("per_client")
        if isinstance(per_client, pd.DataFrame) and not per_client.empty:
            sorted_interactivity = sorted(per_client["interactivity_s_per_token"].astype(float).tolist())
            sorted_service_rates = sorted(
                per_client["goodput_tps"].astype(float).tolist()
            )
            summary.update(
                {
                    "per_client_interactivity_s_per_token": per_client[
                        "interactivity_s_per_token"
                    ].astype(float).tolist(),
                    "minimum_interactivity_s_per_token": float(min(sorted_interactivity)),
                    "p10_interactivity_s_per_token": float(
                        pd.Series(sorted_interactivity, dtype=float).quantile(0.10)
                    ),
                    "median_interactivity_s_per_token": float(
                        pd.Series(sorted_interactivity, dtype=float).median()
                    ),
                    "minimum_interactivity_tps": float(min(sorted_service_rates)),
                    "p10_interactivity_tps": float(
                        pd.Series(sorted_service_rates, dtype=float).quantile(0.10)
                    ),
                    "median_interactivity_tps": float(
                        pd.Series(sorted_service_rates, dtype=float).median()
                    ),
                }
            )
        summary.update(
            {
                "run_id": f"{output_csv.stem}",
                "output_csv": str(output_csv),
                "artifacts_dir": str(artifacts_dir),
                "verification_tokens_per_useful_token": (
                    float(df["verification_batch_token_cost"].sum()) / max(1.0, float(df["useful_tokens"].sum()))
                ),
                "target_utilization": float(summary.get("server_utilization", 0.0)),
                "mean_server_queue": float(df["server_queue"].mean()),
                "p95_server_queue": float(df["server_queue"].quantile(0.95)),
                "mean_gamma": float(df["gamma"].mean()),
                "acceptance_rate": float(summary.get("acceptance_rate", 0.0)),
                "per_client_rows": len(per_client) if isinstance(per_client, pd.DataFrame) else 0,
                "per_sample_rows": len(per_sample) if isinstance(per_sample, pd.DataFrame) else 0,
            }
        )
        if getattr(self, "_lag_rule", None) is not None:
            summary["lag_rule"] = self._lag_rule.summary()
        if getattr(self, "_stall_event", None) is not None or getattr(
            getattr(self, "_lag_rule", None), "stall_repair", False
        ):
            # from the start of a round, which is the receipt before it, to the arrival of its request
            summary["max_time_away_ms"] = float((df["server_arrival_ms"] - df["draft_start_ms"]).max())
        if getattr(self, "_lift_join_active_mean", False):
            summary["lift_join_active_mean"] = True
        if getattr(getattr(self, "controller", None), "policy", None) == "goodspeed_orig":
            summary["goodspeed_budget_tokens"] = int(self.controller.goodspeed_budget_tokens)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
