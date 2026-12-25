from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .expectations import expected_useful_tokens, expected_useful_tokens_from_profile
from .models import ClientProfile
from .network import estimate_uplink_bits_per_token, estimate_uplink_bytes_from_gamma


@dataclass(frozen=True)
class SlotObservation:
    slot_index: int
    slot_useful_tokens: int


def paper_index_gamma(
    alpha_hat: float,
    c_value: float,
    gamma_max: int,
) -> int:
    clipped_gamma_max = max(0, int(gamma_max))
    if clipped_gamma_max <= 0:
        return 0
    alpha = min(1.0 - 1e-9, max(1e-9, float(alpha_hat)))
    if c_value <= 0.0:
        return clipped_gamma_max
    if c_value >= 1.0:
        return 0
    gamma = math.ceil(math.log(float(c_value)) / math.log(alpha)) - 1
    return max(0, min(clipped_gamma_max, int(gamma)))


def load_known_alpha_profile(controller_cfg: dict) -> list[float] | dict[int, list[float]] | None:
    """KnownAlpha profile from `controller.known_alpha_profile` (inline list
    or {client_id: list}) or `controller.known_alpha_profile_path` (JSON with
    the same shape, e.g. written by scripts/build_known_alpha_profile.py).
    Returns None when neither is set."""
    inline = controller_cfg.get("known_alpha_profile")
    path = controller_cfg.get("known_alpha_profile_path")
    if inline is not None and path is not None:
        raise ValueError("set only one of known_alpha_profile / known_alpha_profile_path")
    if path is not None:
        with open(Path(path), "r", encoding="utf-8") as f:
            inline = json.load(f)
        if isinstance(inline, dict) and "per_client" in inline:
            inline = inline["per_client"]
    return inline


class OnlineController:
    def __init__(
        self,
        gamma_choices: list[int],
        V: float,
        min_tps: float,
        server_price_scale: float,
        verifier_price_lambda: float = 1.0,
        draft_latency_weight: float = 0.0,
        uplink_latency_weight: float = 0.0,
        policy: str = "adaptive_ucb",
        fixed_gamma: int = 0,
        seed: int = 0,
        slot_ms: float = 100.0,
        min_exploration_rounds: int = 0,
        exploration_gamma: int = 1,
        exploration_epsilon: float = 0.0,
        use_virtual_queues: bool = True,
        proposal_distribution_payload: str = "delta_proposal",
        proposal_vocab_size: int | None = None,
        # --- Phase 3 baselines added on top of the original policy set ---
        # (sim/controllers/{goodspeed,turbospec,fixed_slo,gelato}.py's
        # from-scratch formulations, ported here so they can drive this
        # same real-GPU async simulator instead of only sim/'s closed-form
        # one; "adaptive_index" above already *is* the AUC-controller, see
        # docs/model_choices.md-adjacent commit notes).
        fixed_slo_ms: float = 200.0,
        gelato_v: float | None = None,
        gelato_draft_power_mw: float = 500.0,
        gelato_uplink_power_mw: float = 200.0,
        gelato_energy_budget_mj: float = 50.0,
        # AUC_SPEC Section 4.1.2 KnownAlpha learning ablation: the same
        # capacity_dpp controller, but phi_hat_i uses a FIXED empirical
        # positional acceptance profile instead of the censored-UCB
        # estimate. Either one list [alpha_1, ..., alpha_K] shared by all
        # clients, or {client_id: [alpha_1, ...]}. Not an offline oracle.
        known_alpha_profile: list[float] | dict[int, list[float]] | None = None,
    ) -> None:
        if not gamma_choices:
            raise ValueError("controller.gamma_choices must contain at least one action")
        normalized_choices = sorted({int(choice) for choice in gamma_choices})
        if normalized_choices[0] < 0:
            raise ValueError("controller.gamma_choices cannot contain negative values")
        if 0 not in normalized_choices:
            raise ValueError("controller.gamma_choices must include 0 for target-only mode")
        self.gamma_choices = normalized_choices
        self.V = float(V)
        self.min_tps = min_tps
        self.server_price_scale = server_price_scale
        self.verifier_price_lambda = verifier_price_lambda
        self.draft_latency_weight = draft_latency_weight
        self.uplink_latency_weight = uplink_latency_weight
        self.policy = str(policy).lower()
        self.fixed_gamma = int(fixed_gamma)
        self.rng = random.Random(seed)
        self.slot_ms = float(slot_ms)
        self.min_exploration_rounds = max(0, int(min_exploration_rounds))
        self.exploration_epsilon = min(1.0, max(0.0, float(exploration_epsilon)))
        # turbospec_exploration: apply the same warm-up (min_exploration_rounds)
        # and epsilon exploration used by the adaptive_* policies to TurboSpec,
        # whose point-estimate argmax otherwise can freeze at gamma=0 (no
        # acceptance feedback at gamma=0). False = original TurboSpec.
        self.turbospec_exploration = False
        # capacity_dpp_exploration: apply the same warm-up/epsilon exploration to
        # capacity_dpp (diagnostic for point-estimate acceptance). False = original.
        self.capacity_dpp_exploration = False
        # capacity_dpp.objective_weight: the per-client weight that multiplies the
        # expected useful tokens, in BOTH the depth score and the batch value.
        #   "deficit"   (default): V + Z_i (relative/damped as configured) and the
        #               aged batch weight V_s + w_z (Z_i + x*wait) -- original.
        #   "uniform":  constant V (depth) / V_s (batch): goodput-maximizing.
        #   "beta_fair": V * w_i (depth) / V_s * w_i (batch) with
        #               w_i = r_i^-beta / mean_j r_j^-beta, r_i = cumulative useful
        #               tokens / elapsed virtual time (floored at 0.1 tok/s).
        self.capacity_dpp_objective_weight = "deficit"
        self.capacity_dpp_beta = 0.5
        self._obj_tokens: dict[int, float] = {}
        self._obj_time_ms: dict[int, float] = {}
        # fixed_slo_mode: "round_time" (original: largest gamma whose round-time
        # estimate <= fixed_slo_ms) or "rate_floor" (largest gamma whose
        # predicted rate E[tokens](gamma)/round_time(gamma) >= min_tps = x,
        # else the max-predicted-rate gamma). Uses TurboSpec's estimator
        # (point alpha_hat, no verifier queueing in the round time).
        self.fixed_slo_mode = "round_time"
        self.use_virtual_queues = bool(use_virtual_queues)
        self.proposal_distribution_payload = str(proposal_distribution_payload)
        self.proposal_vocab_size = (
            None if proposal_vocab_size is None else max(1, int(proposal_vocab_size))
        )
        if self.slot_ms <= 0.0:
            raise ValueError("control.slot_ms must be greater than zero")
        self.server_queue = 0.0
        self.server_price = 0.0
        self.current_verifier_budget_tokens = max(1, max(self.gamma_choices) + 1)
        self.current_verifier_regime = "memory_bound"
        self.current_verifier_theta_f_ms_per_token = 1.0
        self.current_active_clients = 1
        self._slot_completions: dict[int, dict[int, int]] = {}
        self._slot_state: dict[int, tuple[int, float, int]] = {}
        self._server_slot_state: tuple[int, float, float] | None = None
        self._device_slot_state: dict[int, tuple[int, float, float]] = {}
        self.last_decision_terms: dict[str, float] = {}
        # controller.lag_rule_shared_acceptance: (client, depth limit) -> the bounds and counts of all clients together
        self.shared_acceptance_bounds: (
            Callable[[ClientProfile, int], tuple[list[float], list[float], list[float]]] | None
        ) = None
        # goodspeed_orig state and parameters (set by the simulator)
        self.goodspeed_budget_tokens = 24
        self.goodspeed_beta = 0.5
        self.goodspeed_eta = 0.1
        self.goodspeed_alpha0 = 0.5
        # "per_second": x_i(t) = useful tokens / round wall time (GoodSpeed's
        # goodput is tokens per unit time; its rounds are synchronous, ours
        # are not). "per_round": useful tokens per round.
        self.goodspeed_goodput_unit = "per_second"
        self.goodspeed_population: list[int] = []
        self._gs_alpha: dict[int, float] = {}
        self._gs_goodput: dict[int, float] = {}
        # "lumped" | "spread", see observe_device_service
        self.device_service_accounting = "lumped"
        # capacity_dpp pricing variants (defaults = original behaviour).
        # acceptance_estimate: "ucb" (original) | "point" (alpha_hat).
        # With the UCB near 1, phi(gamma) is ~linear in gamma, so the
        # linear verifier price makes the argmax bang-bang (0 or gamma_max).
        self.capacity_dpp_acceptance_estimate = "ucb"
        # quadratic_drift_weight w: keep the drift bound's second-order
        # term, S_i -= 0.5 * w * N * (theta_f (gamma+1))^2. With w=1 this is
        # the Cauchy-Schwarz split (sum_i A_i)^2 <= N sum_i A_i^2 of the
        # Q_s arrival term; it makes S_i strictly concave in gamma and
        # shrinks gamma as N grows. 0 = original (term dropped).
        self.capacity_dpp_quadratic_drift_weight = 0.0
        # z_weight w_z: weight of the interactivity queue Z_i in the
        # Lyapunov function L = 1/2 (sum_i w_z Z_i^2 + Q_s^2 + sum_i Q_i^2).
        # Z_i is in tokens (deficit min_tps*slot - useful) and grows by
        # ~0.03 tokens per 100 ms slot for a client 0.3 tok/s short of x,
        # so against V=3000 it never moves gamma. 1.0 = original.
        self.capacity_dpp_z_weight = 1.0
        # z_relative: in the gamma score only, use w_z*(Z_i - mean_j Z_j)
        # instead of w_z*Z_i, so Z redistributes gamma between clients
        # without raising the total verifier load when every client lags.
        # The batch weight keeps the absolute Z. False = original.
        self.capacity_dpp_z_relative = False
        self.capacity_dpp_clients = None  # set by the simulator
        self.capacity_dpp_active_client_ids: set[int] | None = None  # optional active mask for dynamic schedules
        # benefit_floor kappa: gamma benefit weight max(kappa*V, V + z_i)
        # instead of max(0, V + z_i). With z_relative and x above capacity,
        # V + z_i < 0 for every fast client, which then gets gamma=0 and
        # wastes goodput; kappa>0 keeps some speculation for them.
        # 0.0 = original hard clip.
        self.capacity_dpp_benefit_floor = 0.0
        # load_price: scale the quadratic drift term's N by a measured load
        # factor s = clip(fill_ema / load_price_ref, load_price_min,
        # load_price_max), fill = verifier tokens of a batch / budget. An
        # unsaturated verifier then prices gamma lower. False = original.
        self.capacity_dpp_load_price = False
        self.capacity_dpp_load_price_ref = 1.0
        self.capacity_dpp_load_price_min = 0.25
        self.capacity_dpp_load_price_max = 1.0
        self.capacity_dpp_load_ema = 0.05
        # z_load_damping lambda: scale the relative z term in the gamma
        # price by max(0, 1 - lambda*fill_ema). When the budget binds,
        # verifier tokens are zero-sum and the aged batch order already
        # protects laggards, so redistributing depth costs efficiency.
        # 0.0 = original.
        self.capacity_dpp_z_load_damping = 0.0
        self.capacity_dpp_fill_ema = None
        self.lag_rule = None
        self._seen_fill_batches: set[int] = set()
        self._seen_server_batches: set[int] = set()
        self.fixed_slo_ms = float(fixed_slo_ms)
        self.gelato_v = float(V) if gelato_v is None else float(gelato_v)
        self.gelato_draft_power_mw = float(gelato_draft_power_mw)
        self.gelato_uplink_power_mw = float(gelato_uplink_power_mw)
        self.gelato_energy_budget_mj = float(gelato_energy_budget_mj)
        self._gelato_energy_queue: dict[int, float] = {}
        self._gelato_last_energy_mj: dict[int, float] = {}
        self._goodspeed_epsilon_x = 1e-6  # tokens/s floor so 1/x_hat never blows up before any tokens land
        # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 4.2:
        # causal uplink-rate signal r_tilde_i for capacity_dpp's gamma
        # score. Units: Mbps. _tick is a monotonically increasing
        # decision-call counter (one per choose_gamma call), used only to
        # report how many controller decisions old the last observed
        # allocation is (gamma_rate_signal_age_rounds); never used to
        # predict a future allocation.
        self._tick = 0
        self._last_uplink_rate_mbps: dict[int, float] = {}
        self._last_uplink_observed_tick: dict[int, int] = {}
        self.known_alpha_profile = self._normalize_known_alpha_profile(known_alpha_profile)
        valid_policies = {
            "target_only",
            "fixed_gamma",
            "load_only",
            "random_gamma",
            "oracle_gamma",
            "adaptive_queue",
            "adaptive_ucb",
            "adaptive_index",
            "goodspeed",
            # GoodSpeed as published (arXiv 2512.09963, Alg. 1): per round,
            # max sum_i S_i-weighted log-utility gradient
            #   sum_i x_hat_i(S_i) / X_i^beta  s.t. sum_i S_i <= C,
            # x_hat_i(S) = (1 - a_i^(S+1)) / (1 - a_i), EMA a_i (eta) and EMA
            # per-round goodput X_i (beta). No virtual queues.
            "goodspeed_orig",
            "turbospec",
            "fixed_slo",
            "gelato",
            # CAPACITY_AUC_NSTAR_IMPLEMENTATION.md Section 7: the N*-capacity
            # controller. Same three-subproblem structure as adaptive_index
            # but the device-side gamma choice is an EXACT enumeration of
            # S_i(gamma) = (V+Z_i) phi_i(gamma) - Q_s theta_f (gamma+1)
            #              - Q_i gamma (tau_d + kappa/r_i)
            # over gamma_choices, rather than the paper_index_gamma closed
            # form. adaptive_index is left untouched for reproducibility.
            "capacity_dpp",
            # AUC_SPEC Section 4.1.2: KnownAlpha learning ablation of
            # capacity_dpp (fixed empirical acceptance profile, no UCB).
            "capacity_dpp_known_alpha",
            # WISP-S: early stop at the first position with alpha_hat < wisp_stop_threshold.
            "wisp",
        }
        if self.policy not in valid_policies:
            raise ValueError(
                "controller.policy must be one of: "
                "target_only, fixed_gamma, load_only, random_gamma, oracle_gamma, "
                "adaptive_queue, adaptive_ucb, adaptive_index, "
                "goodspeed, goodspeed_orig, turbospec, fixed_slo, gelato, capacity_dpp, "
                "capacity_dpp_known_alpha"
            )
        if self.policy == "capacity_dpp_known_alpha" and self.known_alpha_profile is None:
            raise ValueError(
                "controller.policy=capacity_dpp_known_alpha requires "
                "controller.known_alpha_profile (or known_alpha_profile_path)"
            )
        if self.fixed_gamma not in self.gamma_choices:
            raise ValueError("controller.fixed_gamma must be included in controller.gamma_choices")
        self._positive_gamma_choices = [choice for choice in self.gamma_choices if choice > 0]
        if self._positive_gamma_choices:
            self.exploration_gamma = self._nearest_positive_gamma(exploration_gamma)
        else:
            self.exploration_gamma = 0

    def _nearest_positive_gamma(self, gamma: int) -> int:
        if not self._positive_gamma_choices:
            return 0
        requested_gamma = max(1, int(gamma))
        for candidate in self._positive_gamma_choices:
            if candidate >= requested_gamma:
                return candidate
        return self._positive_gamma_choices[-1]

    @staticmethod
    def _draft_time_ms(client: ClientProfile, gamma: int) -> float:
        if gamma <= 0:
            return 0.0
        per_token_ms = 1000.0 / max(1e-6, client.draft_tokens_per_second)
        return client.draft_fixed_latency_ms + gamma * per_token_ms

    @staticmethod
    def _draft_time_ms_per_token(client: ClientProfile) -> float:
        return 1000.0 / max(1e-6, client.draft_tokens_per_second)

    @staticmethod
    def _uplink_time_ms_for_payload(
        client: ClientProfile,
        gamma: int,
        distribution_payload: str,
        proposal_vocab_size: int | None,
    ) -> float:
        if gamma <= 0:
            return 0.0
        payload_bytes = estimate_uplink_bytes_from_gamma(
            gamma,
            distribution_payload=distribution_payload,
            vocab_size=proposal_vocab_size,
        )
        effective_uplink_mbps = max(1e-6, client.uplink_mbps) * max(1e-6, 1.0 - client.packet_loss)
        return payload_bytes * 8.0 / (effective_uplink_mbps * 1_000_000.0) * 1000.0

    def _uplink_time_ms(self, client: ClientProfile, gamma: int) -> float:
        return self._uplink_time_ms_for_payload(
            client,
            gamma,
            self.proposal_distribution_payload,
            self.proposal_vocab_size,
        )

    def _uplink_time_ms_per_token(
        self,
        client: ClientProfile,
        rate_mbps: float | None = None,
    ) -> float:
        kappa_bits_per_token = self._uplink_kappa_bits_per_token()
        return self._network_time_ms_for_kappa_bits(
            client=client,
            kappa_bits_per_token=kappa_bits_per_token,
            rate_mbps=rate_mbps,
        )

    def _uplink_kappa_bits_per_token(self) -> float:
        return estimate_uplink_bits_per_token(
            distribution_payload=self.proposal_distribution_payload,
            vocab_size=self.proposal_vocab_size,
        )

    @staticmethod
    def _network_time_ms_for_kappa_bits(
        client: ClientProfile,
        kappa_bits_per_token: float,
        rate_mbps: float | None = None,
    ) -> float:
        effective_uplink_mbps = max(
            1e-6,
            float(client.uplink_mbps if rate_mbps is None else rate_mbps),
        ) * max(1e-6, 1.0 - client.packet_loss)
        return float(kappa_bits_per_token) / (effective_uplink_mbps * 1_000_000.0) * 1000.0

    def set_verifier_budget_signal(self, budget_tokens: int | float | None) -> None:
        if budget_tokens is None:
            return
        self.current_verifier_budget_tokens = max(1, int(float(budget_tokens)))
        self._refresh_server_price()

    def set_verifier_regime_signal(self, regime: str | None) -> None:
        if regime is None:
            return
        normalized = str(regime).strip().lower()
        if normalized not in {"memory_bound", "roofline_knee", "compute_bound"}:
            return
        self.current_verifier_regime = normalized

    def set_verifier_theta_f_signal(self, theta_f_ms_per_token: float | None) -> None:
        if theta_f_ms_per_token is None:
            return
        self.current_verifier_theta_f_ms_per_token = max(
            0.0,
            float(theta_f_ms_per_token),
        )

    def set_active_client_signal(self, active_clients: int | None) -> None:
        if active_clients is None:
            return
        self.current_active_clients = max(1, int(active_clients))

    def _refresh_server_price(self) -> float:
        if not self.use_virtual_queues:
            self.server_price = 0.0
            return self.server_price
        self.server_price = float(self.server_queue)
        return self.server_price

    def refresh_server_price(self) -> float:
        return self._refresh_server_price()

    def _verifier_regime_multiplier(self) -> float:
        if self.current_verifier_regime == "memory_bound":
            return 0.5
        if self.current_verifier_regime == "compute_bound":
            return 2.0
        return 1.0

    def score_gamma(
        self,
        client: ClientProfile,
        gamma: int,
        acceptance_profile: list[float],
    ) -> float:
        queue_weight = client.z_queue if self.use_virtual_queues else 0.0
        benefit = (self.V + queue_weight) * expected_useful_tokens_from_profile(
            acceptance_profile
        )
        lambda_price = self.server_price
        verifier_price = (
            self.verifier_price_lambda
            * lambda_price
            * (gamma + 1)
        )
        draft_cost = self.draft_latency_weight * self._draft_time_ms(client, gamma)
        uplink_cost = self.uplink_latency_weight * self._uplink_time_ms(client, gamma)
        return benefit - verifier_price - draft_cost - uplink_cost

    def _argmax_gamma(self, client: ClientProfile, use_ucb: bool) -> int:
        gamma = 0
        best_score = self.score_gamma(client, 0, [])
        for candidate in self.gamma_choices[1:]:
            acceptance_profile = client.positional_acceptance_profile(candidate, use_ucb)
            score = self.score_gamma(client, candidate, acceptance_profile)
            if score >= best_score:
                gamma = candidate
                best_score = score
        return gamma

    def _queue_policy_gamma(self, client: ClientProfile, use_ucb: bool) -> int:
        gamma = 0
        current_profile: list[float] = []
        current_expected = expected_useful_tokens_from_profile(current_profile)
        for candidate in self.gamma_choices[1:]:
            acceptance_profile = client.positional_acceptance_profile(candidate, use_ucb)
            candidate_expected = expected_useful_tokens_from_profile(acceptance_profile)
            queue_weight = client.z_queue if self.use_virtual_queues else 0.0
            marginal_benefit = (self.V + queue_weight) * (
                candidate_expected - current_expected
            )
            verifier_cost = self.verifier_price_lambda * self.server_price
            draft_cost = self.draft_latency_weight * (
                self._draft_time_ms(client, candidate) - self._draft_time_ms(client, gamma)
            )
            uplink_cost = self.uplink_latency_weight * (
                self._uplink_time_ms(client, candidate) - self._uplink_time_ms(client, gamma)
            )
            queue_cost = 0.01 * client.device_queue if self.use_virtual_queues else 0.0
            if marginal_benefit > verifier_cost + draft_cost + uplink_cost + queue_cost:
                gamma = candidate
                current_profile = acceptance_profile
                current_expected = candidate_expected
        return gamma

    def _scalar_acceptance(self, client: ClientProfile, use_ucb: bool) -> float:
        alpha = client.alpha_ucb if use_ucb else client.alpha_hat
        return min(1.0 - 1e-9, max(1e-9, float(alpha)))

    def _paper_index_cost_ratio(self, client: ClientProfile, use_ucb: bool) -> float:
        alpha = self._scalar_acceptance(client, use_ucb)
        del alpha  # acceptance is consumed separately by the closed-form gamma map
        lambda_price = self.server_queue if self.use_virtual_queues else 0.0
        mu_price = client.device_queue if self.use_virtual_queues else 0.0
        queue_weight = client.z_queue if self.use_virtual_queues else 0.0
        benefit_scale = max(1e-9, self.V + queue_weight)
        tau_d_ms = self._draft_time_ms_per_token(client)
        kappa_bits_per_token = self._uplink_kappa_bits_per_token()
        r_i_mbps = max(1e-6, client.uplink_mbps)
        kappa_over_r_ms = self._network_time_ms_for_kappa_bits(
            client=client,
            kappa_bits_per_token=kappa_bits_per_token,
            rate_mbps=r_i_mbps,
        )
        marginal_cost = (
            lambda_price * self.current_verifier_theta_f_ms_per_token
            + mu_price * (tau_d_ms + kappa_over_r_ms)
        )
        return float(marginal_cost) / benefit_scale

    def _index_policy_gamma(self, client: ClientProfile, use_ucb: bool) -> int:
        if not self.gamma_choices:
            return 0
        alpha = self._scalar_acceptance(client, use_ucb)
        c_value = self._paper_index_cost_ratio(client, use_ucb)
        gamma = paper_index_gamma(
            alpha_hat=alpha,
            c_value=c_value,
            gamma_max=max(self.gamma_choices),
        )
        feasible = [choice for choice in self.gamma_choices if choice <= gamma]
        if feasible:
            return feasible[-1]
        return 0

    # ------------------------------------------------------------- capacity_dpp
    def observe_uplink_allocation(self, client_id: int, rate_mbps: float) -> None:
        """Section 4.2: record the REALIZED uplink allocation (Mbps) for
        `client_id`, to be used as r_tilde_i by the NEXT depth decision.
        Call this after `_allocate_shared_bandwidth()` returns for a
        speculative payload. Never call with a future/not-yet-realized
        rate."""
        self._last_uplink_rate_mbps[int(client_id)] = max(1e-6, float(rate_mbps))
        self._last_uplink_observed_tick[int(client_id)] = self._tick

    def estimated_uplink_rate_mbps(self, client: ClientProfile) -> float:
        """r_tilde_i (Mbps): the last REALIZED uplink allocation observed
        for this client via `observe_uplink_allocation`. Before any
        allocation has been observed, falls back to the client's nominal
        link estimate `client.uplink_mbps` (documented fallback, Section
        4.2)."""
        return self._last_uplink_rate_mbps.get(client.client_id, max(1e-6, float(client.uplink_mbps)))

    def uplink_rate_signal_age_rounds(self, client: ClientProfile) -> int:
        """Decision-calls since the r_tilde_i signal for this client was
        last refreshed via `observe_uplink_allocation`; -1 if never
        observed (still on the nominal fallback)."""
        last = self._last_uplink_observed_tick.get(client.client_id)
        return -1 if last is None else max(0, self._tick - last)

    def _capacity_dpp_device_cost_per_token_ms(self, client: ClientProfile) -> float:
        """tau_d + kappa/r_tilde_i in ms (per speculative token). Uses the
        CAUSAL realized-allocation signal (Section 4.2), not the client's
        nominal `uplink_mbps`, once at least one allocation has been
        observed."""
        tau_d_ms = self._draft_time_ms_per_token(client)
        kappa_bits_per_token = self._uplink_kappa_bits_per_token()
        kappa_over_r_ms = self._network_time_ms_for_kappa_bits(
            client=client,
            kappa_bits_per_token=kappa_bits_per_token,
            rate_mbps=self.estimated_uplink_rate_mbps(client),
        )
        return float(tau_d_ms + kappa_over_r_ms)

    def capacity_dpp_weighted_z(self, client: ClientProfile) -> float:
        if not self.use_virtual_queues:
            return 0.0
        return self.capacity_dpp_z_weight * client.z_queue

    def observe_batch_fill(self, batch_id: int, token_cost: float, budget: float) -> None:
        """EMA of the verifier-budget fill fraction, the load signal used
        by load_price and z_load_damping. One update per batch."""
        if batch_id in self._seen_fill_batches:
            return
        self._seen_fill_batches.add(batch_id)
        fill = min(1.0, max(0.0, float(token_cost) / max(1.0, float(budget))))
        if self.capacity_dpp_fill_ema is None:
            self.capacity_dpp_fill_ema = fill
        else:
            b = min(1.0, max(0.0, self.capacity_dpp_load_ema))
            self.capacity_dpp_fill_ema = (1.0 - b) * self.capacity_dpp_fill_ema + b * fill

    def _capacity_dpp_fill(self) -> float:
        return 1.0 if self.capacity_dpp_fill_ema is None else float(self.capacity_dpp_fill_ema)

    def capacity_dpp_load_scale(self) -> float:
        """Multiplier on N in the quadratic drift term (1.0 when off)."""
        if not self.capacity_dpp_load_price:
            return 1.0
        ref = max(1e-6, float(self.capacity_dpp_load_price_ref))
        s = self._capacity_dpp_fill() / ref
        return min(self.capacity_dpp_load_price_max, max(self.capacity_dpp_load_price_min, s))

    def capacity_dpp_gamma_z(self, client: ClientProfile) -> float:
        """Z term used to price gamma (absolute, or relative to the mean)."""
        z_i = self.capacity_dpp_weighted_z(client)
        if not self.capacity_dpp_z_relative or not self.capacity_dpp_clients:
            return z_i
        active_ids = self.capacity_dpp_active_client_ids
        if active_ids is not None:
            clients = [c for c in self.capacity_dpp_clients if c.client_id in active_ids]
            if not clients:
                clients = self.capacity_dpp_clients
        else:
            clients = self.capacity_dpp_clients
        mean_z = sum(self.capacity_dpp_weighted_z(c) for c in clients) / len(clients)
        rel = z_i - mean_z
        if self.capacity_dpp_z_load_damping > 0.0:
            rel *= max(0.0, 1.0 - self.capacity_dpp_z_load_damping * self._capacity_dpp_fill())
        return rel

    def capacity_dpp_rate(self, client: ClientProfile) -> float:
        """Running rate estimate for beta_fair: cumulative useful tokens over
        elapsed virtual time (s, at least 1), floored at 0.1 tok/s."""
        tok = self._obj_tokens.get(client.client_id, 0.0)
        t_s = max(1.0, self._obj_time_ms.get(client.client_id, 0.0) / 1000.0)
        return max(0.1, tok / t_s)

    def capacity_dpp_objective_multiplier(self, client: ClientProfile) -> float:
        """w_i for objective_weight in {uniform, beta_fair}; 1.0 for uniform."""
        if self.capacity_dpp_objective_weight != "beta_fair":
            return 1.0
        clients = self.capacity_dpp_clients or [client]
        b = float(self.capacity_dpp_beta)
        mean_w = sum(self.capacity_dpp_rate(c) ** (-b) for c in clients) / len(clients)
        return self.capacity_dpp_rate(client) ** (-b) / max(1e-12, mean_w)

    def capacity_dpp_benefit_weight(self, z_i: float) -> float:
        floor = max(0.0, float(self.capacity_dpp_benefit_floor)) * self.V
        return max(floor, self.V + z_i)

    def capacity_dpp_score(
        self,
        client: ClientProfile,
        gamma: int,
        acceptance_profile: list[float],
    ) -> float:
        """S_i(gamma) exactly as CAPACITY_AUC_NSTAR_IMPLEMENTATION.md 7.1:

            S_i(gamma) = (V + Z_i) * phi_hat_i(gamma)
                         - Q_s * theta_f * (gamma + 1)
                         - Q_i * gamma * (tau_d + kappa/r_i)

        Q_s = server_queue, Q_i = device_queue, theta_f =
        current_verifier_theta_f_ms_per_token. Queue prices are zero when
        use_virtual_queues is False, degenerating to argmax phi (i.e.
        largest gamma), which the tests check.
        """
        z_i = self.capacity_dpp_gamma_z(client)
        q_s = self.server_queue if self.use_virtual_queues else 0.0
        q_i = client.device_queue if self.use_virtual_queues else 0.0
        phi_hat = expected_useful_tokens_from_profile(acceptance_profile) if gamma > 0 else 1.0
        if self.capacity_dpp_objective_weight == "deficit":
            benefit = self.capacity_dpp_benefit_weight(z_i) * phi_hat
        else:
            benefit = self.V * self.capacity_dpp_objective_multiplier(client) * phi_hat
        verifier_cost = q_s * self.current_verifier_theta_f_ms_per_token * (gamma + 1)
        device_cost = q_i * gamma * self._capacity_dpp_device_cost_per_token_ms(client)
        drift_cost = 0.0
        if self.use_virtual_queues and self.capacity_dpp_quadratic_drift_weight > 0.0:
            arrival_ms = self.current_verifier_theta_f_ms_per_token * (gamma + 1)
            drift_cost = (
                0.5
                * self.capacity_dpp_quadratic_drift_weight
                * max(1, self.current_active_clients)
                * self.capacity_dpp_load_scale()
                * arrival_ms
                * arrival_ms
            )
        if gamma == max(self.gamma_choices):
            # diagnostic only: the three terms of S_i(gamma_max) at decision time
            self.last_decision_terms = {
                "dec_benefit_gmax": float(benefit),
                "dec_verifier_cost_gmax": float(verifier_cost),
                "dec_device_cost_gmax": float(device_cost),
                "dec_q_s": float(q_s), "dec_q_i": float(q_i), "dec_z_i": float(z_i),
                "dec_theta_f": float(self.current_verifier_theta_f_ms_per_token),
                "dec_device_cost_per_token_ms": float(self._capacity_dpp_device_cost_per_token_ms(client)),
                "dec_drift_cost_gmax": float(drift_cost),
                "dec_phi_gmax": float(phi_hat),
                "dec_fill_ema": float(self._capacity_dpp_fill()),
                "dec_load_scale": float(self.capacity_dpp_load_scale()),
            }
        return float(benefit - verifier_cost - device_cost - drift_cost)

    @staticmethod
    def _normalize_known_alpha_profile(
        profile: list[float] | dict | None,
    ) -> list[float] | dict[int, list[float]] | None:
        def _clean(values) -> list[float]:
            cleaned = [min(1.0, max(0.0, float(v))) for v in values]
            if not cleaned:
                raise ValueError("known_alpha_profile entries must be non-empty")
            return cleaned

        if profile is None:
            return None
        if isinstance(profile, dict):
            return {int(cid): _clean(values) for cid, values in profile.items()}
        return _clean(profile)

    def _known_alpha_profile_for(self, client: ClientProfile, gamma: int) -> list[float]:
        """Fixed positional profile truncated/extended to `gamma` positions.
        Positions past the profiled depth reuse the last profiled value."""
        if gamma <= 0:
            return []
        table = self.known_alpha_profile
        if isinstance(table, dict):
            if client.client_id not in table:
                raise KeyError(
                    f"known_alpha_profile has no entry for client {client.client_id}"
                )
            values = table[client.client_id]
        else:
            values = table
        return [values[min(k, len(values) - 1)] for k in range(gamma)]

    def decision_acceptance_profile(
        self,
        client: ClientProfile,
        gamma: int,
        use_ucb: bool,
    ) -> list[float]:
        """Acceptance profile the controller plugs into phi_hat_i(gamma):
        the fixed empirical profile under KnownAlpha, otherwise the client's
        online censored estimate (UCB or point estimate)."""
        if self.policy == "capacity_dpp_known_alpha":
            return self._known_alpha_profile_for(client, gamma)
        return client.positional_acceptance_profile(gamma, use_ucb)

    def _lag_rule_gamma(self, client: ClientProfile) -> int:
        """Verbatim R4 lag rule depth selection (Q_i = 0, pre-truncation)."""
        gmax = max(self.gamma_choices)
        profile = self.decision_acceptance_profile(client, gmax, use_ucb=True)
        shared = None
        if (
            self.shared_acceptance_bounds is not None
            and client.client_id in self.lag_rule.join_at
            and client.alpha_observed_tokens == 0
        ):
            # For this choice only. The value of the request in a batch still reads the client's own estimate.
            shared = self.shared_acceptance_bounds(client, gmax)
            profile = shared[0]
            self.lag_rule.shared_acceptance_decisions += 1
        q_s = self.server_queue if self.use_virtual_queues else 0.0
        gamma, terms = self.lag_rule.choose_depth(
            client_id=client.client_id,
            now=client.virtual_time_ms,
            profile_up=profile,
            fill=self.capacity_dpp_fill_ema,
            q_s=q_s,
            gamma_choices=self.gamma_choices,
        )
        if self.shared_acceptance_bounds is not None:
            # By position, joined by commas; empty where the client's own estimate was used.
            for name, values in zip(("lag_shared_up", "lag_shared_accepted", "lag_shared_rejected"), shared or ((),) * 3):
                terms[name] = ",".join(repr(value) for value in values)
        self.last_decision_terms = terms
        return gamma

    def _capacity_dpp_gamma(self, client: ClientProfile, use_ucb: bool) -> int:
        """Exact argmax of capacity_dpp_score over gamma_choices; ties go to
        the smaller gamma (avoids gratuitous verifier work at equal utility,
        7.1)."""
        best_gamma = 0
        best_score = self.capacity_dpp_score(client, 0, [])
        for candidate in self.gamma_choices:
            if candidate == 0:
                continue
            profile = self.decision_acceptance_profile(client, candidate, use_ucb)
            score = self.capacity_dpp_score(client, candidate, profile)
            if score > best_score + 1e-12:
                best_score = score
                best_gamma = candidate
        return best_gamma

    def capacity_dpp_scalar_should_grow(
        self,
        client: ClientProfile,
        gamma: int,
        alpha: float,
    ) -> bool:
        """7.2 closed-form special case: under i.i.d. scalar acceptance, add
        one more speculative token while
            (V + Z_i) * alpha^(gamma+1)  >=  Q_s*theta_f + Q_i*(tau_d + kappa/r).
        Tested to agree with the discrete argmax under the scalar model.
        """
        z_i = self.capacity_dpp_gamma_z(client)
        q_s = self.server_queue if self.use_virtual_queues else 0.0
        q_i = client.device_queue if self.use_virtual_queues else 0.0
        a = min(1.0 - 1e-12, max(1e-12, float(alpha)))
        marginal_benefit = self.capacity_dpp_benefit_weight(z_i) * (a ** (gamma + 1))
        marginal_cost = (
            q_s * self.current_verifier_theta_f_ms_per_token
            + q_i * self._capacity_dpp_device_cost_per_token_ms(client)
        )
        return marginal_benefit >= marginal_cost

    def _goodspeed_cost_ratio(self, client: ClientProfile) -> float:
        """Same eq.(13) stopping-rule shape as _paper_index_cost_ratio, but
        the benefit weight is 1/x_hat_i(t) (proportional-fair marginal
        utility d(log x_i)/dx_i) instead of (V + Z_i(t)) -- see
        sim/controllers/goodspeed.py's docstring for the derivation. Server/
        device queue prices (lambda, mu) are unchanged: GoodSpeed still
        reacts to real scarcity, it just weighs the benefit side by
        fairness instead of a Lyapunov backlog target.
        """
        x_hat = client.useful_tokens / max(self._goodspeed_epsilon_x, client.virtual_time_ms / 1000.0)
        benefit_scale = 1.0 / max(self._goodspeed_epsilon_x, x_hat)
        lambda_price = self.server_queue if self.use_virtual_queues else 0.0
        mu_price = client.device_queue if self.use_virtual_queues else 0.0
        tau_d_ms = self._draft_time_ms_per_token(client)
        kappa_bits_per_token = self._uplink_kappa_bits_per_token()
        kappa_over_r_ms = self._network_time_ms_for_kappa_bits(
            client=client,
            kappa_bits_per_token=kappa_bits_per_token,
            rate_mbps=max(1e-6, client.uplink_mbps),
        )
        marginal_cost = (
            lambda_price * self.current_verifier_theta_f_ms_per_token
            + mu_price * (tau_d_ms + kappa_over_r_ms)
        )
        return float(marginal_cost) / benefit_scale

    def _goodspeed_gamma(self, client: ClientProfile) -> int:
        if not self.gamma_choices:
            return 0
        alpha = self._scalar_acceptance(client, use_ucb=False)
        c_value = self._goodspeed_cost_ratio(client)
        self.last_decision_terms = {
            "dec_c_value": float(c_value), "dec_alpha": float(alpha),
            "dec_q_s": float(self.server_queue), "dec_q_i": float(client.device_queue),
            "dec_theta_f": float(self.current_verifier_theta_f_ms_per_token),
        }
        gamma = paper_index_gamma(alpha_hat=alpha, c_value=c_value, gamma_max=max(self.gamma_choices))
        feasible = [choice for choice in self.gamma_choices if choice <= gamma]
        return feasible[-1] if feasible else 0

    def _goodspeed_orig_allocation(self, client_ids: list[int]) -> dict[int, int]:
        """GOODSPEED-SCHED: integer S maximizing sum_i x_hat_i(S_i)/X_i under
        sum_i S_i <= C, S_i <= gamma_max. x_hat_i is concave in S_i with
        increments a_i^(S+1), so greedy marginal allocation is optimal."""
        import heapq

        gamma_max = max(self.gamma_choices)
        alloc = {cid: 0 for cid in client_ids}
        heap = []
        for cid in client_ids:
            a = min(1.0 - 1e-9, max(1e-9, self._gs_alpha.get(cid, self.goodspeed_alpha0)))
            w = 1.0 / max(1e-9, self._gs_goodput.get(cid, 1.0))
            if gamma_max > 0:
                heap.append((-w * a, cid, a, w))
        heapq.heapify(heap)
        budget = int(self.goodspeed_budget_tokens)
        while budget > 0 and heap:
            _, cid, a, w = heapq.heappop(heap)
            alloc[cid] += 1
            budget -= 1
            if alloc[cid] < gamma_max:
                heapq.heappush(heap, (-w * a ** (alloc[cid] + 1), cid, a, w))
        return alloc

    def _goodspeed_orig_gamma(self, client: ClientProfile) -> int:
        population = list(dict.fromkeys(self.goodspeed_population or [client.client_id]))
        if client.client_id not in population:
            population.append(client.client_id)
        s_i = self._goodspeed_orig_allocation(population)[client.client_id]
        feasible = [g for g in self.gamma_choices if g <= s_i]
        self.last_decision_terms = {
            "dec_gs_alpha": float(self._gs_alpha.get(client.client_id, self.goodspeed_alpha0)),
            "dec_gs_goodput": float(self._gs_goodput.get(client.client_id, 1.0)),
            "dec_gs_population": float(len(population)),
        }
        return feasible[-1] if feasible else 0

    def observe_goodspeed_orig(
        self, client: ClientProfile, gamma: int, useful_tokens: int, round_seconds: float | None = None
    ) -> None:
        cid = client.client_id
        beta, eta = self.goodspeed_beta, self.goodspeed_eta
        x = float(useful_tokens)  # accepted + correction/bonus token
        if self.goodspeed_goodput_unit == "per_second" and round_seconds:
            x /= max(1e-6, float(round_seconds))
        self._gs_goodput[cid] = (1.0 - beta) * self._gs_goodput.get(cid, x) + beta * x
        if gamma > 0:
            accepted = min(int(gamma), max(0, int(useful_tokens) - 1))
            a_prev = self._gs_alpha.get(cid, self.goodspeed_alpha0)
            self._gs_alpha[cid] = (1.0 - eta) * a_prev + eta * accepted / float(gamma)

    def _round_time_estimate_ms(self, client: ClientProfile, gamma: int) -> float:
        """Round-trip estimate used by turbospec/fixed_slo/gelato: draft +
        uplink + RTT + a compute-bound verify-latency proxy from the
        current_verifier_theta_f_ms_per_token signal (eq. 3's theta_f term;
        this proxy ignores the memory-bound term since it does not depend
        on this client's own gamma)."""
        verify_estimate_ms = self.current_verifier_theta_f_ms_per_token * (gamma + 1)
        return (
            self._draft_time_ms(client, gamma)
            + self._uplink_time_ms(client, gamma)
            + client.rtt_ms
            + verify_estimate_ms
        )

    def _turbospec_goodput(self, client: ClientProfile, gamma: int) -> float:
        profile = client.positional_acceptance_profile(gamma, use_ucb=False)
        expected_tokens = expected_useful_tokens_from_profile(profile) if gamma > 0 else 1.0
        round_time_ms = max(1e-6, self._round_time_estimate_ms(client, gamma))
        return expected_tokens / round_time_ms

    def _turbospec_gamma(self, client: ClientProfile) -> int:
        """ArgMaxGoodput (arXiv:2406.14066): search gamma maximizing
        expected_tokens(gamma)/round_time(gamma), using client.alpha_hat (a
        plain moving-average-like estimate, not the UCB-optimistic
        alpha_ucb) -- TurboSpec makes no optimism/regret guarantee."""
        best_gamma = 0
        best_goodput = self._turbospec_goodput(client, 0)
        for candidate in self.gamma_choices[1:]:
            goodput = self._turbospec_goodput(client, candidate)
            if goodput > best_goodput:
                best_goodput = goodput
                best_gamma = candidate
        return best_gamma

    def _fixed_slo_gamma(self, client: ClientProfile) -> int:
        """Largest gamma whose round-time estimate still meets
        self.fixed_slo_ms (uniform across clients here -- a simplification
        TASKS.md T3.4 explicitly allows; per-client SLOs would just need a
        dict keyed by client_id instead of one scalar)."""
        if self.fixed_slo_mode == "rate_floor":
            rates = {g: 1000.0 * self._turbospec_goodput(client, g) for g in self.gamma_choices}
            meeting = [g for g, r in rates.items() if r >= self.min_tps]
            if meeting:
                return max(meeting)
            best = max(rates.values())
            return min(g for g, r in rates.items() if r == best)
        best_gamma = 0
        for candidate in self.gamma_choices:
            if self._round_time_estimate_ms(client, candidate) <= self.fixed_slo_ms:
                best_gamma = candidate
        return best_gamma

    def _gelato_energy_mj(self, client: ClientProfile, gamma: int) -> float:
        draft_ms = self._draft_time_ms(client, gamma)
        uplink_ms = self._uplink_time_ms(client, gamma)
        return self.gelato_draft_power_mw * draft_ms + self.gelato_uplink_power_mw * uplink_ms

    def _gelato_gamma(self, client: ClientProfile) -> int:
        """Per-device independent drift-plus-penalty (GELATO, arXiv:2605.10124):
        exhaustive search over gamma maximizing
        V*throughput(gamma) - Q_energy*energy(gamma). Energy is tracked in
        relative units (power_mw * time_ms); update the energy virtual
        queue (eq. 7) using the PREVIOUS round's decision before deciding
        this round's gamma, since this controller has no separate call site
        for it (see sim/controllers/gelato.py for the from-scratch version
        with its own explicit update_queue() call)."""
        cid = client.client_id
        last_energy = self._gelato_last_energy_mj.get(cid, 0.0)
        queue = max(0.0, self._gelato_energy_queue.get(cid, 0.0) + last_energy - self.gelato_energy_budget_mj)
        self._gelato_energy_queue[cid] = queue

        best_gamma = 0
        best_utility = self.gelato_v * self._turbospec_goodput(client, 0) - queue * self._gelato_energy_mj(client, 0)
        for candidate in self.gamma_choices[1:]:
            throughput = self._turbospec_goodput(client, candidate)
            energy = self._gelato_energy_mj(client, candidate)
            utility = self.gelato_v * throughput - queue * energy
            if utility > best_utility:
                best_utility = utility
                best_gamma = candidate
        self._gelato_last_energy_mj[cid] = self._gelato_energy_mj(client, best_gamma)
        return best_gamma

    def _load_only_gamma(self) -> int:
        if not self.gamma_choices:
            return 0
        per_client_budget = max(
            0,
            int(self.current_verifier_budget_tokens // max(1, self.current_active_clients)) - 1,
        )
        feasible = [choice for choice in self.gamma_choices if choice <= per_client_budget]
        if feasible:
            return feasible[-1]
        return 0

    def _apply_exploration(self, client: ClientProfile, gamma: int) -> int:
        client.last_forced_exploration = False
        client.last_exploration_reason = "policy"
        explored = {"adaptive_queue", "adaptive_ucb", "adaptive_index"}
        if self.turbospec_exploration:
            # also covers the SLO-aware baseline, which shares TurboSpec's
            # point estimator and can freeze at gamma=0 the same way
            explored = explored | {"turbospec", "fixed_slo"}
        if self.capacity_dpp_exploration:
            explored = explored | {"capacity_dpp"}
        if self.policy not in explored:
            return gamma
        if not self._positive_gamma_choices:
            return gamma
        if gamma > 0:
            return gamma
        if client.speculative_rounds < self.min_exploration_rounds:
            client.last_forced_exploration = True
            client.last_exploration_reason = "bootstrap"
            return self.exploration_gamma
        if self.exploration_epsilon > 0.0 and self.rng.random() < self.exploration_epsilon:
            client.last_forced_exploration = True
            client.last_exploration_reason = "epsilon"
            return self.exploration_gamma
        return gamma

    def choose_gamma(self, client: ClientProfile, total_rounds: int) -> int:
        self._tick += 1
        client.refresh_learning_stats(total_rounds)

        if self.policy == "target_only":
            gamma = 0
        elif self.policy == "fixed_gamma":
            gamma = self.fixed_gamma
        elif self.policy == "load_only":
            gamma = self._load_only_gamma()
        elif self.policy == "random_gamma":
            gamma = self.rng.choice(self.gamma_choices)
        elif self.policy == "oracle_gamma":
            gamma = self._argmax_gamma(client, use_ucb=False)
        elif self.policy == "adaptive_queue":
            gamma = self._queue_policy_gamma(client, use_ucb=False)
        elif self.policy == "adaptive_ucb":
            gamma = self._argmax_gamma(client, use_ucb=True)
        elif self.policy == "adaptive_index":
            gamma = self._index_policy_gamma(client, use_ucb=True)
        elif self.policy == "goodspeed":
            gamma = self._goodspeed_gamma(client)
        elif self.policy == "goodspeed_orig":
            gamma = self._goodspeed_orig_gamma(client)
            client.last_selected_gamma = gamma
            return gamma  # the published algorithm has no forced exploration
        elif self.policy == "turbospec":
            gamma = self._turbospec_gamma(client)
        elif self.policy == "fixed_slo":
            gamma = self._fixed_slo_gamma(client)
        elif self.policy == "gelato":
            gamma = self._gelato_gamma(client)
        elif self.policy == "capacity_dpp":
            if self.lag_rule is not None:
                gamma = self._lag_rule_gamma(client)
                client.last_selected_gamma = gamma
                return gamma  # R4 has no forced exploration
            gamma = self._capacity_dpp_gamma(
                client, use_ucb=self.capacity_dpp_acceptance_estimate == "ucb"
            )
        elif self.policy == "capacity_dpp_known_alpha":
            gamma = self._capacity_dpp_gamma(client, use_ucb=False)
        elif self.policy == "wisp":
            gamma = self._wisp_gamma(client)
        else:
            raise RuntimeError(f"Unsupported controller policy: {self.policy}")
        gamma = self._apply_exploration(client, gamma)
        client.last_selected_gamma = gamma
        return gamma

    def _wisp_gamma(self, client: ClientProfile) -> int:
        """WISP-S depth: draft until the first position predicted to be rejected
        (point estimate alpha_hat_{i,k} < wisp_stop_threshold), at least 1 token."""
        g_max = max(self.gamma_choices)
        thr = float(getattr(self, "wisp_stop_threshold", 0.5))
        gamma = 0
        for k in range(1, g_max + 1):
            # UCB (not the point estimate): a position that is never proposed is never observed, so a
            # point estimate below the threshold would lock the client at a shallow depth (Prop. 5.4).
            if client.positional_alpha(k, use_ucb=bool(getattr(self, "wisp_use_ucb", True))) < thr:
                break
            gamma = k
        gamma = max(1, gamma)
        return max(g for g in self.gamma_choices if g <= gamma) if any(g <= gamma for g in self.gamma_choices) else min(self.gamma_choices)

    def slot_index(self, time_ms: float) -> int:
        return max(0, int(time_ms // self.slot_ms))

    def observe_completion(
        self,
        client: ClientProfile,
        client_receive_ms: float,
        useful_tokens: int,
    ) -> SlotObservation:
        self._obj_tokens[client.client_id] = self._obj_tokens.get(client.client_id, 0.0) + float(useful_tokens)
        self._obj_time_ms[client.client_id] = max(
            self._obj_time_ms.get(client.client_id, 0.0), float(client_receive_ms)
        )
        if not self.use_virtual_queues:
            client.z_queue = 0.0
            slot_index = self.slot_index(client_receive_ms)
            slot_totals = self._slot_completions.setdefault(client.client_id, {})
            slot_totals[slot_index] = slot_totals.get(slot_index, 0) + useful_tokens
            return SlotObservation(
                slot_index=slot_index,
                slot_useful_tokens=slot_totals[slot_index],
            )
        slot_index = self.slot_index(client_receive_ms)
        slot_totals = self._slot_completions.setdefault(client.client_id, {})
        slot_totals[slot_index] = slot_totals.get(slot_index, 0) + useful_tokens
        slot_seconds = self.slot_ms / 1000.0

        state = self._slot_state.get(client.client_id)
        if state is None:
            current_slot = slot_index
            slot_base_queue = client.z_queue
            slot_useful_tokens = 0
        else:
            current_slot, slot_base_queue, slot_useful_tokens = state

        if slot_index != current_slot:
            finalized_queue = max(
                0.0,
                slot_base_queue + self.min_tps * slot_seconds - slot_useful_tokens,
            )
            for _ in range(current_slot + 1, slot_index):
                finalized_queue = max(0.0, finalized_queue + self.min_tps * slot_seconds)
            current_slot = slot_index
            slot_base_queue = finalized_queue
            slot_useful_tokens = 0

        slot_useful_tokens += useful_tokens
        client.z_queue = max(
            0.0,
            slot_base_queue + self.min_tps * slot_seconds - slot_useful_tokens,
        )
        self._slot_state[client.client_id] = (
            current_slot,
            slot_base_queue,
            slot_useful_tokens,
        )
        return SlotObservation(
            slot_index=slot_index,
            slot_useful_tokens=slot_totals[slot_index],
        )

    def observe_server_backlog(self, batch_id: int, backlog_ms: float) -> float:
        """server_queue_work="backlog": Q_s is the verifier work (ms) still
        waiting when a batch starts, i.e. the real queue, not a fluid drift
        against a 1/theta_f capacity that ignores the per-batch overhead."""
        if not self.use_virtual_queues:
            self.server_queue = 0.0
            self.server_price = 0.0
            return self.server_price
        if batch_id in self._seen_server_batches:
            return self.server_price
        self._seen_server_batches.add(batch_id)
        self.server_queue = max(0.0, float(backlog_ms))
        return self._refresh_server_price()

    def observe_server_batch(
        self,
        batch_id: int,
        verify_finish_ms: float,
        theta_f_ms_per_token: float,
        verifier_token_cost: int,
    ) -> float:
        if not self.use_virtual_queues:
            self.server_queue = 0.0
            self.server_price = 0.0
            self._seen_server_batches.add(batch_id)
            return self.server_price
        if batch_id in self._seen_server_batches:
            return self.server_price
        self._seen_server_batches.add(batch_id)

        slot_index = self.slot_index(verify_finish_ms)
        slot_budget_ms = self.slot_ms
        state = self._server_slot_state
        if state is None:
            current_slot = slot_index
            slot_base_queue = self.server_queue
            slot_service_ms = 0.0
        else:
            current_slot, slot_base_queue, slot_service_ms = state

        if slot_index != current_slot:
            finalized_queue = max(0.0, slot_base_queue + slot_service_ms - slot_budget_ms)
            for _ in range(current_slot + 1, slot_index):
                finalized_queue = max(0.0, finalized_queue - slot_budget_ms)
            current_slot = slot_index
            slot_base_queue = finalized_queue
            slot_service_ms = 0.0

        gamma_batch_service_ms = max(0.0, float(theta_f_ms_per_token)) * max(
            0,
            int(verifier_token_cost),
        )
        slot_service_ms += gamma_batch_service_ms
        self.server_queue = max(0.0, slot_base_queue + slot_service_ms - slot_budget_ms)
        self._server_slot_state = (current_slot, slot_base_queue, slot_service_ms)
        return self._refresh_server_price()

    def observe_device_service(
        self,
        client_id: int,
        edge_finish_ms: float,
        gamma: int,
        tau_d_ms: float,
        kappa_over_r_ms: float,
    ) -> float:
        if not self.use_virtual_queues:
            return 0.0
        slot_index = self.slot_index(edge_finish_ms)
        slot_budget_ms = self.slot_ms
        state = self._device_slot_state.get(client_id)
        device_round_service_ms = max(0, int(gamma)) * (
            max(0.0, float(tau_d_ms)) + max(0.0, float(kappa_over_r_ms))
        )
        # "lumped" (default; every run before 2026-11-01) charges the whole
        # round to the slot it finishes in, so one gamma=8 draft of ~240 ms
        # "overflows" a 100 ms slot and Q_i spikes although the device is
        # never more than 100% busy; the next round then picks gamma=0.
        # "spread" charges each slot only the part of
        # [edge_finish - service, edge_finish] it contains.
        spread = self.device_service_accounting == "spread" and device_round_service_ms > 0.0
        start_ms = float(edge_finish_ms) - device_round_service_ms
        first_slot = min(self.slot_index(start_ms), slot_index) if spread else slot_index
        if state is None:
            current_slot = first_slot
            slot_base_queue = 0.0
            slot_service_ms = 0.0
        else:
            current_slot, slot_base_queue, slot_service_ms = state

        def advance_to(j: int) -> None:
            nonlocal current_slot, slot_base_queue, slot_service_ms
            if j <= current_slot:
                return
            queue = max(0.0, slot_base_queue + slot_service_ms - slot_budget_ms)
            for _ in range(current_slot + 1, j):
                queue = max(0.0, queue - slot_budget_ms)
            current_slot, slot_base_queue, slot_service_ms = j, queue, 0.0

        if spread:
            for j in range(first_slot, slot_index + 1):
                lo = max(start_ms, j * self.slot_ms)
                hi = min(float(edge_finish_ms), (j + 1) * self.slot_ms)
                advance_to(j)
                # a part falling in an already-closed slot stays in the
                # current one (cannot happen for one sequential device)
                slot_service_ms += max(0.0, hi - lo)
        else:
            advance_to(slot_index)
            slot_service_ms += device_round_service_ms
        device_queue = max(0.0, slot_base_queue + slot_service_ms - slot_budget_ms)
        self._device_slot_state[client_id] = (current_slot, slot_base_queue, slot_service_ms)
        return device_queue

    def update(
        self,
        client: ClientProfile,
        useful_tokens: int,
        client_receive_ms: float,
        edge_finish_ms: float,
        gamma: int,
        tau_d_ms: float,
        kappa_over_r_ms: float,
    ) -> SlotObservation:
        client.device_queue = self.observe_device_service(
            client_id=client.client_id,
            edge_finish_ms=edge_finish_ms,
            gamma=gamma,
            tau_d_ms=tau_d_ms,
            kappa_over_r_ms=kappa_over_r_ms,
        )
        if not self.use_virtual_queues:
            client.device_queue = 0.0
        if self.policy == "goodspeed_orig":
            round_seconds = max(0.0, client_receive_ms - client.virtual_start_time_ms) / 1000.0
            self.observe_goodspeed_orig(client, gamma, useful_tokens, round_seconds)
        return self.observe_completion(client, client_receive_ms, useful_tokens)
