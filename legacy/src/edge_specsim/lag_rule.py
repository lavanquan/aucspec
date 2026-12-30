"""Target-free lag rule controller (verbatim R4 specification).

Reference: Section R4 of the rules that were fixed before the first test of the rule.

Timing note (n_i update):
    EdgeSpecSimulator drives all clients and the verifier on a single virtual
    clock inside one asyncio process, so client_receive_ms (rec_t),
    server_arrival_ms (arrival_at_verifier_ms), and uplink_ms are directly
    observable and the exact R4 formula applies:

        obs_n = rec_t - arrival_at_verifier_ms + uplink_ms

    In a real distributed deployment without synchronized clocks, the server
    cannot observe rec_t or uplink_ms directly and should instead compute:

        obs_n = server_arrival_ms(r) - server_arrival_ms(r - 1) - draft_time(r)

    with draft_time(r) carried in the request header and S_i updated at
    verify_finish_ms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .expectations import expected_useful_tokens_from_profile

# Published constants (R4)
V_CONST = 1100.0
W_Z_CONST = 500.0
V_S_CONST = 50.0
W_CONST = 1.0
DAMP_FACTOR = 0.8
DAMP_FLOOR = 0.2
FILL_EMA_W = 0.05

# New R4 constants
BATCH_EMA_W = 0.05
NI_EMA_W = 0.2
Y_EMA_W = 0.05  # running mean of tokens per round, read by DepthForm
C_W = 3
RATE_WINDOW_MS = 10000.0
T_OUT_MS = 2000.0
TIE_TOL = 1e-12

N_I_TIMING_MODE_VIRTUAL_CLOCK = "virtual_clock_r4"
N_I_TIMING_MODE_SERVER_ARRIVAL = "server_arrival_wall_clock"

MEMBERSHIP_EVENT_TIME_MS = 60000.0
VALID_MEMBERSHIP_EVENTS = (
    "none",
    "leave_0",
    "join_0",
    "fanout_dyn_510s",
    "fanout_dyn_smoke",
    "native_dyn_510s",
)
VALID_HOLD_BACK_MODES = ("deployed", "always", "never")

BETA_FAIR_DEFAULT_BETA = 1.0
BETA_FAIR_DEFAULT_EPS = 1.0
BETA_FAIR_DEFAULT_SCALE = 1000.0
BETA_FAIR_DEFAULT_ALPHA_AGE = 1.0


@dataclass(frozen=True)
class DepthForm:
    """Term of the depth rule: the weight of the tokens is max(0, V + w_z * term), with

        term = k * (L_i + y_i / 2)    half_round true
        term = k * L_i                half_round false

    L_i is the shortfall of client i (negative: it leads) and y_i its running mean
    of tokens per round. reaction gives k:

        "damped"        d = max(0.2, 1 - 0.8 * fill)
        a number > 0    that number
        "round"         V / (w_z * c_w * y_i): a lead of c_w own rounds takes the
                        whole weight V

    While y_i is not known, y_i / 2 counts as 0, and so does the k of "round".
    DepthForm() is the rule of a run without controller.lag_rule_depth_form.
    """

    reaction: str | float = "damped"
    half_round: bool = False

    def __post_init__(self) -> None:
        r = self.reaction
        is_number = not isinstance(r, bool) and isinstance(r, (int, float))
        if not (r in ("damped", "round") if isinstance(r, str) else is_number and math.isfinite(r) and r > 0.0):
            raise ValueError(
                "controller.lag_rule_depth_form.reaction must be damped, round or a finite number > 0, "
                f"got {r!r}"
            )
        if not isinstance(self.half_round, bool):
            raise ValueError(
                f"controller.lag_rule_depth_form.half_round must be true or false, got {self.half_round!r}"
            )

    def factor(self, d: float, y: float | None) -> float:
        """k of the term. A mean of 0 tokens per round counts as not known."""
        if self.reaction == "damped":
            return d
        if self.reaction == "round":
            return V_CONST / (W_Z_CONST * C_W * y) if y else 0.0
        return float(self.reaction)


@dataclass(frozen=True)
class PriceProfile:
    """Time of a verifier batch in which no question starts, measured before the run on the machine of the run:

        fixed_ms + per_request_ms * requests + per_position_ms * positions
    """

    fixed_ms: float
    per_request_ms: float
    per_position_ms: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not is_number or not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"controller.lag_rule_price_profile.{name} must be a finite number >= 0, got {value!r}"
                )
        if self.per_position_ms == 0.0:
            raise ValueError("controller.lag_rule_price_profile.per_position_ms must be > 0")

    def batch_ms(self, requests: int, positions: int) -> float:
        return self.fixed_ms + self.per_request_ms * requests + self.per_position_ms * positions


def membership_event_setting(
    sim_cfg: dict[str, Any],
    batching_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[int, float], dict[int, float]]:
    """Parse optional simulation.membership_event (default 'none').

    Returns (event_name, join_at_ms, leave_at_ms). Matches R4 and G2:
    'leave_0' stops client 0 after its first receipt >= 60000.0 ms (then
    LagRuleState.expire_idle removes it after T_out = 2000.0 ms);
    'join_0' starts with client 0 absent (N - 1 active of N total) and starts
    client 0 at virtual_time_ms = 60000.0 ms (requires causal_batching: true
    so the joiner wake hook is driven before batches);
    'fanout_dyn_510s' and 'fanout_dyn_smoke' run the 4-phase 16->48->64->24
    schedule (requires causal_batching: true).
    """
    raw = (sim_cfg or {}).get("membership_event", "none")
    if not isinstance(raw, str) or raw not in VALID_MEMBERSHIP_EVENTS:
        raise ValueError(
            "simulation.membership_event must be one of "
            f"{', '.join(VALID_MEMBERSHIP_EVENTS)}, got {raw!r}"
        )
    if raw == "leave_0":
        return raw, {}, {0: MEMBERSHIP_EVENT_TIME_MS}
    if raw == "join_0":
        if batching_cfg is not None and not bool(batching_cfg.get("causal_batching", False)):
            raise ValueError(
                "simulation.membership_event: join_0 requires verification_batching.causal_batching: true"
            )
        return raw, {0: MEMBERSHIP_EVENT_TIME_MS}, {}
    if raw == "fanout_dyn_510s":
        if batching_cfg is not None and not bool(batching_cfg.get("causal_batching", False)):
            raise ValueError(
                "simulation.membership_event: fanout_dyn_510s requires verification_batching.causal_batching: true"
            )
        join_at = {c: 150000.0 for c in range(16, 48)}
        join_at.update({c: 270000.0 for c in range(48, 64)})
        leave_at = {c: 390000.0 for c in range(24, 64)}
        return raw, join_at, leave_at
    if raw == "fanout_dyn_smoke":
        if batching_cfg is not None and not bool(batching_cfg.get("causal_batching", False)):
            raise ValueError(
                "simulation.membership_event: fanout_dyn_smoke requires verification_batching.causal_batching: true"
            )
        join_at = {c: 30000.0 for c in range(16, 48)}
        join_at.update({c: 45000.0 for c in range(48, 64)})
        leave_at = {c: 60000.0 for c in range(24, 64)}
        return raw, join_at, leave_at
    if raw == "native_dyn_510s":
        if batching_cfg is not None and not bool(batching_cfg.get("causal_batching", False)):
            raise ValueError(
                "simulation.membership_event: native_dyn_510s requires verification_batching.causal_batching: true"
            )
        join_at = {c: 150000.0 for c in range(16, 64)}
        join_at.update({c: 270000.0 for c in range(64, 128)})
        leave_at = {c: 390000.0 for c in range(32, 128)}
        return raw, join_at, leave_at
    return "none", {}, {}


def lag_rule_hold_back_mode_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
) -> str:
    """Parse optional controller.lag_rule_hold_back_mode (default 'deployed')."""
    cfg = controller_cfg or {}
    if "lag_rule_hold_back_mode" not in cfg:
        return "deployed"
    raw = cfg["lag_rule_hold_back_mode"]
    if not isinstance(raw, str) or raw not in VALID_HOLD_BACK_MODES:
        raise ValueError(
            "controller.lag_rule_hold_back_mode must be one of "
            f"{', '.join(VALID_HOLD_BACK_MODES)}, got {raw!r}"
        )
    if not lag_rule_enabled:
        raise ValueError(
            "controller.lag_rule_hold_back_mode requires controller.lag_rule: true"
        )
    return raw


def lag_rule_aging_only_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
) -> bool:
    """Parse optional controller.lag_rule_aging_only (default false)."""
    raw = (controller_cfg or {}).get("lag_rule_aging_only", False)
    if not isinstance(raw, bool):
        raise ValueError(f"controller.lag_rule_aging_only must be true or false, got {raw!r}")
    if raw and not lag_rule_enabled:
        raise ValueError(
            "controller.lag_rule_aging_only: true requires controller.lag_rule: true"
        )
    return raw


def lag_rule_surplus_cap_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
) -> float | None:
    """Parse optional controller.lag_rule_surplus_cap (default None = uncapped)."""
    cfg = controller_cfg or {}
    if "lag_rule_surplus_cap" not in cfg or cfg["lag_rule_surplus_cap"] is None:
        return None
    raw = cfg["lag_rule_surplus_cap"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise ValueError(
            f"controller.lag_rule_surplus_cap must be a finite number > 0 or null, got {raw!r}"
        )
    val = float(raw)
    if val <= 0.0:
        raise ValueError(
            f"controller.lag_rule_surplus_cap must be > 0, got {raw!r}"
        )
    if not lag_rule_enabled:
        raise ValueError(
            "controller.lag_rule_surplus_cap requires controller.lag_rule: true"
        )
    return val


def lag_rule_depth_form_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
) -> DepthForm | None:
    """Parse optional controller.lag_rule_depth_form (default None = the damped term
    without half a round). A mapping with exactly the two fields of DepthForm."""
    cfg = controller_cfg or {}
    if "lag_rule_depth_form" not in cfg:
        return None
    raw = cfg["lag_rule_depth_form"]
    if not isinstance(raw, dict) or set(raw) != {"reaction", "half_round"}:
        raise ValueError(
            f"controller.lag_rule_depth_form must have reaction and half_round, got {raw!r}"
        )
    form = DepthForm(raw["reaction"], raw["half_round"])
    if not lag_rule_enabled:
        raise ValueError("controller.lag_rule_depth_form requires controller.lag_rule: true")
    return form


FIRST_REQUESTS_ORDER_ONLY = "order_only"


def lag_rule_first_requests_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
) -> bool | str:
    """Parse optional controller.lag_rule_first_requests (default false).

    When true, a client outside the active set drafts nothing, and the waiting
    requests of clients that joined and have no receipt since go into a batch
    after the overdue requests and before the knapsack, in order of arrival.
    With order_only the order is the same, and a client outside the active set
    keeps its usual draft.
    """
    raw = (controller_cfg or {}).get("lag_rule_first_requests", False)
    if not isinstance(raw, bool) and raw != FIRST_REQUESTS_ORDER_ONLY:
        raise ValueError(
            f"controller.lag_rule_first_requests must be true or false, or {FIRST_REQUESTS_ORDER_ONLY}, got {raw!r}"
        )
    if raw and not lag_rule_enabled:
        raise ValueError(
            f"controller.lag_rule_first_requests: {str(raw).lower()} requires controller.lag_rule: true"
        )
    return raw


def lag_rule_shared_acceptance_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
    verify_mode: str,
) -> bool:
    """Parse optional controller.lag_rule_shared_acceptance (default false).

    When true, the depth of a client that joins is chosen with the acceptance of
    all clients together until its own first drafted token has been judged, in
    place of the starting value. Clients of the start keep the starting value.
    The counts are kept by position, so learning.profile_mode must be position.

    Only native verification (v1_native) checks a draft in one pass. Elsewhere
    every drafted position costs verifier time, and a deeper first request would
    delay the first token of the clients that join. There the setting needs
    lag_rule_first_requests: true, which sends the first request without a draft.
    """
    cfg = controller_cfg or {}
    raw = cfg.get("lag_rule_shared_acceptance", False)
    if not isinstance(raw, bool):
        raise ValueError(f"controller.lag_rule_shared_acceptance must be true or false, got {raw!r}")
    if not raw:
        return False
    if not lag_rule_enabled:
        raise ValueError("controller.lag_rule_shared_acceptance: true requires controller.lag_rule: true")
    mode = (cfg.get("learning") or {}).get("profile_mode", "position")
    if str(mode).lower() != "position":
        raise ValueError(
            "controller.lag_rule_shared_acceptance: true requires "
            f"controller.learning.profile_mode: position, got {mode!r}"
        )
    first = cfg.get("lag_rule_first_requests", False)
    if verify_mode != "v1_native" and first is not True:
        raise ValueError(
            f"controller.lag_rule_shared_acceptance: true with models.target_verify_mode: {verify_mode} requires "
            f"controller.lag_rule_first_requests: true, got {first!r}. Otherwise clients that join would draft deeper in "
            "their first request, and their first token would come later"
        )
    return True


def lag_rule_price_profile_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
    batching_cfg: dict[str, Any] | None = None,
) -> PriceProfile | None:
    """Parse optional controller.lag_rule_price_profile (default None = the told price
    is taken as right). A mapping with exactly the three fields of PriceProfile.

    When set, the cost of depth is multiplied by the measured slowdown of the
    verifier against this profile (LagRuleState.price_ratio).

    The profile holds the time of whole batches with no draft beside them. So it
    needs service_time_model: batch_wall (per_request_average divides the time by
    the batch size) and wait_for_all_drafts: true (drafts beside a batch make it
    longer, and that time would be read as a price).
    """
    cfg = controller_cfg or {}
    if "lag_rule_price_profile" not in cfg:
        return None
    raw = cfg["lag_rule_price_profile"]
    if not isinstance(raw, dict) or set(raw) != {"fixed_ms", "per_request_ms", "per_position_ms"}:
        raise ValueError(
            "controller.lag_rule_price_profile must have fixed_ms, per_request_ms and per_position_ms, "
            f"got {raw!r}"
        )
    profile = PriceProfile(**raw)
    if not lag_rule_enabled:
        raise ValueError("controller.lag_rule_price_profile requires controller.lag_rule: true")
    batching = batching_cfg or {}
    if batching.get("wait_for_all_drafts", False) is not True:
        raise ValueError(
            "controller.lag_rule_price_profile requires verification_batching.wait_for_all_drafts: true"
        )
    model = batching.get("service_time_model", "per_request_average")
    if str(model).lower() != "batch_wall":
        raise ValueError(
            "controller.lag_rule_price_profile requires "
            f"verification_batching.service_time_model: batch_wall, got {model!r}"
        )
    return profile


def lag_rule_shorten_to_fit_setting(
    controller_cfg: dict[str, Any],
    lag_rule_enabled: bool,
    price_profile: PriceProfile | None,
    value_acceptance: str,
) -> bool:
    """Parse optional controller.lag_rule_shorten_to_fit (default false). See shorten_to_fit.

    The rule compares two batches by their time in lag_rule_price_profile, and reads the acceptance of a request
    from the batch value. That must be the mean and not the upper bound, so value_acceptance must be point.
    """
    raw = (controller_cfg or {}).get("lag_rule_shorten_to_fit", False)
    if not isinstance(raw, bool):
        raise ValueError(f"controller.lag_rule_shorten_to_fit must be true or false, got {raw!r}")
    if not raw:
        return False
    if not lag_rule_enabled:
        raise ValueError("controller.lag_rule_shorten_to_fit: true requires controller.lag_rule: true")
    if price_profile is None:
        raise ValueError("controller.lag_rule_shorten_to_fit: true requires controller.lag_rule_price_profile")
    if value_acceptance != "point":
        raise ValueError(
            "controller.lag_rule_shorten_to_fit: true requires verification_batching.value_acceptance: point, "
            f"got {value_acceptance!r}"
        )
    return True


def stall_repair_setting(
    controller_cfg: dict[str, Any],
    batching_cfg: dict[str, Any] | None = None,
) -> bool:
    """Parse optional controller.stall_repair (default false).

    When true, a client also leaves the active set at a batch start if the
    server holds no request of it and T_OUT_MS have passed since its last
    receipt. It needs a controller with an active set (lag_rule or
    beta_fair_ra). It also needs wait_for_all_drafts: only then is every
    receipt of the batch before known when the next batch is planned.

    With beta_fair_ra it also needs the joining rule, beta_fair_join_warmup_ms
    > 0. Without that rule the rate of a client that returns is its tokens over
    the whole rate window, which holds the time it was away. It then looks slow,
    and the depths of all other clients fall.
    """
    cfg = controller_cfg or {}
    raw = cfg.get("stall_repair", False)
    if not isinstance(raw, bool):
        raise ValueError(f"controller.stall_repair must be true or false, got {raw!r}")
    if not raw:
        return False
    if cfg.get("lag_rule", False) is not True and cfg.get("beta_fair_ra", False) is not True:
        raise ValueError(
            "controller.stall_repair: true requires controller.lag_rule or controller.beta_fair_ra: true"
        )
    if (batching_cfg or {}).get("wait_for_all_drafts", False) is not True:
        raise ValueError(
            "controller.stall_repair: true requires verification_batching.wait_for_all_drafts: true"
        )
    if cfg.get("beta_fair_ra", False) is True and not _parse_finite_float(
        cfg, "beta_fair_join_warmup_ms", 0.0, strictly_positive=False
    ) > 0.0:
        raise ValueError(
            "controller.stall_repair: true with controller.beta_fair_ra: true requires "
            "controller.beta_fair_join_warmup_ms > 0"
        )
    return True


def lift_join_active_mean_setting(controller_cfg: dict[str, Any]) -> bool:
    """Parse optional controller.lift_join_active_mean (default false).

    When true (Target-LIFT / capacity_dpp only), initializes a joiner's
    deficit z_queue to the current active-set mean upon joiner admission.
    """
    cfg = controller_cfg or {}
    raw = cfg.get("lift_join_active_mean", False)
    if not isinstance(raw, bool):
        raise ValueError(
            f"controller.lift_join_active_mean must be true or false, got {raw!r}"
        )
    if not raw:
        return False
    if cfg.get("lag_rule", False) is True:
        raise ValueError(
            "controller.lift_join_active_mean: true requires controller.lag_rule: false"
        )
    if cfg.get("beta_fair_ra", False) is True:
        raise ValueError(
            "controller.lift_join_active_mean: true requires controller.beta_fair_ra: false"
        )
    policy = str(cfg.get("policy", "adaptive_ucb")).lower()
    if policy != "capacity_dpp":
        raise ValueError(
            f"controller.lift_join_active_mean: true requires controller.policy: capacity_dpp, got {policy!r}"
        )
    return True


def _parse_finite_float(cfg: dict[str, Any], key: str, default: float, *, strictly_positive: bool) -> float:
    raw = cfg.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise ValueError(f"controller.{key} must be a finite number, got {raw!r}")
    val = float(raw)
    if strictly_positive and val <= 0.0:
        raise ValueError(f"controller.{key} must be > 0, got {raw!r}")
    if not strictly_positive and val < 0.0:
        raise ValueError(f"controller.{key} must be >= 0, got {raw!r}")
    return val


def beta_fair_ra_setting(
    controller_cfg: dict[str, Any],
    batching_cfg: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Parse optional controller.beta_fair_ra (default false).

    Returns None when disabled, or a dict of validated hyperparameters
    {'beta', 'eps', 'scale', 'alpha_age'} when enabled.
    """
    cfg = controller_cfg or {}
    value = cfg.get("beta_fair_ra", False)
    if not isinstance(value, bool):
        raise ValueError(f"controller.beta_fair_ra must be true or false, got {value!r}")
    if not value:
        return None
    if cfg.get("lag_rule", False) is True:
        raise ValueError("controller.beta_fair_ra: true requires controller.lag_rule: false")
    policy = str(cfg.get("policy", "adaptive_ucb")).lower()
    if policy != "capacity_dpp":
        raise ValueError(
            f"controller.beta_fair_ra: true requires controller.policy: capacity_dpp, got {policy!r}"
        )
    if batching_cfg is not None:
        scheduler = str(batching_cfg.get("scheduler", "fcfs")).lower()
        if scheduler != "capacity_knapsack":
            raise ValueError(
                "controller.beta_fair_ra: true requires "
                f"verification_batching.scheduler: capacity_knapsack, got {scheduler!r}"
            )
        dispatch_mode = str(batching_cfg.get("dispatch_mode", "window")).lower()
        if dispatch_mode != "continuous":
            raise ValueError(
                "controller.beta_fair_ra: true requires "
                f"verification_batching.dispatch_mode: continuous, got {dispatch_mode!r}"
            )
        signal = str(batching_cfg.get("theta_f_signal", "none")).lower()
        if signal != "fixed":
            raise ValueError(
                "controller.beta_fair_ra: true requires "
                f"verification_batching.theta_f_signal: fixed, got {signal!r}"
            )
        raw_theta = batching_cfg.get("theta_f_fixed_ms", None)
        if (
            raw_theta is None
            or isinstance(raw_theta, bool)
            or not isinstance(raw_theta, (int, float))
            or not math.isfinite(float(raw_theta))
            or float(raw_theta) < 0.0
        ):
            raise ValueError(
                "controller.beta_fair_ra: true requires a finite "
                f"verification_batching.theta_f_fixed_ms >= 0, got {raw_theta!r}"
            )
    return {
        "beta": _parse_finite_float(cfg, "beta_fair_beta", BETA_FAIR_DEFAULT_BETA, strictly_positive=True),
        "eps": _parse_finite_float(cfg, "beta_fair_eps", BETA_FAIR_DEFAULT_EPS, strictly_positive=True),
        "scale": _parse_finite_float(cfg, "beta_fair_scale", BETA_FAIR_DEFAULT_SCALE, strictly_positive=False),
        "alpha_age": _parse_finite_float(
            cfg, "beta_fair_alpha_age", BETA_FAIR_DEFAULT_ALPHA_AGE, strictly_positive=False
        ),
        "rate_window_ms": _parse_finite_float(
            cfg, "beta_fair_rate_window_ms", RATE_WINDOW_MS, strictly_positive=True
        ),
        "join_warmup_ms": _parse_finite_float(
            cfg, "beta_fair_join_warmup_ms", 0.0, strictly_positive=False
        ),
    }


def lag_rule_setting(
    controller_cfg: dict[str, Any],
    batching_cfg: dict[str, Any] | None = None,
) -> bool:
    """controller.lag_rule of a run, false if absent.

    Must be true or false (never a string or int). When true, requires
    controller.policy == capacity_dpp and, when batching_cfg is provided,
    verification_batching.scheduler == capacity_knapsack with a fixed finite
    non-negative theta_f_fixed_ms (so the switch is never silently ignored and
    b = theta uses the published fixed per-position verifier price).
    """
    value = (controller_cfg or {}).get("lag_rule", False)
    if not isinstance(value, bool):
        raise ValueError(f"controller.lag_rule must be true or false, got {value!r}")
    if not value:
        return False
    policy = str(controller_cfg.get("policy", "adaptive_ucb")).lower()
    if policy != "capacity_dpp":
        raise ValueError(
            f"controller.lag_rule: true requires controller.policy: capacity_dpp, got {policy!r}"
        )
    if batching_cfg is not None:
        scheduler = str(batching_cfg.get("scheduler", "fcfs")).lower()
        if scheduler != "capacity_knapsack":
            raise ValueError(
                "controller.lag_rule: true requires "
                f"verification_batching.scheduler: capacity_knapsack, got {scheduler!r}"
            )
        dispatch_mode = str(batching_cfg.get("dispatch_mode", "window")).lower()
        if dispatch_mode != "continuous":
            raise ValueError(
                "controller.lag_rule: true requires "
                f"verification_batching.dispatch_mode: continuous, got {dispatch_mode!r}"
            )
        signal = str(batching_cfg.get("theta_f_signal", "none")).lower()
        if signal != "fixed":
            raise ValueError(
                "controller.lag_rule: true requires "
                f"verification_batching.theta_f_signal: fixed, got {signal!r}"
            )
        raw_theta = batching_cfg.get("theta_f_fixed_ms", None)
        if (
            raw_theta is None
            or isinstance(raw_theta, bool)
            or not isinstance(raw_theta, (int, float))
            or not math.isfinite(float(raw_theta))
            or float(raw_theta) < 0.0
        ):
            raise ValueError(
                "controller.lag_rule: true requires a finite "
                f"verification_batching.theta_f_fixed_ms >= 0, got {raw_theta!r}"
            )
    return True


def capacity_floor_k0(budget: int, bmax: int, gmax: int) -> int:
    """R4: K0 = max(1, min(B_max, floor(G / (g_max + 1))))."""
    return max(1, min(int(bmax), int(budget) // (int(gmax) + 1)))


def damp_of(fill: float | None) -> float:
    """R4: fill = 1.0 before the first batch completes; d = max(0.2, 1.0 - 0.8 * fill)."""
    f = 1.0 if fill is None else float(fill)
    return max(DAMP_FLOOR, 1.0 - DAMP_FACTOR * f)


def score_depth(
    profile_up: Sequence[float],
    gmax: int,
    z_val: float,
    q_s: float,
    theta: float,
    n_act: int,
    tie_tol: float = TIE_TOL,
    gamma_choices: Sequence[int] | None = None,
    cost_ratio: float = 1.0,
) -> tuple[int, float]:
    """R4 step 4: argmax_g score(g; z_val) over {0..gmax}, tie-break to smaller g.

    score(g; z_val) = max(0.0, V + z_val) * phi_i^up(g)
                      - Q_s * theta * (g + 1)
                      - 0.5 * W * max(1, |A|) * (theta * (g + 1))^2

    profile_up is 0-indexed [alpha_1, ..., alpha_gmax] (matching
    ClientProfile.positional_acceptance_profile).
    cost_ratio multiplies the sum of the two cost terms. At exactly 1.0 the
    expression without it is used, so that no last bit of a score moves.
    Returns (best_g, best_score).
    """
    n_eff = max(1, int(n_act))
    pos_w = max(0.0, V_CONST + float(z_val))
    candidates = sorted({int(g) for g in gamma_choices}) if gamma_choices is not None else list(range(int(gmax) + 1))
    if not candidates:
        if cost_ratio != 1.0:
            return 0, pos_w - cost_ratio * (float(q_s) * float(theta) + 0.5 * W_CONST * n_eff * float(theta) ** 2)
        return 0, pos_w - float(q_s) * float(theta) - 0.5 * W_CONST * n_eff * float(theta) ** 2

    def score(phi: float, w: float) -> float:
        if cost_ratio != 1.0:
            return pos_w * phi - cost_ratio * (float(q_s) * w + 0.5 * W_CONST * n_eff * w * w)
        return pos_w * phi - float(q_s) * w - 0.5 * W_CONST * n_eff * w * w

    best_g = candidates[0]
    phi0 = 1.0 if best_g == 0 else expected_useful_tokens_from_profile(list(profile_up[:best_g]))
    best_s = score(phi0, float(theta) * (best_g + 1))
    for g in candidates[1:]:
        phi = expected_useful_tokens_from_profile(list(profile_up[:g]))
        s = score(phi, float(theta) * (g + 1))
        if s > best_s + tie_tol:
            best_g = g
            best_s = s
    return best_g, best_s


def hold_switch_u(
    g: int,
    e: float,
    theta: float,
    n_i: float,
    f_i: float,
    tau_i: float,
) -> float:
    """R4 step 7: u_i(g) = (e + theta * (g + 1)) / (n_i + (f_i if g > 0 else 0) + g * tau_i)."""
    denom = float(n_i) + (float(f_i) + float(g) * float(tau_i) if g > 0 else 0.0)
    if denom <= 0.0:
        return float("inf")
    return (float(e) + float(theta) * (g + 1)) / denom


def hold_switch_choose(
    g1: int,
    g0: int,
    tbar: float | None,
    pbar: float | None,
    kbar: float | None,
    n_i: float | None,
    theta: float,
    f_i: float,
    tau_i: float,
    tie_tol: float = TIE_TOL,
) -> tuple[int, bool]:
    """R4 step 7: choose g in {g1..g0} minimizing u_i(g), tie-break to smaller g.

    Uses b = theta (no online regression). Returns (chosen_g, evaluated_hold).
    """
    if g1 >= g0:
        return int(g1), False
    if tbar is None or pbar is None or kbar is None or n_i is None:
        return int(g0), False
    e = max(0.0, float(tbar) - float(theta) * float(pbar)) / float(kbar)
    best_g = int(g1)
    best_u = hold_switch_u(best_g, e, theta, n_i, f_i, tau_i)
    for g in range(int(g1) + 1, int(g0) + 1):
        u = hold_switch_u(g, e, theta, n_i, f_i, tau_i)
        if u < best_u - tie_tol:
            best_g = g
            best_u = u
    return best_g, True


def compute_mhat(
    recent: Sequence[tuple[float, int, float]],
    active_set: set[int] | frozenset[int],
    now: float,
    rate_window_ms: float = RATE_WINDOW_MS,
) -> tuple[float, list[tuple[float, int, float]]]:
    """R4 step 3: full-scan eviction of receipt_time_ms < now - 10000.0;
    sum tokens over remaining entries with client_id in A and receipt_time_ms <= now;
    divide by max(1.0, min(now / 1000.0, 10.0)) * max(1, |A|).

    Does not assume `recent` is sorted by receipt_time_ms.
    Returns (mhat, pruned_recent).
    """
    cutoff = float(now) - float(rate_window_ms)
    kept: list[tuple[float, int, float]] = []
    tok_active = 0.0
    for entry in recent:
        rec_t, cid, tokens = entry
        if rec_t < cutoff:
            continue
        kept.append((float(rec_t), int(cid), float(tokens)))
        if cid in active_set and rec_t <= now:
            tok_active += float(tokens)
    win_s = max(1.0, min(float(now) / 1000.0, float(rate_window_ms) / 1000.0))
    mhat = tok_active / (win_s * max(1, len(active_set)))
    return mhat, kept


def compute_client_inv_rates(
    recent: Sequence[tuple[float, int, float]],
    active_set: set[int] | frozenset[int],
    now: float,
    beta: float,
    eps: float,
    rate_window_ms: float = RATE_WINDOW_MS,
    join_times: dict[int, float] | None = None,
    join_warmup_ms: float = 0.0,
) -> tuple[dict[int, float], list[tuple[float, int, float]]]:
    """Sliding-window inverse rate 1 / max(r_hat_i, eps)**beta for each active client.

    Evicts receipt_time_ms < now - rate_window_ms and sums tokens over remaining
    entries with client_id in active_set and receipt_time_ms <= now.

    When join_warmup_ms > 0, any active client within its first join_warmup_ms
    since join_times.get(cid, 0.0) (or since t=0) uses the mean rate of
    established active clients (or 1.0 if none are established yet).
    """
    cutoff = float(now) - float(rate_window_ms)
    kept: list[tuple[float, int, float]] = []
    eps_f = float(eps)
    beta_f = float(beta)
    warmup_f = float(join_warmup_ms)
    if warmup_f <= 0.0:
        tok_by_c: dict[int, float] = {}
        for entry in recent:
            rec_t, cid, tokens = entry
            if rec_t < cutoff:
                continue
            rec_f = float(rec_t)
            cid_i = int(cid)
            tok_f = float(tokens)
            kept.append((rec_f, cid_i, tok_f))
            if cid_i in active_set and rec_f <= now:
                tok_by_c[cid_i] = tok_by_c.get(cid_i, 0.0) + tok_f
        win_s = max(1.0, min(float(now) / 1000.0, float(rate_window_ms) / 1000.0))
        inv_r: dict[int, float] = {}
        for cid in active_set:
            r_hat = tok_by_c.get(cid, 0.0) / win_s
            r_tilde = max(r_hat, eps_f)
            inv_r[cid] = 1.0 / (r_tilde ** beta_f)
        return inv_r, kept

    jmap = join_times or {}
    tok_by_c = {}
    for entry in recent:
        rec_t, cid, tokens = entry
        if rec_t < cutoff:
            continue
        rec_f = float(rec_t)
        cid_i = int(cid)
        tok_f = float(tokens)
        kept.append((rec_f, cid_i, tok_f))
        if cid_i in active_set and rec_f <= now:
            jt = float(jmap.get(cid_i, 0.0))
            if rec_f >= jt:
                tok_by_c[cid_i] = tok_by_c.get(cid_i, 0.0) + tok_f

    rates: dict[int, float | None] = {}
    for cid in sorted(active_set):
        jt = float(jmap.get(cid, 0.0))
        elapsed_ms = min(float(now), float(rate_window_ms), float(now) - jt)
        if elapsed_ms >= warmup_f and elapsed_ms > 0.0:
            rates[cid] = tok_by_c.get(cid, 0.0) / (elapsed_ms / 1000.0)
        else:
            rates[cid] = None
    known = [v for v in rates.values() if v is not None]
    mean_r = (math.fsum(known) / len(known)) if known else 1.0
    inv_r = {}
    for cid in active_set:
        r_eff = mean_r if rates[cid] is None else float(rates[cid])
        r_tilde = max(r_eff, eps_f)
        inv_r[cid] = 1.0 / (r_tilde ** beta_f)
    return inv_r, kept


@dataclass(frozen=True)
class LagBatchPlan:
    """Side-effect-free batch selection plan, committed once per executed batch."""

    now: float
    expired_ids: tuple[int, ...]
    admitted_ids: tuple[tuple[int, float], ...]
    pruned_recent: list[tuple[float, int, float]]
    mhat: float
    selected: tuple[Any, ...]
    overdue_placed: int
    had_overdue: bool
    warnings: tuple[str, ...]
    state_version: int
    # The clients of expired_ids that leave by controller.stall_repair only.
    stalled_ids: tuple[int, ...] = ()
    # The clients whose requests were placed as first requests, in that order.
    first_ids: tuple[int, ...] = ()
    # Draft tokens to verify, one number for each request of `selected`. None: every draft is verified whole.
    verified_tokens: tuple[int, ...] | None = None


def batch_weights(
    requests: Sequence[Any],
    now: float,
    active_set: set[int] | frozenset[int],
    sig_map: dict[int, float],
    rate: float,
) -> list[float]:
    """Weight of each request in the batch value: V_s + w_z * (A_r - A_min), where A_r = -S_j + rate * (its wait in s)
    and A_min is the smallest A_r of these requests. A client outside the active set counts as S_j = 0."""
    aged = [
        -(float(sig_map[int(req.client_id)]) if int(req.client_id) in active_set else 0.0)
        + float(rate) * (max(0.0, float(now) - float(req.arrival_time)) / 1000.0)
        for req in requests
    ]
    a_min = min(aged)
    return [V_S_CONST + W_Z_CONST * (a - a_min) for a in aged]


def select_batch_core(
    requests: Sequence[Any],
    now: float,
    budget: int,
    bmax: int,
    gmax: int,
    active_set: set[int] | frozenset[int],
    sig_map: dict[int, float],
    skipped_map: dict[int, int],
    mhat: float,
    knapsack_fn: Callable[[list[Any], int, int, Callable[[Any], float]], list[Any]],
    c_w: int = C_W,
    warn_list: list[str] | None = None,
    new_clients: set[int] | frozenset[int] = frozenset(),
    first_list: list[int] | None = None,
) -> tuple[list[Any], int, bool]:
    """R4 steps 4 to 5 (pure batch selection).

    Each item in `requests` exposes `.client_id`, `.arrival_time`,
    `.verifier_token_cost` (= gamma + 1), and `.expected_useful_tokens`.
    `knapsack_fn(eligible, max_batch_size, verify_token_budget, value_fn)`
    is VerificationQueue._select_knapsack.

    Requests of `new_clients` form a group between the overdue requests and the
    knapsack, in order of arrival, up to the first that does not fit. Their
    client ids are appended to `first_list` in the order of placement.

    Returns (selected_requests_in_queue_order, overdue_placed_count, had_overdue).
    """
    if not requests:
        return [], 0, False

    k0 = capacity_floor_k0(budget, bmax, gmax)
    batch_limit = int(c_w) * math.ceil(max(1, len(active_set)) / k0)

    costs = [int(req.verifier_token_cost) for req in requests]
    overdue = [i for i, req in enumerate(requests) if skipped_map.get(id(req), 0) >= batch_limit]
    had_overdue = bool(overdue)

    # Sort overdue by descending wait (now - arrival_time[r]), tie-break smaller client ID.
    overdue.sort(key=lambda i: (-(float(now) - float(requests[i].arrival_time)), int(requests[i].client_id)))
    rem_g = int(budget)
    rem_b = int(bmax)
    selected_idx: list[int] = []
    selected_set: set[int] = set()
    for i in overdue:
        if costs[i] <= rem_g and rem_b >= 1:
            selected_idx.append(i)
            selected_set.add(i)
            rem_g -= costs[i]
            rem_b -= 1
        else:
            # Strict oldest-first placement: stop immediately at first non-fitting overdue.
            break
    overdue_placed = len(selected_idx)

    first = [i for i, req in enumerate(requests) if i not in selected_set and int(req.client_id) in new_clients]
    first.sort(key=lambda i: (float(requests[i].arrival_time), int(requests[i].client_id)))
    for i in first:
        if costs[i] > rem_g or rem_b < 1:
            break
        selected_idx.append(i)
        selected_set.add(i)
        rem_g -= costs[i]
        rem_b -= 1
        if first_list is not None:
            first_list.append(int(requests[i].client_id))

    # Step 5: knapsack on rest (all waiting requests not in selected).
    rest = [i for i in range(len(requests)) if i not in selected_set]
    if rest and rem_b >= 1 and rem_g >= 1:
        if warn_list is not None:
            warn_list.extend(
                f"client {int(requests[i].client_id)} in rest not in A at now={now}"
                for i in rest
                if int(requests[i].client_id) not in active_set
            )
        # A_min is computed over rest ONLY, after removing placed overdue and first requests.
        weight = dict(zip(rest, batch_weights([requests[i] for i in rest], now, active_set, sig_map, mhat)))

        # Sort rest by ascending client_id so lexicographic index ties prefer smaller client ID.
        rest_sorted = sorted(rest, key=lambda i: int(requests[i].client_id))
        rest_reqs = [requests[i] for i in rest_sorted]
        val_by_req_id = {
            id(requests[i]): weight[i] * float(requests[i].expected_useful_tokens)
            for i in rest_sorted
        }
        chosen_rest = knapsack_fn(rest_reqs, rem_b, rem_g, lambda req: val_by_req_id[id(req)])
        chosen_rest_ids = {id(req) for req in chosen_rest}
        for i in rest_sorted:
            if id(requests[i]) in chosen_rest_ids:
                selected_idx.append(i)

    selected_idx.sort()
    return [requests[i] for i in selected_idx], overdue_placed, had_overdue


def shorten_to_fit(
    requests: Sequence[Any],
    weights: Sequence[float],
    present: Sequence[Any],
    budget: int,
    bmax: int,
    profile: PriceProfile,
    *,
    overdue: bool,
    first: bool,
) -> list[tuple[Any, int]] | None:
    """controller.lag_rule_shorten_to_fit: let some drafts lose their last token, so that all waiting requests fit.

    `requests` are all that wait, `weights` their weights in the batch value, `present` the batch formed from them.
    Of the requests, the bmax with the largest weights are kept. As many drafts lose their last token as there are
    positions over the budget, those with the smallest weight x (acceptance of the whole draft) first. That batch is
    taken if it has at least as many expected tokens per ms of `profile` as `present`.

    Returns (request, draft tokens to verify) in queue order, or None if `present` stays. It stays if all requests
    fit, if one is overdue, or if one is a first request and not all can be kept: the rule has no order for these.
    Pure: no request is changed. Ties go by the smaller client id.
    """
    if overdue or (first and len(requests) > bmax) or sum(req.gamma + 1 for req in requests) <= budget:
        return None
    for req in requests:
        if len(req.expected_acceptance_profile) != req.gamma:
            raise ValueError(
                f"the request of client {req.client_id} has {req.gamma} drafted tokens and "
                f"{len(req.expected_acceptance_profile)} acceptances"
            )
    kept = sorted(range(len(requests)), key=lambda i: (-weights[i], requests[i].client_id))[:bmax]
    over = sum(requests[i].gamma + 1 for i in kept) - budget
    last = sorted(
        (weights[i] * math.prod(requests[i].expected_acceptance_profile), requests[i].client_id, i)
        for i in kept
        if requests[i].gamma > 0
    )
    if not 0 < over <= len(last):
        return None
    dropped = {i for _, _, i in last[:over]}
    shorter = [(requests[i], requests[i].gamma - (i in dropped)) for i in sorted(kept)]

    def tokens_per_ms(batch: Sequence[tuple[Any, int]]) -> float:
        if not batch:
            return 0.0
        tokens = math.fsum(math.prod(req.expected_acceptance_profile[:d]) for req, g in batch for d in range(g + 1))
        return tokens / profile.batch_ms(len(batch), sum(g + 1 for _, g in batch))

    return shorter if tokens_per_ms(shorter) >= tokens_per_ms([(req, req.gamma) for req in present]) else None


class LagRuleState:
    """Stateful verbatim R4 lag rule controller shared between OnlineController
    and VerificationQueue / VerificationBatcher."""

    def __init__(
        self,
        client_ids: Sequence[int],
        theta: float,
        gmax: int,
        budget: int,
        bmax: int,
        client_draft_profiles: dict[int, tuple[float, float]],
        join_at: dict[int, float] | None = None,
        leave_at: dict[int, float] | None = None,
        n_i_timing_mode: str = N_I_TIMING_MODE_VIRTUAL_CLOCK,
        hold_back_mode: str = "deployed",
        aging_only: bool = False,
        target_rate_x: float | None = None,
        surplus_cap: float | None = None,
        stall_repair: bool = False,
        depth_form: DepthForm | None = None,
        first_requests: bool | str = False,
        price_profile: PriceProfile | None = None,
        shared_acceptance: bool = False,
        shorten_to_fit: bool = False,
        adaptive_t_out: bool = False,
    ) -> None:
        if hold_back_mode not in VALID_HOLD_BACK_MODES:
            raise ValueError(
                f"hold_back_mode must be one of {', '.join(VALID_HOLD_BACK_MODES)}, got {hold_back_mode!r}"
            )
        if aging_only:
            if (
                target_rate_x is None
                or isinstance(target_rate_x, bool)
                or not isinstance(target_rate_x, (int, float))
                or not math.isfinite(float(target_rate_x))
                or float(target_rate_x) < 0.0
            ):
                raise ValueError(
                    f"aging_only=True requires a finite target_rate_x >= 0, got {target_rate_x!r}"
                )
        if surplus_cap is not None:
            if (
                isinstance(surplus_cap, bool)
                or not isinstance(surplus_cap, (int, float))
                or not math.isfinite(float(surplus_cap))
                or float(surplus_cap) <= 0.0
            ):
                raise ValueError(f"surplus_cap must be a finite number > 0 or None, got {surplus_cap!r}")
        self.theta = float(theta)
        self.b = float(theta)  # R4: b = theta, no online regression
        self.gmax = int(gmax)
        self.budget = int(budget)
        self.bmax = int(bmax)
        self.k0 = capacity_floor_k0(self.budget, self.bmax, self.gmax)
        self.n_i_timing_mode = str(n_i_timing_mode)
        self.hold_back_mode = str(hold_back_mode)
        self.aging_only = bool(aging_only)
        self.target_rate_x = None if target_rate_x is None else float(target_rate_x)
        self.surplus_cap: float | None = None if surplus_cap is None else float(surplus_cap)
        self.stall_repair = bool(stall_repair)
        self.depth_form = depth_form
        if not isinstance(first_requests, bool) and first_requests != FIRST_REQUESTS_ORDER_ONLY:
            raise ValueError(f"first_requests must be True, False or {FIRST_REQUESTS_ORDER_ONLY!r}, got {first_requests!r}")
        self.first_requests = first_requests
        self.price_profile = price_profile
        self.shared_acceptance = bool(shared_acceptance)
        self.shared_acceptance_decisions = 0
        if shorten_to_fit and price_profile is None:
            raise ValueError("shorten_to_fit needs a price_profile")
        self.shorten_to_fit = bool(shorten_to_fit)
        self.adaptive_t_out = bool(adaptive_t_out)
        self.shortened_batches = 0
        self.dropped_tokens = 0
        self.client_draft_profiles = {
            int(cid): (float(prof[0]), float(prof[1]))
            for cid, prof in client_draft_profiles.items()
        }
        self.join_at = {int(c): float(t) for c, t in (join_at or {}).items()}
        self.leave_at = {int(c): float(t) for c, t in (leave_at or {}).items()}

        all_ids = [int(c) for c in client_ids]
        self.active: set[int] = {c for c in all_ids if c not in self.join_at}
        self.present: set[int] = set(self.active)
        self.in_flight: dict[int, bool] = {c: (c not in self.join_at) for c in all_ids}
        self.S: dict[int, float] = {c: 0.0 for c in self.active}
        # Running mean of tokens per round of the active clients that have a counted round.
        self.y: dict[int, float] = {}
        # Clients that joined and have no receipt since. Clients of the start did not join.
        self.new_clients: set[int] = set()
        # Clients in a round that first_requests started without a draft: it does not enter y.
        self._round_without_draft: set[int] = set()
        self.n_i: dict[int, float | None] = {c: None for c in all_ids}
        self.last_receipt_time: dict[int, float] = {c: 0.0 for c in all_ids}
        self.idle_since: dict[int, float | None] = {c: None for c in all_ids}

        self.tbar: float | None = None
        self.pbar: float | None = None
        self.kbar: float | None = None
        # How much slower the verifier is than price_profile, and the sums behind it: over all
        # batches so far in which no question starts (quiet), their number, their time, and the
        # part of their time that grows with requests and positions by the profile.
        self.price_ratio = 1.0
        self.quiet_batches = 0
        self.quiet_ms = 0.0
        self.quiet_work = 0.0
        self._seen_batch_ids: set[int] = set()
        self._state_version: int = 0
        self.recent: list[tuple[float, int, float]] = []
        self.skipped: dict[int, int] = {}

        # Diagnostics
        self.hold_yes = 0
        self.hold_no = 0
        self.guard_batches = 0
        self.guard_overdue_placed = 0
        self.max_skipped = 0
        self.surplus_cap_clamp_count = 0
        self.surplus_cap_clipped_tokens = 0.0
        self.expired_events: list[list[float]] = []
        # [client, batch start, last receipt] of every removal by stall_repair
        self.stall_removed_events: list[list[float]] = []
        # [client, batch start] of every request placed by first_requests
        self.first_request_events: list[list[float]] = []
        self.warnings: list[str] = []

    def startup_info(self) -> dict[str, Any]:
        info = {
            "lag_rule": True,
            "theta": self.theta,
            "b": self.b,
            "K0": self.k0,
            "n_i_timing_mode": self.n_i_timing_mode,
            "g_max": self.gmax,
            "G": self.budget,
            "B_max": self.bmax,
            "V": V_CONST,
            "w_z": W_Z_CONST,
            "V_s": V_S_CONST,
            "W": W_CONST,
            "m_guard_cw": C_W,
            "rate_window_ms": RATE_WINDOW_MS,
            "t_out_ms": T_OUT_MS,
            "adaptive_t_out": self.adaptive_t_out,
            "hold_back_mode": self.hold_back_mode,
            "aging_only": self.aging_only,
            "target_rate_x": self.target_rate_x,
            "surplus_cap": self.surplus_cap,
        }
        if self.stall_repair:
            info["stall_repair"] = True
        if self.depth_form is not None:
            info["depth_form"] = {
                "reaction": self.depth_form.reaction,
                "half_round": self.depth_form.half_round,
            }
        if self.first_requests:
            info["first_requests"] = self.first_requests
        if self.shared_acceptance:
            info["shared_acceptance"] = True
        if self.shorten_to_fit:
            info["shorten_to_fit"] = True
        if self.price_profile is not None:
            info["price_profile"] = {
                "fixed_ms": self.price_profile.fixed_ms,
                "per_request_ms": self.price_profile.per_request_ms,
                "per_position_ms": self.price_profile.per_position_ms,
            }
            info["price_ratio"] = self.price_ratio
            info["quiet_batches"] = self.quiet_batches
        return info

    def _apply_surplus_cap(
        self,
        active: set[int] | None = None,
        sig: dict[int, float] | None = None,
    ) -> None:
        if self.surplus_cap is None:
            return
        act = self.active if active is None else active
        s_map = self.S if sig is None else sig
        if not act:
            return
        hi = self.mean_S(act, s_map) + self.surplus_cap
        record_diag = sig is None
        for c in act:
            if s_map[c] > hi:
                if record_diag:
                    self.surplus_cap_clamp_count += 1
                    self.surplus_cap_clipped_tokens += float(s_map[c] - hi)
                s_map[c] = hi

    def mean_S(self, active: set[int] | None = None, sig: dict[int, float] | None = None) -> float:
        act = self.active if active is None else active
        s_map = self.S if sig is None else sig
        if not act:
            return 0.0
        return math.fsum(s_map[c] for c in sorted(act)) / len(act)

    def effective_t_out_ms(self) -> float:
        """Idle/stall eviction threshold (ms). When adaptive_t_out is True,
        scales above T_OUT_MS as max(T_OUT_MS, 4 * tbar + 2 * max_client_own_ms)
        so live clients under heavy batch congestion are never falsely evicted."""
        if not self.adaptive_t_out:
            return T_OUT_MS
        tbar = float(self.tbar) if self.tbar is not None else 0.0
        max_own = 0.0
        for c in self.active:
            f_i, tau_i = self.client_draft_profiles.get(c, (0.0, 0.0))
            n_i_val = float(self.n_i[c]) if self.n_i.get(c) is not None else 0.0
            own_i = n_i_val + f_i + self.gmax * tau_i
            if own_i > max_own:
                max_own = own_i
        return max(T_OUT_MS, 4.0 * tbar + 2.0 * max_own)

    def _find_expired(self, now: float) -> list[int]:
        t_out = self.effective_t_out_ms()
        expired: list[int] = []
        for c in sorted(self.active):
            if not self.in_flight.get(c, False):
                idle_t = self.idle_since.get(c)
                if idle_t is not None and float(now) - float(idle_t) >= t_out:
                    expired.append(c)
        return expired

    def _find_stalled(self, eligible: Sequence[Any], now: float, expired: Sequence[int]) -> list[int]:
        """controller.stall_repair: active clients, not already in `expired`, of
        which the server holds no request at time now and whose last receipt is
        at least effective_t_out_ms() old. `eligible` holds the requests that have arrived
        by now, so time that a request waits at the server never counts."""
        if not self.stall_repair:
            return []
        t_out = self.effective_t_out_ms()
        at_server = {int(req.client_id) for req in eligible}
        return [
            c
            for c in sorted(self.active - at_server - set(expired))
            if float(now) - self.last_receipt_time[c] >= t_out
        ]

    def expire_idle(self, now: float) -> list[int]:
        """R4: remove c in A with no request in flight and now - idle_since[c] >= 2000.0 ms.

        Dropping S_c from A shifts every remaining client's lag L_j = mean_S - S_j
        by L_c / (|A| - 1) whenever |A| > 1. Clears present[c] (R014) so a
        returning client is re-admitted at the current active mean. When
        surplus_cap is configured, caps each active S[c] at mean_S + surplus_cap.
        """
        expired = self._find_expired(now)
        for c in expired:
            self.active.discard(c)
            self.S.pop(c, None)
            self.y.pop(c, None)
            self.present.discard(c)
            self.expired_events.append([c, float(now)])
        self._apply_surplus_cap()
        return expired

    def admit_joiners(self, queue: Sequence[Any], now: float) -> list[int]:
        """R4 batch step 1: admit joiners whose first request is waiting with
        arrival_time <= now, in ascending arrival_time order, tie-break smaller client ID."""
        joiners = sorted(
            (
                (float(req.arrival_time), int(req.client_id))
                for req in queue
                if int(req.client_id) not in self.present and float(req.arrival_time) <= float(now)
            ),
            key=lambda item: (item[0], item[1]),
        )
        admitted: list[int] = []
        for _t_arr, c in joiners:
            if c in self.present:
                continue
            self.S[c] = self.mean_S()
            self.y.pop(c, None)
            self.n_i[c] = None
            self.idle_since[c] = None
            self.present.add(c)
            self.in_flight[c] = True
            self.active.add(c)
            admitted.append(c)
        return admitted

    def choose_depth(
        self,
        client_id: int,
        now: float,
        profile_up: Sequence[float],
        fill: float | None,
        q_s: float,
        gamma_choices: Sequence[int] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """R4 depth selection for client_id at time now (returns pre-truncation depth)."""
        c = int(client_id)
        self.expire_idle(now)
        self.idle_since[c] = None
        self.in_flight[c] = True

        n_act = len(self.active)
        y_i: float | None = None
        if c not in self.active or n_act == 0:
            lag_i = 0.0
        else:
            lag_i = self.mean_S() - self.S[c]
            y_i = self.y.get(c)

        d = damp_of(fill)
        form = DepthForm() if self.depth_form is None else self.depth_form
        k = form.factor(d, y_i)
        reading = lag_i + y_i / 2.0 if form.half_round and y_i is not None else lag_i
        # The sign of z, and not of lag_i, decides below whether the client leads.
        z = W_Z_CONST * k * reading
        g1, _ = score_depth(
            profile_up, self.gmax, z, q_s, self.theta, max(1, n_act), gamma_choices=gamma_choices,
            cost_ratio=self.price_ratio,
        )
        g0: int | None = None
        evaluated = False
        if z >= 0.0:
            g = g1
        else:
            g0, _ = score_depth(
                profile_up, self.gmax, 0.0, q_s, self.theta, max(1, n_act), gamma_choices=gamma_choices,
                cost_ratio=self.price_ratio,
            )
            if self.hold_back_mode == "deployed":
                f_i, tau_i = self.client_draft_profiles.get(c, (0.0, 0.0))
                g, evaluated = hold_switch_choose(
                    g1, g0, self.tbar, self.pbar, self.kbar,
                    self.n_i.get(c), self.price_ratio * self.theta, f_i, tau_i,
                )
                if evaluated:
                    if g < g0:
                        self.hold_yes += 1
                    else:
                        self.hold_no += 1
            elif self.hold_back_mode == "always":
                g = g1
                if g1 < g0:
                    evaluated = True
                    self.hold_yes += 1
            else:  # "never"
                if g1 < g0:
                    g = g0
                    evaluated = True
                    self.hold_no += 1
                else:
                    g = g1
        if self.first_requests is True and c not in self.active:
            g = 0
            self._round_without_draft.add(c)

        fill_used = 1.0 if fill is None else float(fill)
        pi_i = 1.0
        for a in profile_up[: self.gmax]:
            pi_i *= max(0.0, min(1.0, float(a)))
        terms: dict[str, Any] = {
            "lag_pre_trunc_depth": int(g),
            "lag_active_set_size": int(n_act),
            "lag_hold_evaluated": bool(evaluated),
            "lag_hold_applied": bool(evaluated and g0 is not None and g < g0),
            "lag_hold_chosen_g": int(g) if evaluated else None,
            "lag_g1": int(g1),
            "lag_g0": int(g0) if g0 is not None else None,
            "lag_z": float(z),
            "lag_L_i": float(lag_i),
            "lag_d": float(d),
            "lag_n_i": self.n_i.get(c),
            "lag_fill": fill_used,
            "lag_Pi_i": float(pi_i),
            "lag_decision_time_ms": float(now),
        }
        if self.depth_form is not None:
            terms["lag_y"] = y_i
            terms["lag_term"] = float(k * reading)
            terms["lag_form_reaction"] = str(form.reaction)
            terms["lag_form_half_round"] = form.half_round
        if self.price_profile is not None:
            terms["lag_price_ratio"] = float(self.price_ratio)
        return int(g), terms

    def plan_batch(
        self,
        eligible: Sequence[Any],
        now: float,
        budget: int,
        bmax: int,
        knapsack_fn: Callable[[list[Any], int, int, Callable[[Any], float]], list[Any]],
    ) -> LagBatchPlan:
        """Pure (side-effect-free) R4 batch formation steps 1 to 5.

        Separated from commit_batch so VerificationBatcher._loop's speculative
        re-pop never double-increments skipped_batches or mutates state twice
        for the same batch.
        """
        expired = self._find_expired(now)
        stalled = self._find_stalled(eligible, now, expired)
        expired += stalled
        sim_active = set(self.active) - set(expired)
        sim_present = set(self.present) - set(expired)
        sim_S = {c: v for c, v in self.S.items() if c in sim_active}
        self._apply_surplus_cap(sim_active, sim_S)

        joiners = sorted(
            (
                (float(req.arrival_time), int(req.client_id))
                for req in eligible
                if int(req.client_id) not in sim_present and float(req.arrival_time) <= float(now)
            ),
            key=lambda item: (item[0], item[1]),
        )
        admitted: list[tuple[int, float]] = []
        for _t_arr, c in joiners:
            if c in sim_present:
                continue
            lifted_s = self.mean_S(sim_active, sim_S)
            sim_S[c] = lifted_s
            sim_present.add(c)
            sim_active.add(c)
            admitted.append((c, lifted_s))

        mhat, pruned_recent = compute_mhat(self.recent, sim_active, now)
        if not eligible:
            return LagBatchPlan(
                now=float(now),
                expired_ids=tuple(expired),
                admitted_ids=tuple(admitted),
                pruned_recent=pruned_recent,
                mhat=mhat,
                selected=(),
                overdue_placed=0,
                had_overdue=False,
                warnings=(),
                state_version=self._state_version,
                stalled_ids=tuple(stalled),
            )

        new_clients: set[int] = set()
        if self.first_requests:
            new_clients = (self.new_clients - set(expired)) | {c for c, _ in admitted}
        first_ids: list[int] = []
        aging_rate = float(self.target_rate_x) if self.aging_only and self.target_rate_x is not None else mhat
        local_warnings: list[str] = []
        selected, od_placed, had_od = select_batch_core(
            eligible,
            now,
            budget,
            bmax,
            self.gmax,
            sim_active,
            sim_S,
            self.skipped,
            aging_rate,
            knapsack_fn,
            warn_list=local_warnings,
            new_clients=new_clients,
            first_list=first_ids,
        )
        # The batch of the present rule is complete here. What follows only changes a finished batch.
        verified_tokens: tuple[int, ...] | None = None
        if self.shorten_to_fit:
            shorter = shorten_to_fit(
                eligible,
                batch_weights(eligible, now, sim_active, sim_S, aging_rate),
                selected,
                budget,
                bmax,
                self.price_profile,
                overdue=had_od,
                first=any(int(req.client_id) in new_clients for req in eligible),
            )
            if shorter is not None:
                selected = [req for req, _ in shorter]
                verified_tokens = tuple(tokens for _, tokens in shorter)
        return LagBatchPlan(
            now=float(now),
            expired_ids=tuple(expired),
            admitted_ids=tuple(admitted),
            pruned_recent=pruned_recent,
            mhat=mhat,
            selected=tuple(selected),
            overdue_placed=od_placed,
            had_overdue=had_od,
            warnings=tuple(local_warnings),
            state_version=self._state_version,
            stalled_ids=tuple(stalled),
            first_ids=tuple(first_ids),
            verified_tokens=verified_tokens,
        )

    def commit_batch(
        self,
        plan: LagBatchPlan,
        eligible: Sequence[Any],
        actual_selected: Sequence[Any],
    ) -> dict[str, Any]:
        """Commit a planned batch once (right before timed verification), with the drafts still whole."""
        assert plan.state_version == self._state_version, (
            f"stale LagBatchPlan: plan.state_version={plan.state_version} "
            f"!= state._state_version={self._state_version}"
        )
        for c in plan.expired_ids:
            if c in self.active:
                self.active.discard(c)
                self.S.pop(c, None)
                self.y.pop(c, None)
                self.new_clients.discard(c)
                self.present.discard(c)
                self.expired_events.append([c, plan.now])
        for c in plan.stalled_ids:
            self.stall_removed_events.append([c, plan.now, self.last_receipt_time[c]])
        self._apply_surplus_cap()
        for c, lifted_s in plan.admitted_ids:
            if c not in self.present:
                self.S[c] = lifted_s
                self.y.pop(c, None)
                self.new_clients.add(c)
                self.n_i[c] = None
                self.idle_since[c] = None
                self.present.add(c)
                self.in_flight[c] = True
                self.active.add(c)

        self.first_request_events.extend([c, plan.now] for c in plan.first_ids)
        self.recent = list(plan.pruned_recent)
        if plan.warnings:
            self.warnings.extend(plan.warnings)
        if plan.had_overdue:
            self.guard_batches += 1
            self.guard_overdue_placed += plan.overdue_placed

        for req in eligible:
            rid = id(req)
            if rid not in self.skipped:
                self.skipped[rid] = 0

        selected_ids = {id(req) for req in actual_selected}
        selected_skipped: dict[int, int] = {}
        for req in eligible:
            rid = id(req)
            if rid in selected_ids:
                selected_skipped[int(req.client_id)] = int(self.skipped.pop(rid, 0))
            else:
                new_cnt = self.skipped[rid] + 1
                self.skipped[rid] = new_cnt
                if new_cnt > self.max_skipped:
                    self.max_skipped = new_cnt

        # Of each client in the batch: drafted tokens that are not verified. None without controller.lag_rule_shorten_to_fit.
        dropped: dict[int, int] | None = None
        if self.shorten_to_fit:
            dropped = {int(req.client_id): 0 for req in actual_selected}
            if plan.verified_tokens is not None:
                dropped = {
                    int(req.client_id): req.gamma - tokens for req, tokens in zip(plan.selected, plan.verified_tokens)
                }
                self.shortened_batches += 1
                self.dropped_tokens += sum(dropped.values())

        self._state_version += 1
        return {
            "guard_fired": bool(plan.had_overdue),
            "overdue_placed": int(plan.overdue_placed),
            "active_set_size": int(len(self.active)),
            "selected_skipped": selected_skipped,
            "dropped": dropped,
        }

    def select_batch(
        self,
        eligible: Sequence[Any],
        now: float,
        budget: int,
        bmax: int,
        knapsack_fn: Callable[[list[Any], int, int, Callable[[Any], float]], list[Any]],
    ) -> tuple[list[Any], dict[str, Any]]:
        """Plan and immediately commit one batch (convenience wrapper)."""
        plan = self.plan_batch(eligible, now, budget, bmax, knapsack_fn)
        diag = self.commit_batch(plan, eligible, plan.selected)
        return list(plan.selected), diag

    def on_batch_end(
        self,
        batch_id: int,
        k: int,
        positions: int,
        start_ms: float,
        end_ms: float,
        new_questions: int = 0,
    ) -> tuple[float | None, float | None, float | None]:
        """R4: update Tbar, Pbar, kbar (initialized to batch 1, then EMA 0.05).

        With a price profile and no question that starts in the batch (new_questions
        0), also update price_ratio. A start is left out because the time to read
        its prompt is not a price of positions.
        """
        if batch_id in self._seen_batch_ids:
            return self.tbar, self.pbar, self.kbar
        self._seen_batch_ids.add(int(batch_id))
        t_ms = float(end_ms) - float(start_ms)
        if self.tbar is None:
            self.tbar = t_ms
            self.pbar = float(positions)
            self.kbar = float(k)
        else:
            self.tbar = (1.0 - BATCH_EMA_W) * self.tbar + BATCH_EMA_W * t_ms
            self.pbar = (1.0 - BATCH_EMA_W) * self.pbar + BATCH_EMA_W * float(positions)
            self.kbar = (1.0 - BATCH_EMA_W) * self.kbar + BATCH_EMA_W * float(k)
        if self.price_profile is not None and new_questions == 0:
            profile = self.price_profile
            self.quiet_batches += 1
            self.quiet_ms += t_ms
            self.quiet_work += profile.per_request_ms * k + profile.per_position_ms * positions
            self.price_ratio = max(0.0, self.quiet_ms / self.quiet_batches - profile.fixed_ms) / (
                self.quiet_work / self.quiet_batches
            )
        self._state_version += 1
        return self.tbar, self.pbar, self.kbar

    def on_receipt(
        self,
        client_id: int,
        n_tok: int | float,
        rec_t: float,
        arrival_ms: float,
        uplink_ms: float,
    ) -> float:
        """R4: update S_i, last_receipt_time, recent, n_i, and mark idle until next send."""
        c = int(client_id)
        self.in_flight[c] = False
        self.idle_since[c] = float(rec_t)
        self.last_receipt_time[c] = float(rec_t)
        self.new_clients.discard(c)
        counts_in_y = c not in self._round_without_draft
        self._round_without_draft.discard(c)
        if c in self.S:
            self.S[c] += float(n_tok)
            if counts_in_y:
                y = self.y.get(c)
                self.y[c] = float(n_tok) if y is None else (1.0 - Y_EMA_W) * y + Y_EMA_W * float(n_tok)
        self.recent.append((float(rec_t), c, float(n_tok)))
        # Exact R4 virtual-clock formula (see module docstring for distributed note).
        obs_n = float(rec_t) - float(arrival_ms) + float(uplink_ms)
        prev = self.n_i.get(c)
        if prev is None:
            self.n_i[c] = obs_n
        else:
            self.n_i[c] = (1.0 - NI_EMA_W) * prev + NI_EMA_W * obs_n
        self._state_version += 1
        return obs_n

    def stays(self, client_id: int, rec_t: float) -> bool:
        """R4 leave: stop sending on first rec_t >= t_leave; remain in A until expire_idle."""
        c = int(client_id)
        if float(rec_t) >= self.leave_at.get(c, float("inf")):
            self.in_flight[c] = False
            self.idle_since[c] = float(rec_t)
            return False
        self.idle_since[c] = None
        self.in_flight[c] = True
        return True

    def summary(self) -> dict[str, Any]:
        info = {
            **self.startup_info(),
            "hold_yes": self.hold_yes,
            "hold_no": self.hold_no,
            "guard_batches": self.guard_batches,
            "guard_overdue_placed": self.guard_overdue_placed,
            "max_skipped": self.max_skipped,
            "surplus_cap_clamp_count": self.surplus_cap_clamp_count,
            "surplus_cap_clipped_tokens": self.surplus_cap_clipped_tokens,
            "expired_events": list(self.expired_events),
            "warnings": list(self.warnings),
            "final_active_set_size": len(self.active),
        }
        if self.stall_repair:
            # These removals are in expired_events too, which holds every
            # removal at a batch start. Never add the two lists: each of these
            # removals would count twice.
            info["stall_removed_events"] = list(self.stall_removed_events)
        if self.first_requests:
            info["first_request_events"] = list(self.first_request_events)
        if self.shared_acceptance:
            info["shared_acceptance_decisions"] = self.shared_acceptance_decisions
        if self.shorten_to_fit:
            info["shortened_batches"] = self.shortened_batches
            info["dropped_tokens"] = self.dropped_tokens
        return info


class BetaFairRAState(LagRuleState):
    """Rate-agnostic beta-fairness controller sharing LagRuleState's 10 s sliding
    window, active set, joiner admission, verifier queue, overdue guard, and
    knapsack solver.

    Depth score (no hold-back gate):
        z_i = scale * d(fill) * (inv_r[i] - mean_{j in A} inv_r[j])
    Batch score (after overdue guard):
        A_r = inv_r[j] * (1.0 + alpha_age * w_r)
        v_r = (V_s + scale * (A_r - A_min)) * phi_bar_r
    """

    def __init__(
        self,
        client_ids: Sequence[int],
        theta: float,
        gmax: int,
        budget: int,
        bmax: int,
        client_draft_profiles: dict[int, tuple[float, float]],
        beta: float = BETA_FAIR_DEFAULT_BETA,
        eps: float = BETA_FAIR_DEFAULT_EPS,
        scale: float = BETA_FAIR_DEFAULT_SCALE,
        alpha_age: float = BETA_FAIR_DEFAULT_ALPHA_AGE,
        rate_window_ms: float = RATE_WINDOW_MS,
        join_warmup_ms: float = 0.0,
        join_at: dict[int, float] | None = None,
        leave_at: dict[int, float] | None = None,
        n_i_timing_mode: str = N_I_TIMING_MODE_VIRTUAL_CLOCK,
        stall_repair: bool = False,
    ) -> None:
        if (
            isinstance(rate_window_ms, bool)
            or not isinstance(rate_window_ms, (int, float))
            or not math.isfinite(float(rate_window_ms))
            or float(rate_window_ms) <= 0.0
        ):
            raise ValueError(f"rate_window_ms must be a finite number > 0, got {rate_window_ms!r}")
        if (
            isinstance(join_warmup_ms, bool)
            or not isinstance(join_warmup_ms, (int, float))
            or not math.isfinite(float(join_warmup_ms))
            or float(join_warmup_ms) < 0.0
        ):
            raise ValueError(f"join_warmup_ms must be a finite number >= 0, got {join_warmup_ms!r}")
        super().__init__(
            client_ids=client_ids,
            theta=theta,
            gmax=gmax,
            budget=budget,
            bmax=bmax,
            client_draft_profiles=client_draft_profiles,
            join_at=join_at,
            leave_at=leave_at,
            n_i_timing_mode=n_i_timing_mode,
            stall_repair=stall_repair,
        )
        self.beta = float(beta)
        self.eps = float(eps)
        self.scale_beta = float(scale)
        self.alpha_age = float(alpha_age)
        self.rate_window_ms = float(rate_window_ms)
        self.join_warmup_ms = float(join_warmup_ms)
        self.join_time: dict[int, float] = {}

    def startup_info(self) -> dict[str, Any]:
        info = super().startup_info()
        info.update(
            {
                "lag_rule": False,
                "beta_fair_ra": True,
                "controller_mode": "beta1_ra",
                "beta": self.beta,
                "eps": self.eps,
                "scale": self.scale_beta,
                "alpha_age": self.alpha_age,
                "rate_window_ms": self.rate_window_ms,
                "join_warmup_ms": self.join_warmup_ms,
            }
        )
        return info

    def expire_idle(self, now: float) -> list[int]:
        expired = super().expire_idle(now)
        for c in expired:
            self.join_time.pop(c, None)
        return expired

    def admit_joiners(self, queue: Sequence[Any], now: float) -> list[int]:
        admitted = super().admit_joiners(queue, now)
        for c in admitted:
            self.join_time[c] = float(now)
        return admitted

    def commit_batch(
        self,
        plan: LagBatchPlan,
        eligible: Sequence[Any],
        actual_selected: Sequence[Any],
    ) -> dict[str, Any]:
        before_present = set(self.present)
        diag = super().commit_batch(plan, eligible, actual_selected)
        for c in plan.expired_ids:
            self.join_time.pop(c, None)
        for c, _lifted_s in plan.admitted_ids:
            if c not in before_present and c in self.present:
                self.join_time[c] = float(plan.now)
        return diag

    def choose_depth(
        self,
        client_id: int,
        now: float,
        profile_up: Sequence[float],
        fill: float | None,
        q_s: float,
        gamma_choices: Sequence[int] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Direct no-target beta-fair depth selection (no hold-back gate)."""
        c = int(client_id)
        self.expire_idle(now)
        self.idle_since[c] = None
        self.in_flight[c] = True

        n_act = len(self.active)
        d = damp_of(fill)
        if c not in self.active or n_act == 0:
            inv_diff = 0.0
            z = 0.0
        else:
            inv_r, pruned_recent = compute_client_inv_rates(
                self.recent,
                self.active,
                now,
                self.beta,
                self.eps,
                rate_window_ms=self.rate_window_ms,
                join_times=self.join_time,
                join_warmup_ms=self.join_warmup_ms,
            )
            self.recent = pruned_recent
            mean_inv = math.fsum(inv_r[cid] for cid in sorted(inv_r)) / len(inv_r)
            inv_diff = inv_r[c] - mean_inv
            z = self.scale_beta * d * inv_diff

        g, _ = score_depth(
            profile_up, self.gmax, z, q_s, self.theta, max(1, n_act), gamma_choices=gamma_choices
        )
        fill_used = 1.0 if fill is None else float(fill)
        pi_i = 1.0
        for a in profile_up[: self.gmax]:
            pi_i *= max(0.0, min(1.0, float(a)))
        terms: dict[str, Any] = {
            "lag_pre_trunc_depth": int(g),
            "lag_active_set_size": int(n_act),
            "lag_hold_evaluated": False,
            "lag_hold_applied": False,
            "lag_hold_chosen_g": None,
            "lag_g1": int(g),
            "lag_g0": None,
            "lag_z": float(z),
            "lag_L_i": float(inv_diff),
            "lag_d": float(d),
            "lag_n_i": self.n_i.get(c),
            "lag_fill": fill_used,
            "lag_Pi_i": float(pi_i),
            "lag_decision_time_ms": float(now),
        }
        return int(g), terms

    def plan_batch(
        self,
        eligible: Sequence[Any],
        now: float,
        budget: int,
        bmax: int,
        knapsack_fn: Callable[[list[Any], int, int, Callable[[Any], float]], list[Any]],
    ) -> LagBatchPlan:
        """Side-effect-free beta-fair batch selection with overdue guard."""
        expired = self._find_expired(now)
        stalled = self._find_stalled(eligible, now, expired)
        expired += stalled
        sim_active = set(self.active) - set(expired)
        sim_present = set(self.present) - set(expired)
        sim_S = {c: v for c, v in self.S.items() if c in sim_active}
        self._apply_surplus_cap(sim_active, sim_S)

        joiners = sorted(
            (
                (float(req.arrival_time), int(req.client_id))
                for req in eligible
                if int(req.client_id) not in sim_present and float(req.arrival_time) <= float(now)
            ),
            key=lambda item: (item[0], item[1]),
        )
        admitted: list[tuple[int, float]] = []
        sim_join_time = {c: t for c, t in self.join_time.items() if c in sim_active}
        for _t_arr, c in joiners:
            if c in sim_present:
                continue
            lifted_s = self.mean_S(sim_active, sim_S)
            sim_S[c] = lifted_s
            sim_present.add(c)
            sim_active.add(c)
            sim_join_time[c] = float(now)
            admitted.append((c, lifted_s))

        inv_r, pruned_recent = compute_client_inv_rates(
            self.recent,
            sim_active,
            now,
            self.beta,
            self.eps,
            rate_window_ms=self.rate_window_ms,
            join_times=sim_join_time,
            join_warmup_ms=self.join_warmup_ms,
        )
        if not eligible:
            return LagBatchPlan(
                now=float(now),
                expired_ids=tuple(expired),
                admitted_ids=tuple(admitted),
                pruned_recent=pruned_recent,
                mhat=0.0,
                selected=(),
                overdue_placed=0,
                had_overdue=False,
                warnings=(),
                state_version=self._state_version,
                stalled_ids=tuple(stalled),
            )

        k0 = capacity_floor_k0(budget, bmax, self.gmax)
        batch_limit = int(C_W) * math.ceil(max(1, len(sim_active)) / k0)
        costs = [int(req.verifier_token_cost) for req in eligible]
        overdue = [i for i, req in enumerate(eligible) if self.skipped.get(id(req), 0) >= batch_limit]
        had_od = bool(overdue)

        overdue.sort(
            key=lambda i: (-(float(now) - float(eligible[i].arrival_time)), int(eligible[i].client_id))
        )
        rem_g = int(budget)
        rem_b = int(bmax)
        selected_idx: list[int] = []
        selected_set: set[int] = set()
        for i in overdue:
            if costs[i] <= rem_g and rem_b >= 1:
                selected_idx.append(i)
                selected_set.add(i)
                rem_g -= costs[i]
                rem_b -= 1
            else:
                break
        od_placed = len(selected_idx)

        rest = [i for i in range(len(eligible)) if i not in selected_set]
        if rest and rem_b >= 1 and rem_g >= 1:
            default_inv = 1.0 / (self.eps ** self.beta)
            rest_aged: dict[int, float] = {}
            for i in rest:
                req = eligible[i]
                cid = int(req.client_id)
                w_r = max(0.0, float(now) - float(req.arrival_time)) / 1000.0
                ir = inv_r.get(cid, default_inv)
                rest_aged[i] = ir * (1.0 + self.alpha_age * w_r)
            a_min = min(rest_aged.values())
            rest_sorted = sorted(rest, key=lambda i: int(eligible[i].client_id))
            rest_reqs = [eligible[i] for i in rest_sorted]
            val_by_req_id = {
                id(eligible[i]): (V_S_CONST + self.scale_beta * (rest_aged[i] - a_min))
                * float(eligible[i].expected_useful_tokens)
                for i in rest_sorted
            }
            chosen_rest = knapsack_fn(rest_reqs, rem_b, rem_g, lambda req: val_by_req_id[id(req)])
            chosen_rest_ids = {id(req) for req in chosen_rest}
            for i in rest_sorted:
                if id(eligible[i]) in chosen_rest_ids:
                    selected_idx.append(i)

        selected_idx.sort()
        return LagBatchPlan(
            now=float(now),
            expired_ids=tuple(expired),
            admitted_ids=tuple(admitted),
            pruned_recent=pruned_recent,
            mhat=0.0,
            selected=tuple(eligible[i] for i in selected_idx),
            overdue_placed=od_placed,
            had_overdue=had_od,
            warnings=(),
            state_version=self._state_version,
            stalled_ids=tuple(stalled),
        )
