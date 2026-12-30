from __future__ import annotations

import asyncio
import random
from bisect import bisect_right, insort
from dataclasses import dataclass, field, replace
from math import inf, isfinite

from .expectations import expected_useful_tokens, expected_useful_tokens_from_profile
from .models import DraftResult, VerificationResult


def wisp_expected_tokens(acceptance_rate: float, gamma: int) -> float:
    """Expected accepted tokens of one round, acceptance x depth (WISP Eq. 6),
    with the acceptance cut to 0 to 1. The acceptance is accepted over drafted
    tokens. The token that the verifier adds to a round is not counted, except in
    a round of depth 0, which returns only that token and counts 1."""
    if gamma <= 0:
        return 1.0
    return max(0.0, min(1.0, float(acceptance_rate))) * gamma


@dataclass(frozen=True)
class WispSettings:
    """Settings of scheduler="wisp" (verification_batching.wisp_*)."""

    service_ms: float                           # time of a full batch, used by the latest start time
    batch_time_ms: tuple[float, float, float]   # (c0, cB, cP): batch time = c0 + cB * requests + cP * positions
    stop: bool                                  # end the batch at the first infeasible request (WISP Algorithm 1)

    def estimate_ms(self, requests: int, positions: int) -> float:
        fixed, per_request, per_position = self.batch_time_ms
        return fixed + per_request * requests + per_position * positions

    @classmethod
    def from_config(cls, batching: dict) -> "WispSettings | None":
        """Settings of a run, or None for another scheduler. Every key is required
        with the wisp scheduler, and none may be set without it, so that no run
        uses a default or an ignored value unnoticed."""
        prefix = "verification_batching"
        keys = ("wisp_service_ms", "wisp_batch_time_ms", "wisp_stop")
        if str(batching.get("scheduler", "fcfs")).lower() != "wisp":
            for key in keys:
                if key in batching:
                    raise ValueError(f"{prefix}.{key} is set, but the scheduler is not wisp")
            return None
        for key in keys:
            if key not in batching:
                raise ValueError(f"{prefix}.{key} is required with scheduler wisp")

        def number(value) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)

        service, times, stop = (batching[key] for key in keys)
        if not number(service) or service <= 0:
            raise ValueError(f"{prefix}.wisp_service_ms must be a positive number, got {service!r}")
        if not isinstance(times, (list, tuple)) or len(times) != 3 or not all(number(t) and t >= 0 for t in times):
            raise ValueError(f"{prefix}.wisp_batch_time_ms must be three numbers >= 0, got {times!r}")
        if not isinstance(stop, bool):
            raise ValueError(f"{prefix}.wisp_stop must be true or false, got {stop!r}")
        if str(batching.get("dispatch_mode", "window")).lower() != "continuous":
            raise ValueError(f"{prefix}.dispatch_mode must be continuous with scheduler wisp")
        return cls(float(service), tuple(float(t) for t in times), stop)


@dataclass
class VerificationRequest:
    client_id: int
    arrival_time: float
    gamma: int
    candidate_token_ids: list[int]
    weight: float
    deadline: float | None
    expected_acceptance_rate: float
    expected_acceptance_profile: list[float]
    context_token_ids: list[int]
    draft: DraftResult
    remaining_tokens: int
    future: asyncio.Future[tuple["VerificationBatchMetadata", VerificationResult]]
    # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6.2: fields
    # for the capacity_dpp-specific batch value, used ONLY by the
    # `capacity_knapsack` scheduler. Default 0.0 so legacy schedulers
    # (fcfs, weighted_utility, knapsack, ...) are byte-for-byte unchanged.
    server_queue_price: float = 0.0       # Q_s at submission time
    theta_f_ms_per_token: float = 0.0     # DPP compute-work price (ms/verifier-token)
    # First round of a question: the verifier must read the prompt. Counted per batch
    # for LagRuleState.on_batch_end; no scheduler reads it.
    starts_question: bool = False

    def verify_only(self, tokens: int) -> None:
        """Keep the first `tokens` drafted tokens (controller.lag_rule_shorten_to_fit). The request is then an ordinary
        shorter one, so its cost, its value and its result follow. The client's own draft object stays whole."""
        if not 0 <= tokens <= self.gamma:
            raise ValueError(f"cannot verify {tokens} of {self.gamma} drafted tokens")
        if tokens == self.gamma:
            return
        self.gamma = tokens
        self.candidate_token_ids = self.candidate_token_ids[:tokens]
        self.expected_acceptance_profile = self.expected_acceptance_profile[:tokens]
        self.draft = replace(
            self.draft, token_ids=self.draft.token_ids[:tokens], draft_logprobs=self.draft.draft_logprobs[:tokens]
        )

    @property
    def verifier_token_cost(self) -> int:
        return max(1, self.gamma + 1)

    @property
    def service_weight(self) -> float:
        """Alias for `weight` (= V + Z_i for capacity_dpp) -- Section 6.1's
        v_i formula names it service_weight; kept as a read-only alias so
        existing code that sets `weight` needs no change."""
        return self.weight

    @property
    def expected_accepted_tokens(self) -> float:
        return max(0.0, min(1.0, self.expected_acceptance_rate)) * max(0, self.gamma)

    @property
    def expected_useful_tokens(self) -> float:
        if self.remaining_tokens <= 0:
            return 0.0
        if self.expected_acceptance_profile:
            expected = expected_useful_tokens_from_profile(self.expected_acceptance_profile)
        else:
            expected = expected_useful_tokens(self.gamma, self.expected_acceptance_rate)
        return min(
            float(self.remaining_tokens),
            expected,
        )

    @property
    def batching_utility(self) -> float:
        return max(0.0, float(self.weight)) * self.expected_useful_tokens

    @property
    def capacity_dpp_value(self) -> float:
        """Section 6.1: v_i = (V+Z_i) phi_hat_i(gamma_i) - Q_s theta_f c_i^v.
        Unlike `batching_utility`, this MAY be negative -- the exact DP
        knapsack must allow an empty batch when every value is
        non-positive (Section 6.2)."""
        return (
            self.service_weight * self.expected_useful_tokens
            - self.server_queue_price * self.theta_f_ms_per_token * self.verifier_token_cost
        )


@dataclass(frozen=True)
class VerificationBatchMetadata:
    batch_id: int
    batch_size: int
    batch_token_cost: int
    batch_token_budget: int
    scheduler_name: str
    measured_batch_service_ms: float
    modeled_batch_service_ms: float
    compute_bound_batch_service_ms: float
    theta_f_ms_per_token: float
    batch_ready_ms: float
    batch_start_ms: float
    verify_finish_ms: float
    forced_service: bool = False
    sum_capacity_value: float = 0.0
    # verifier tokens still waiting (arrived by batch_start_ms) after this
    # batch was taken; read by server_queue_work="backlog".
    backlog_token_cost: int = 0
    # Log only. Requests in the server queue that had arrived by batch_start_ms
    # when the batch was formed, those of the batch included.
    eligible_requests: int = 0
    # Log only. Clients whose next request was still to come at that moment.
    clients_drafting: int | None = None
    # Log only (controller.lag_rule=true). None/empty when lag_rule is off.
    lag_rule_guard_fired: bool | None = None
    lag_rule_active_set_size: int | None = None
    lag_rule_overdue_placed: int | None = None
    lag_rule_skipped_by_client: tuple[tuple[int, int], ...] = ()
    lag_rule_tbar: float | None = None
    lag_rule_pbar: float | None = None
    lag_rule_kbar: float | None = None
    # (client, drafted tokens that were not verified) for each request of the batch, zeros included.
    # None without controller.lag_rule_shorten_to_fit. The client reads its verified length from here.
    lag_rule_dropped_by_client: tuple[tuple[int, int], ...] | None = None
    # Log only (work_timer.py). The choice of the batch, a second time included if it was formed again, and the
    # update of the lag rule's state when the batch is taken and when it ends.
    work_batch_ms: float = 0.0
    work_batch_cpu_ms: float = 0.0
    work_batch_update_ms: float = 0.0
    work_batch_update_cpu_ms: float = 0.0


@dataclass
class VerificationQueue:
    waiting: list[VerificationRequest] = field(default_factory=list)
    random_seed: int = 0
    _rng: random.Random = field(init=False, repr=False)
    last_batch_forced_service: bool = False
    # capacity_knapsack variants (2026-11-01). Section 6.2 as written lets
    # the DP pick an empty batch when every v_i <= 0; with a real theta_f
    # this starves the verifier (Q_s spiral). "work_conserving" instead
    # always serves a full batch ranked by v_i; "scheduler_theta_f=False"
    # drops the Q_s*theta_f term from v_i (theta_f then only prices gamma).
    capacity_work_conserving: bool = False
    capacity_scheduler_theta_f: bool = True
    # scheduler="vtc": Virtual Token Counter (Sheng et al., OSDI'24) at
    # verifier-token granularity. counter[c] grows by gamma+1 per served
    # request. A client seen for the first time starts at the minimum
    # counter of the backlogged clients (or, with an empty backlog, at the
    # counter of the last served client) so late joiners earn no credit.
    # VTC's lift on every re-entry to the backlog is NOT applied: here each
    # active client has one outstanding round at a time and leaves the
    # queue between rounds (draft + network), so that lift would erase the
    # deficit VTC is meant to repay. Unused for every other scheduler.
    vtc_counter: dict = field(default_factory=dict)
    _vtc_last_served: float = field(default=0.0, init=False, repr=False)
    # scheduler="wisp": its settings, the time the verifier is free (set by the
    # batcher before each pop) and one row per request of the last selection.
    wisp: WispSettings | None = None
    wisp_server_free_ms: float = 0.0
    wisp_last_selection: list[dict] = field(default_factory=list, init=False, repr=False)
    # controller.lag_rule: optional LagRuleState (None when off).
    lag_rule: object | None = None
    _lag_rule_last_plan: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.random_seed)

    def _vtc_lift(self, request: VerificationRequest) -> None:
        cid = request.client_id
        if cid in self.vtc_counter:
            return
        backlogged = {r.client_id for r in self.waiting}
        floor = (min(self.vtc_counter.get(c, 0.0) for c in backlogged)
                 if backlogged else self._vtc_last_served)
        self.vtc_counter[cid] = floor

    def push(self, request: VerificationRequest) -> None:
        self._vtc_lift(request)
        self.waiting.append(request)
        self.waiting.sort(key=lambda item: item.arrival_time)

    def extend(self, requests: list[VerificationRequest]) -> None:
        if not requests:
            return
        for request in requests:
            self._vtc_lift(request)
            self.waiting.append(request)
        self.waiting.sort(key=lambda item: item.arrival_time)

    def pop_batch(
        self,
        scheduler_name: str,
        max_batch_size: int,
        batch_wait_ms: float,
        verify_token_budget: int,
        utility_lambda: float,
    ) -> list[VerificationRequest]:
        if not self.waiting:
            return []
        cutoff_ms = self.waiting[0].arrival_time + batch_wait_ms
        eligible = [request for request in self.waiting if request.arrival_time <= cutoff_ms]
        if not eligible:
            return []
        if scheduler_name == "fcfs":
            selected = self._select_fcfs(eligible, max_batch_size, verify_token_budget)
        elif scheduler_name == "vtc":
            selected = self._select_vtc(eligible, max_batch_size, verify_token_budget)
        elif scheduler_name == "random":
            selected = self._select_random(eligible, max_batch_size, verify_token_budget)
        elif scheduler_name == "equal_tokens":
            selected = self._select_ranked(
                eligible,
                max_batch_size,
                verify_token_budget,
                key_fn=lambda request: (
                    -request.verifier_token_cost,
                    -request.expected_useful_tokens,
                    -request.arrival_time,
                ),
            )
        elif scheduler_name == "max_expected_accepted_tokens":
            selected = self._select_ranked(
                eligible,
                max_batch_size,
                verify_token_budget,
                key_fn=lambda request: (
                    request.expected_accepted_tokens,
                    request.expected_useful_tokens,
                    -request.arrival_time,
                ),
            )
        elif scheduler_name == "max_throughput":
            selected = self._select_ranked(
                eligible,
                max_batch_size,
                verify_token_budget,
                key_fn=lambda request: (
                    request.expected_useful_tokens / request.verifier_token_cost,
                    request.expected_useful_tokens,
                    -request.arrival_time,
                ),
            )
        elif scheduler_name == "wisp":
            selected = self._select_wisp(eligible, max_batch_size, verify_token_budget)
        elif scheduler_name == "max_expected_accepted_per_cost":
            selected = self._select_ranked(
                eligible,
                max_batch_size,
                verify_token_budget,
                key_fn=lambda request: (
                    request.expected_accepted_tokens / request.verifier_token_cost,
                    request.expected_accepted_tokens,
                    -request.arrival_time,
                ),
            )
        elif scheduler_name == "weighted_utility":
            selected = self._select_ranked(
                eligible,
                max_batch_size,
                verify_token_budget,
                key_fn=lambda request: (
                    self._weighted_utility_density(request, utility_lambda),
                    self._weighted_utility_value(request, utility_lambda),
                    -request.arrival_time,
                ),
            )
        elif scheduler_name == "knapsack":
            selected = self._select_knapsack(
                eligible,
                max_batch_size,
                verify_token_budget,
                value_fn=lambda request: self._weighted_utility_value(request, utility_lambda),
            )
        elif scheduler_name == "capacity_knapsack":
            if self.lag_rule is not None:
                now_ms = max(self.wisp_server_free_ms, max(request.arrival_time for request in eligible))
                plan = self.lag_rule.plan_batch(
                    eligible,
                    now_ms,
                    verify_token_budget,
                    max_batch_size,
                    self._select_knapsack,
                )
                self._lag_rule_last_plan = (plan, list(eligible))
                selected = list(plan.selected)
            else:
                # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6:
                # capacity_dpp-specific value v_i = (V+Z_i) phi_i - Q_s theta_f
                # c_i^v, which MAY be negative -- the exact DP already prefers
                # the empty selection (value 0.0) over any negative-value pick,
                # so "allow an empty batch when every value is non-positive"
                # falls out of the existing DP structure with no extra code.
                if self.capacity_scheduler_theta_f:
                    value_fn = lambda request: request.capacity_dpp_value
                else:
                    value_fn = lambda request: (
                        request.service_weight * request.expected_useful_tokens
                    )
                if self.capacity_work_conserving:
                    selected = self._select_ranked_by_value(
                        eligible, max_batch_size, verify_token_budget, value_fn
                    )
                else:
                    selected = self._select_knapsack(
                        eligible,
                        max_batch_size,
                        verify_token_budget,
                        value_fn=value_fn,
                    )
        else:
            raise ValueError(
                "verification_batching.scheduler must be one of: "
                "fcfs, random, equal_tokens, max_expected_accepted_tokens, "
                "max_throughput, max_expected_accepted_per_cost, weighted_utility, "
                "knapsack, capacity_knapsack, vtc"
            )

        self.last_batch_forced_service = not selected
        if not selected:
            # Section 6.2: liveness escape hatch so a request is never
            # deadlocked forever when the optimizer's honest choice was
            # "serve nobody this cycle" (e.g. every capacity_dpp_value is
            # negative). Logged via last_batch_forced_service -- this is
            # NOT the DPP optimum and must never be presented as one.
            selected = [eligible[0]]

        selected_ids = {id(request) for request in selected}
        self.waiting = [
            request for request in self.waiting if id(request) not in selected_ids
        ]
        self.waiting.sort(key=lambda item: item.arrival_time)
        return selected

    def has_request_past_cutoff(self, cutoff_ms: float) -> bool:
        return any(request.arrival_time > cutoff_ms for request in self.waiting)

    def eligible_requests(self, batch_wait_ms: float) -> list[VerificationRequest]:
        if not self.waiting:
            return []
        cutoff_ms = self.waiting[0].arrival_time + batch_wait_ms
        return [request for request in self.waiting if request.arrival_time <= cutoff_ms]

    def __bool__(self) -> bool:
        return bool(self.waiting)

    @staticmethod
    def _weighted_utility_value(
        request: VerificationRequest,
        utility_lambda: float,
    ) -> float:
        del utility_lambda
        return request.batching_utility

    @classmethod
    def _weighted_utility_density(
        cls,
        request: VerificationRequest,
        utility_lambda: float,
    ) -> float:
        del utility_lambda
        return cls._weighted_utility_value(request, 0.0) / request.verifier_token_cost

    def _select_wisp(
        self,
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
    ) -> list[VerificationRequest]:
        """WISP-S batch (WISP Algorithm 1): requests past their latest start time by
        earliest deadline, then the others by expected accepted tokens per position.
        The decision time is the start of the batch: the verifier is free and every
        eligible request has arrived. Requests still on their way do not move it."""
        if self.wisp is None:
            raise ValueError("scheduler wisp needs its settings (verification_batching.wisp_*)")
        if any(request.deadline is None for request in eligible):
            raise ValueError("scheduler wisp needs a deadline on every request")
        now_ms = max(self.wisp_server_free_ms, max(request.arrival_time for request in eligible))
        urgent, rest = self._wisp_order(eligible, now_ms)
        fill = self._fill_wisp_with_stop if self.wisp.stop else self._fill_wisp_without_stop
        selected, stop_reason = fill(urgent + rest, now_ms, max_batch_size, verify_token_budget)
        positions = sum(request.verifier_token_cost for request in selected)
        estimate_ms = self.wisp.estimate_ms(len(selected), positions)
        urgent_ids = {id(request) for request in urgent}
        self.wisp_last_selection = [
            {
                "client_id": request.client_id,
                "order": index,
                "decision_ms": now_ms,
                "deadline_ms": request.deadline,
                "expected_tokens": wisp_expected_tokens(request.expected_acceptance_rate, request.gamma),
                "group": "urgent" if id(request) in urgent_ids else "rest",
                "late": self._wisp_late(request, now_ms),
                "eligible": len(eligible),
                "batch_requests": len(selected),
                "batch_positions": positions,
                "estimate_ms": estimate_ms,
                "stop_reason": stop_reason,
            }
            for index, request in enumerate(selected)
        ]
        return selected

    def _wisp_latest_start_ms(self, request: VerificationRequest) -> float:
        """Deadline - own verification time - guard time (WISP Eq. 18). WISP publishes
        no guard value; here it is the rest of a full batch, the wait of a request that
        is passed over, so own time and guard add up to the time of a full batch."""
        return request.deadline - self.wisp.service_ms

    def _wisp_late(self, request: VerificationRequest, now_ms: float) -> bool:
        """The request misses its deadline even in a batch of its own."""
        return now_ms + self.wisp.estimate_ms(1, request.verifier_token_cost) > request.deadline

    @staticmethod
    def _wisp_value_density(request: VerificationRequest) -> float:
        """Expected accepted tokens per verified position (WISP Eq. 17)."""
        return request.expected_accepted_tokens / request.verifier_token_cost

    def _wisp_order(
        self, eligible: list[VerificationRequest], now_ms: float
    ) -> tuple[list[VerificationRequest], list[VerificationRequest]]:
        """(urgent requests by earliest deadline, the others by value density)."""
        urgent: list[VerificationRequest] = []
        rest: list[VerificationRequest] = []
        for request in eligible:
            (urgent if now_ms >= self._wisp_latest_start_ms(request) else rest).append(request)
        urgent.sort(key=lambda r: (r.deadline, r.arrival_time))
        rest.sort(key=lambda r: (-self._wisp_value_density(r), -r.expected_accepted_tokens, r.arrival_time))
        return urgent, rest

    def _fill_wisp_with_stop(
        self, order: list[VerificationRequest], now_ms: float, max_batch_size: int, verify_token_budget: int
    ) -> tuple[list[VerificationRequest], str]:
        """The first request that breaks the budget, the request limit or the deadline
        condition ends the batch (WISP Eq. 16 and Algorithm 1). WISP has no rule for a
        request that is already late. Here it keeps its place in the order and does not
        bind the batch, so the first request always fits and no batch is empty."""
        selected: list[VerificationRequest] = []
        positions = 0
        earliest_ms = inf  # earliest deadline of the batch among the requests that are not late
        for request in order:
            positions += request.verifier_token_cost
            if not self._wisp_late(request, now_ms):
                earliest_ms = min(earliest_ms, request.deadline)
            if selected:
                if positions > verify_token_budget:
                    return selected, "positions"
                if len(selected) >= max_batch_size:
                    return selected, "requests"
                if now_ms + self.wisp.estimate_ms(len(selected) + 1, positions) > earliest_ms:
                    return selected, "deadline"
            selected.append(request)
        return selected, "none"

    @staticmethod
    def _fill_wisp_without_stop(
        order: list[VerificationRequest], now_ms: float, max_batch_size: int, verify_token_budget: int
    ) -> tuple[list[VerificationRequest], str]:
        """Fill the budget: skip a request that does not fit and go on. No deadline test."""
        del now_ms
        selected: list[VerificationRequest] = []
        positions = 0
        stop_reason = "none"
        for request in order:
            if selected and len(selected) >= max_batch_size:
                return selected, "requests"
            if selected and positions + request.verifier_token_cost > verify_token_budget:
                stop_reason = "positions"
                continue
            selected.append(request)
            positions += request.verifier_token_cost
        return selected, stop_reason

    def _select_vtc(
        self,
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
    ) -> list[VerificationRequest]:
        """Lowest counter first (ties: earliest arrival), fill up to the
        token budget and batch size like FCFS; charge gamma+1 per pick."""
        order = sorted(
            eligible,
            key=lambda r: (self.vtc_counter.get(r.client_id, 0.0), r.arrival_time),
        )
        selected: list[VerificationRequest] = []
        total_cost = 0
        for request in order:
            if len(selected) >= max_batch_size:
                break
            cost = request.verifier_token_cost
            if total_cost + cost <= verify_token_budget or not selected:
                selected.append(request)
                total_cost += cost
        for request in selected:
            cid = request.client_id
            self.vtc_counter[cid] = self.vtc_counter.get(cid, 0.0) + request.verifier_token_cost
            self._vtc_last_served = self.vtc_counter[cid]
        return selected

    @staticmethod
    def _select_fcfs(
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
    ) -> list[VerificationRequest]:
        selected: list[VerificationRequest] = []
        total_cost = 0
        for request in eligible:
            request_cost = request.verifier_token_cost
            fits_budget = total_cost + request_cost <= verify_token_budget
            if len(selected) < max_batch_size and (fits_budget or not selected):
                selected.append(request)
                total_cost += request_cost
        return selected

    @staticmethod
    def _select_ranked(
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
        key_fn,
    ) -> list[VerificationRequest]:
        ranked = sorted(
            eligible,
            key=lambda request: (
                key_fn(request),
                -request.arrival_time,
            ),
            reverse=True,
        )
        selected: list[VerificationRequest] = []
        total_cost = 0
        for request in ranked:
            request_cost = request.verifier_token_cost
            if len(selected) >= max_batch_size:
                break
            if total_cost + request_cost <= verify_token_budget:
                selected.append(request)
                total_cost += request_cost
        return selected

    def _select_random(
        self,
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
    ) -> list[VerificationRequest]:
        ranked = list(eligible)
        self._rng.shuffle(ranked)
        selected: list[VerificationRequest] = []
        total_cost = 0
        for request in ranked:
            request_cost = request.verifier_token_cost
            if len(selected) >= max_batch_size:
                break
            if total_cost + request_cost <= verify_token_budget:
                selected.append(request)
                total_cost += request_cost
        return selected

    @staticmethod
    def _select_ranked_by_value(
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
        value_fn,
    ) -> list[VerificationRequest]:
        """Work-conserving: fill the batch in descending v_i (ties: FCFS)
        while it fits the token budget; never returns empty."""
        order = sorted(
            range(len(eligible)),
            key=lambda i: (-value_fn(eligible[i]), eligible[i].arrival_time, i),
        )
        budget = max(1, verify_token_budget)
        selected: list[VerificationRequest] = []
        used = 0
        for i in order:
            if len(selected) >= max(1, max_batch_size):
                break
            cost = eligible[i].verifier_token_cost
            if used + cost > budget and selected:
                continue
            selected.append(eligible[i])
            used += cost
        return selected

    @classmethod
    def _select_knapsack(
        cls,
        eligible: list[VerificationRequest],
        max_batch_size: int,
        verify_token_budget: int,
        value_fn,
    ) -> list[VerificationRequest]:
        """Exact 0/1 knapsack DP. `value_fn(request) -> float` may return
        negative values (Section 6.2); the EMPTY selection (value 0.0) is
        among the states from the start, so the DP naturally returns an
        empty batch when every value is negative -- no special-casing
        needed.

        Values are added in the order of `eligible`. Of two equal sums, in
        one state or at the end, the selection whose list of indices is the
        smaller one wins. The empty selection loses against every other."""
        capped_budget = max(1, verify_token_budget)
        max_items = max(1, max_batch_size)
        values = [value_fn(request) for request in eligible]
        margin = 1e-9 * sum(abs(value) for value in values)
        # O(|P| log |P|) exact fast path when every waiting request has the same
        # verifier token cost, all values are strictly above `margin`, and the
        # cutoff gap exceeds `margin` so IEEE-754 addition order cannot alter the
        # exact DP winner.
        if eligible:
            first_cost = eligible[0].verifier_token_cost
            if first_cost > 0 and all(req.verifier_token_cost == first_cost for req in eligible):
                cap = min(max_items, capped_budget // first_cost)
                if cap <= 0:
                    return []
                if all(v > margin and isfinite(v) for v in values):
                    order = sorted(range(len(eligible)), key=lambda i: (-values[i], i))
                    if len(eligible) <= cap or (values[order[cap - 1]] - values[order[cap]] > margin):
                        chosen = sorted(order[:cap])
                        return [eligible[i] for i in chosen]
        unreached: tuple[float, tuple[int, ...]] = (-inf, ())
        # states[n][used]: best (value, indices) of n requests with `used`
        # verifier tokens. Only the pairs that some selection reaches are
        # there: few, when most requests have the same cost.
        states: list[dict[int, tuple[float, tuple[int, ...]]]] = [{0: (0.0, ())}]
        # A request is left out if so many earlier ones of the same cost are
        # worth more that no selection can hold them all beside it. Putting a
        # missing one in its place keeps the number and the tokens and gives a
        # larger sum, so no state would ever hold the request, and leaving it
        # out changes no state. The margin is far above the rounding error of
        # a sum. It is inf or nan if a value is not finite; then only requests
        # above the budget are left out.
        kept_values: dict[int, list[float]] = {}  # by cost, ascending
        for index, (request, value) in enumerate(zip(eligible, values)):
            cost = request.verifier_token_cost
            same_cost = kept_values.setdefault(cost, [])
            worth_more = len(same_cost) - bisect_right(same_cost, value + margin)
            if worth_more >= min(max_items, capped_budget // cost):
                continue
            insort(same_cost, value)
            if len(states) <= max_items:
                states.append({})
            # From the largest number down, so that states[n] does not hold
            # this request yet when states[n + 1] is made from it.
            for item_count in range(len(states) - 2, -1, -1):
                larger = states[item_count + 1]
                for used_budget, (current_value, current_items) in states[item_count].items():
                    new_budget = used_budget + cost
                    if new_budget > capped_budget:
                        continue
                    new_value = current_value + value
                    existing_value, existing_items = larger.get(new_budget, unreached)
                    if new_value > existing_value or (
                        new_value == existing_value
                        and (*current_items, index) < existing_items
                    ):
                        larger[new_budget] = (new_value, (*current_items, index))

        _, _, best_indices = min(
            (-value, not indices, indices)
            for row in states
            for value, indices in row.values()
        )
        return [eligible[index] for index in best_indices]
