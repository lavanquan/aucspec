from __future__ import annotations

import gc
import math
from typing import TYPE_CHECKING

import asyncio

from .models import DraftResult, VerificationResult
from .roofline_budget import RooflineBudgetModel
if TYPE_CHECKING:
    from .target_client import VLLMCandidateVerifier
from .verification_queue import (
    VerificationBatchMetadata,
    VerificationQueue,
    VerificationRequest,
)
from .work_timer import WorkTimer


SERVICE_TIME_MODELS = {"batch_wall", "per_request_average"}

# Queue marker that only wakes the batcher (a client left, so the causal
# lower bound on future arrivals may have moved).
_WAKE = object()


def batch_service_time_ms(per_request_latencies_ms: list[float], service_time_model: str) -> float:
    """Virtual verifier occupancy of one batch from the target's per-request
    latencies (each = batch wall time / B, see target_client.py)."""
    if not per_request_latencies_ms:
        return 0.0
    per_request = max(per_request_latencies_ms)
    if service_time_model == "batch_wall":
        return per_request * len(per_request_latencies_ms)
    return per_request


def wait_for_all_drafts_setting(batching: dict) -> bool:
    """verification_batching.wait_for_all_drafts of a run, false if the key is absent. It must be true or false, and true
    needs the settings that make the batcher wait for the clients of earlier batches, so that the key is never ignored."""
    prefix = "verification_batching"
    value = batching.get("wait_for_all_drafts", False)
    if not isinstance(value, bool):
        raise ValueError(f"{prefix}.wait_for_all_drafts must be true or false, got {value!r}")
    if value:
        for key in ("causal_batching", "causal_release_bound"):
            if not batching.get(key, False):
                raise ValueError(f"{prefix}.wait_for_all_drafts: true requires {key}: true")
        if str(batching.get("dispatch_mode", "window")).lower() != "continuous":
            raise ValueError(f"{prefix}.wait_for_all_drafts: true requires dispatch_mode: continuous")
    return value


class VerificationBatcher:
    """Forms a real vLLM batch of context+candidate sequences."""

    def __init__(
        self,
        target: VLLMCandidateVerifier,
        max_batch_size: int = 16,
        batch_wait_ms: float = 3.0,
        verify_token_budget: int = 32,
        scheduler_name: str = "fcfs",
        utility_lambda: float = 0.0,
        scheduler_seed: int = 0,
        roofline_budget_model: RooflineBudgetModel | None = None,
        target_replication_factor: int = 1,
        # How long one batch occupies the virtual verifier when no roofline
        # model is configured (AUC_SPEC eq. 35: the whole batch holds the
        # verifier for T_v(B)).
        #   "batch_wall"          -- wall time of the whole verify call (V2).
        #   "per_request_average" -- wall time / B, the semantics of every
        #                            run up to commit 6e0e7e7 (V1). Kept only
        #                            to reproduce those runs.
        service_time_model: str = "per_request_average",
        bill_controller_work: bool = False,
        isolate_gc: bool = False,
    ) -> None:
        self.target = target
        self.bill_controller_work = bool(bill_controller_work)
        self.isolate_gc = bool(isolate_gc)
        self.max_batch_size = max_batch_size
        self.batch_wait_ms = batch_wait_ms
        self.verify_token_budget = max(1, verify_token_budget)
        self.scheduler_name = scheduler_name
        self.utility_lambda = utility_lambda
        self.roofline_budget_model = roofline_budget_model
        self.target_replication_factor = max(1, int(target_replication_factor))
        self.service_time_model = str(service_time_model).lower()
        if self.service_time_model not in SERVICE_TIME_MODELS:
            raise ValueError(
                "verification_batching.service_time_model must be one of: "
                + ", ".join(sorted(SERVICE_TIME_MODELS))
            )
        self.queue: asyncio.Queue[VerificationRequest | None] = asyncio.Queue()
        self.server_queue = VerificationQueue(random_seed=scheduler_seed)
        self.task: asyncio.Task[None] | None = None
        self.batch_counter = 0
        # scheduler="wisp": one row per served request, in service order
        self.wisp_decisions: list[dict] = []
        # Optional (request, now_ms) -> weight. When set, every waiting
        # request's weight is recomputed before each pop, so a request that
        # waits keeps accruing deficit (its Z grows while it is unserved)
        # instead of keeping the weight it had at submission.
        self.weight_refresh = None
        self.server_available_at_ms = 0.0
        # Causal batching: a callable giving a lower bound on the virtual
        # server-arrival time of every request not yet submitted (inf when
        # no client can submit again). When set, a batch whose cutoff
        # (first arrival + batch_wait_ms) is not yet behind that bound waits
        # for the missing submissions. Without it, batches hold only what
        # reached the asyncio queue in WALL time, so clients still running
        # their (real) draft step are left out even when their virtual
        # arrival is earlier than the cutoff.
        self.arrival_lower_bound = None
        # causal_release_bound (2026-11-04): between a batch resolving a
        # client's future and that client's coroutine resuming, the
        # simulator still counts the client as "awaiting verify", so
        # arrival_lower_bound() ignores it and a virtually LATER request can
        # be served first; the fast client then queues behind it (lock-step,
        # e.g. RTT-18 ms client waiting ~80 ms behind an RTT-99 ms one). When
        # on, a released client's next arrival is bounded below by its
        # batch's verify_finish_ms until it submits again or exits.
        self.causal_release_bound = False
        self._released_bound: dict[int, float] = {}
        # wait_for_all_drafts: with false (default), a batch starts as soon as
        # max_batch_size requests can be served, also while other clients still
        # draft in this process. With true, the causal wait above applies at
        # every queue length, so no draft runs beside the verify call. Only wall
        # time passes while the batcher waits: the batch starts in virtual time
        # when the verifier is free and its requests have arrived, as before.
        self.wait_for_all_drafts = False
        # Log only: a callable giving the ids of the clients that have neither
        # a request with the verifier nor ended their run.
        self.clients_at_work = None
        # early_close (2026-11-01): when all_clients_waiting() is true the
        # batch window closes at the last member's arrival instead of
        # first arrival + batch_wait_ms. Off by default.
        self.early_close = False
        # dispatch_mode (2026-11-01): "window" (default) or "continuous".
        self.dispatch_mode = "window"
        self.all_clients_waiting = None
        # theta_f handed to the controller when there is no roofline model.
        # "none" (default, all runs before 2026-11-01): 0.0, so the
        # Q_s * theta_f price term is always zero. "measured": EMA of the
        # per-batch service time / verifier tokens. "fixed": theta_f_fixed.
        self.theta_f_signal = "none"
        self.theta_f_fixed_ms = 0.0
        self.theta_f_ema_weight = 0.1
        self._theta_f_ema: float | None = None
        # Log only: the time of the choice of the batch that is formed now. _process takes it and sets a new one.
        self._batch_work = WorkTimer()

    def notify(self) -> None:
        self.queue.put_nowait(_WAKE)

    def client_exited(self, client_id: int) -> None:
        """The client will never submit again (done / past measurement end)."""
        self._released_bound.pop(int(client_id), None)
        self.notify()

    def _window_ms(self, first_arrival_ms: float | None = None) -> float:
        """Batch window measured from the oldest waiting request. In
        "continuous" dispatch there is no fixed window: the batch takes
        every request that arrived by the time the verifier is free."""
        if self.dispatch_mode != "continuous":
            return self.batch_wait_ms
        if first_arrival_ms is None:
            if not self.server_queue.waiting:
                return 0.0
            first_arrival_ms = self.server_queue.waiting[0].arrival_time
        return max(0.0, self.server_available_at_ms - first_arrival_ms)

    def _causally_blocked(self) -> bool:
        if self.arrival_lower_bound is None or not self.server_queue:
            return False
        if (
            not self.wait_for_all_drafts
            and len(self.server_queue.eligible_requests(self._window_ms())) >= self.max_batch_size
        ):
            return False
        cutoff_ms = self.server_queue.waiting[0].arrival_time + self._window_ms()
        if self.wait_for_all_drafts:
            # a + (free - a) can be one rounding step below free, the release
            # bound of the clients of the last batch
            cutoff_ms = max(cutoff_ms, self.server_available_at_ms)
        bound = self.arrival_lower_bound()
        if self.causal_release_bound and self._released_bound:
            bound = min(bound, min(self._released_bound.values()))
        # inf means no client can submit again (all waiting or done)
        return not math.isinf(bound) and bound <= cutoff_ms

    def _clients_drafting(self) -> int | None:
        """Clients whose next request is still to come: a commit or a draft of theirs is
        not finished. None where released clients are not tracked."""
        if self.clients_at_work is None or not self.causal_release_bound:
            return None
        return len(set(self.clients_at_work()) | set(self._released_bound))

    async def _await_causal_arrivals(self) -> bool:
        """Block until no unsubmitted request can land inside the current
        batch window. Returns False when close() was requested."""
        while self._causally_blocked():
            item = await self.queue.get()
            if item is None:
                await self.queue.put(None)
                return False
            if item is not _WAKE:
                self.server_queue.push(item)
            await self._drain_queue()
        return True

    async def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        await self.queue.put(None)
        if self.task is not None:
            await self.task
            self.task = None

    async def submit(
        self,
        client_id: int,
        context_token_ids: list[int],
        draft: DraftResult,
        remaining_tokens: int,
        server_arrival_ms: float,
        weight: float = 1.0,
        deadline: float | None = None,
        expected_acceptance_rate: float = 0.5,
        expected_acceptance_profile: list[float] | None = None,
        server_queue_price: float = 0.0,
        theta_f_ms_per_token: float = 0.0,
        starts_question: bool = False,
    ) -> tuple[VerificationBatchMetadata, VerificationResult]:
        self._released_bound.pop(int(client_id), None)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[tuple[VerificationBatchMetadata, VerificationResult]] = (
            loop.create_future()
        )
        await self.queue.put(
            VerificationRequest(
                client_id=client_id,
                arrival_time=server_arrival_ms,
                gamma=len(draft.token_ids),
                candidate_token_ids=list(draft.token_ids),
                weight=weight,
                deadline=deadline,
                expected_acceptance_rate=expected_acceptance_rate,
                expected_acceptance_profile=(
                    list(expected_acceptance_profile)
                    if expected_acceptance_profile is not None
                    else []
                ),
                context_token_ids=context_token_ids,
                draft=draft,
                remaining_tokens=remaining_tokens,
                future=future,
                # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6:
                # only consumed by the capacity_knapsack value_fn; harmless
                # (default 0.0) for every legacy scheduler.
                server_queue_price=server_queue_price,
                theta_f_ms_per_token=theta_f_ms_per_token,
                starts_question=starts_question,
            )
        )
        return await future

    def estimate_verify_token_budget(
        self,
        context_length: int,
        incoming_requests: int = 1,
    ) -> int:
        return self.estimate_verify_budget_signal(
            context_length=context_length,
            incoming_requests=incoming_requests,
        )[0]

    def estimate_verify_budget_signal(
        self,
        context_length: int,
        incoming_requests: int = 1,
    ) -> tuple[int, str, float]:
        if self.roofline_budget_model is None:
            if self.theta_f_signal == "fixed":
                theta = self.theta_f_fixed_ms
            elif self.theta_f_signal == "measured":
                theta = self._theta_f_ema or 0.0
            else:
                theta = 0.0
            return self.verify_token_budget, "memory_bound", float(theta)
        eligible = self.server_queue.eligible_requests(self._window_ms())
        profiled_batch_size = min(
            self.max_batch_size,
            max(1, len(eligible) + max(0, int(incoming_requests))),
        )
        queued_verifier_tokens = sum(
            request.verifier_token_cost for request in eligible
        ) + max(0, int(incoming_requests))
        signal = self.roofline_budget_model.signal_for(
            batch_size=profiled_batch_size,
            context_length=max(1, int(context_length)),
            queued_verifier_tokens=queued_verifier_tokens,
        )
        return (
            max(
                1,
                min(
                    self.verify_token_budget * self.target_replication_factor,
                    signal.budget_tokens * self.target_replication_factor,
                ),
            ),
            signal.regime,
            float(signal.theta_f_ms_per_token) / float(self.target_replication_factor),
        )

    async def _loop(self) -> None:
        while True:
            item = await self.queue.get()
            if item is None:
                while self.server_queue:
                    effective_budget = self._effective_verify_token_budget()
                    await self._process(
                        self._pop_batch(
                            scheduler_name=self.scheduler_name,
                            max_batch_size=self.max_batch_size,
                            batch_wait_ms=self._window_ms(),
                            verify_token_budget=effective_budget,
                            utility_lambda=self.utility_lambda,
                        ),
                        effective_budget,
                    )
                return
            if item is not _WAKE:
                self.server_queue.push(item)
            await self._drain_queue()
            while self.server_queue:
                if not await self._await_causal_arrivals():
                    break
                effective_budget = self._effective_verify_token_budget()
                batch = self._pop_batch(
                    scheduler_name=self.scheduler_name,
                    max_batch_size=self.max_batch_size,
                    batch_wait_ms=self._window_ms(),
                    verify_token_budget=effective_budget,
                    utility_lambda=self.utility_lambda,
                )
                cutoff_ms = batch[0].arrival_time + self._window_ms(batch[0].arrival_time)
                if len(batch) < self.max_batch_size and not self.server_queue.has_request_past_cutoff(
                    cutoff_ms
                ):
                    self.server_queue.extend(batch)
                    await asyncio.sleep(0)
                    await self._drain_queue()
                    effective_budget = self._effective_verify_token_budget()
                    batch = self._pop_batch(
                        scheduler_name=self.scheduler_name,
                        max_batch_size=self.max_batch_size,
                        batch_wait_ms=self._window_ms(),
                        verify_token_budget=effective_budget,
                        utility_lambda=self.utility_lambda,
                    )
                await self._process(batch, effective_budget)

    def _pop_batch(self, **kwargs):
        with self._batch_work:
            if self.weight_refresh is not None:
                now_ms = float(self.server_available_at_ms)
                for request in self.server_queue.waiting:
                    request.weight = float(self.weight_refresh(request, now_ms))
            self.server_queue.wisp_server_free_ms = self.server_available_at_ms
            return self.server_queue.pop_batch(**kwargs)

    async def _drain_queue(self) -> None:
        while True:
            try:
                item = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if item is None:
                await self.queue.put(None)
                return
            if item is _WAKE:
                continue
            self.server_queue.push(item)

    def _effective_verify_token_budget(self) -> int:
        if self.roofline_budget_model is None:
            return self.verify_token_budget
        eligible = self.server_queue.eligible_requests(self._window_ms())
        if not eligible:
            return self.verify_token_budget
        profiled_batch_size = min(self.max_batch_size, len(eligible))
        profiled_context_length = max(
            1,
            max(len(request.context_token_ids) for request in eligible),
        )
        dynamic_budget = self.roofline_budget_model.budget_for(
            batch_size=profiled_batch_size,
            context_length=profiled_context_length,
        )
        return max(
            1,
            min(
                self.verify_token_budget * self.target_replication_factor,
                dynamic_budget * self.target_replication_factor,
            ),
        )

    async def _process(
        self,
        batch: list[VerificationRequest],
        effective_budget: int,
    ) -> None:
        batch_work, self._batch_work = self._batch_work, WorkTimer()
        update_work = WorkTimer()
        lag_guard_fired = None
        lag_active_set_size = None
        lag_overdue_placed = None
        lag_skipped_by_client: tuple[tuple[int, int], ...] = ()
        lag_dropped_by_client: tuple[tuple[int, int], ...] | None = None
        if (
            self.server_queue.lag_rule is not None
            and self.server_queue._lag_rule_last_plan is not None
        ):
            plan, planned_eligible = self.server_queue._lag_rule_last_plan
            self.server_queue._lag_rule_last_plan = None
            with update_work:
                lag_diag = self.server_queue.lag_rule.commit_batch(plan, planned_eligible, batch)
            lag_guard_fired = lag_diag["guard_fired"]
            lag_active_set_size = lag_diag["active_set_size"]
            lag_overdue_placed = lag_diag["overdue_placed"]
            lag_skipped_by_client = tuple(sorted(lag_diag["selected_skipped"].items()))
            if lag_diag.get("dropped") is not None:
                lag_dropped_by_client = tuple(sorted(lag_diag["dropped"].items()))
            if plan.verified_tokens is not None:
                # Here and not in pop_batch: _loop may put a batch back and form it again.
                # Everything below, the cost of the batch first, counts the verified tokens.
                for request, tokens in zip(plan.selected, plan.verified_tokens):
                    request.verify_only(tokens)
        batch_ready_ms = batch[0].arrival_time + self.batch_wait_ms
        if self.dispatch_mode == "continuous":
            # every member has arrived; start = max(ready, verifier free)
            batch_ready_ms = max(request.arrival_time for request in batch)
        elif math.isinf(self.batch_wait_ms):
            # barrier_sync (GoodSpeed-style synchronous rounds): the causal
            # gate held the batch until every active client submitted.
            batch_ready_ms = max(request.arrival_time for request in batch)
        elif self.early_close and self.all_clients_waiting is not None and self.all_clients_waiting():
            # Every active client has already submitted, so no request can
            # join this window: close it at the last member's arrival.
            batch_ready_ms = min(
                batch_ready_ms, max(request.arrival_time for request in batch)
            )
        batch_token_cost = sum(request.verifier_token_cost for request in batch)
        # CAPACITY_AWARE_FRAMEWORK_CODEX_IMPLEMENTATION.md Section 6.3: this
        # reads the flag set by the pop_batch() call that produced `batch`
        # immediately before this _process() call (synchronous, no
        # interleaving pop_batch between them -- see _loop()'s call sites).
        forced_service = self.server_queue.last_batch_forced_service
        sum_capacity_value = sum(request.capacity_dpp_value for request in batch)
        batch_start_ms = max(batch_ready_ms, self.server_available_at_ms)
        if self.bill_controller_work:
            batch_start_ms += batch_work.elapsed_ms
        backlog_token_cost = sum(
            request.verifier_token_cost
            for request in self.server_queue.waiting
            if request.arrival_time <= batch_start_ms
        )
        # The batch left the queue just before this call, with no await between,
        # so batch + waiting is the queue from which it was taken.
        eligible_requests = sum(
            request.arrival_time <= batch_start_ms
            for request in (*batch, *self.server_queue.waiting)
        )
        clients_drafting = self._clients_drafting()
        batch_metadata = VerificationBatchMetadata(
            batch_id=self.batch_counter,
            batch_size=len(batch),
            batch_token_cost=batch_token_cost,
            batch_token_budget=effective_budget,
            scheduler_name=self.scheduler_name,
            measured_batch_service_ms=0.0,
            modeled_batch_service_ms=0.0,
            compute_bound_batch_service_ms=0.0,
            theta_f_ms_per_token=0.0,
            batch_ready_ms=batch_ready_ms,
            batch_start_ms=batch_start_ms,
            verify_finish_ms=0.0,
            forced_service=forced_service,
            sum_capacity_value=sum_capacity_value,
            backlog_token_cost=backlog_token_cost,
            eligible_requests=eligible_requests,
            clients_drafting=clients_drafting,
            lag_rule_guard_fired=lag_guard_fired,
            lag_rule_active_set_size=lag_active_set_size,
            lag_rule_overdue_placed=lag_overdue_placed,
            lag_rule_skipped_by_client=lag_skipped_by_client,
            lag_rule_dropped_by_client=lag_dropped_by_client,
        )
        self.batch_counter += 1
        payload = [
            (req.context_token_ids, req.draft, req.remaining_tokens)
            for req in batch
        ]
        batch_service_start = asyncio.get_running_loop().time()
        try:
            results = await asyncio.to_thread(self.target.verify_batch_sync, payload)
        except BaseException as exc:
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(exc)
            return
        measured_batch_service_ms = (
            asyncio.get_running_loop().time() - batch_service_start
        ) * 1000.0
        if self.isolate_gc and self.batch_counter % 200 == 0:
            gc.collect()

        if self.roofline_budget_model is None:
            modeled_batch_service_ms = batch_service_time_ms(
                [result.target_latency_ms for result in results],
                self.service_time_model,
            )
            compute_bound_batch_service_ms = modeled_batch_service_ms
            theta_f_ms_per_token = (
                compute_bound_batch_service_ms / max(1, batch_token_cost)
                if batch_token_cost > 0
                else 0.0
            )
            if batch_token_cost > 0:
                w = self.theta_f_ema_weight
                self._theta_f_ema = (
                    theta_f_ms_per_token if self._theta_f_ema is None
                    else (1.0 - w) * self._theta_f_ema + w * theta_f_ms_per_token
                )
        else:
            profiled_context_length = max(
                1,
                max(len(request.context_token_ids) for request in batch),
            )
            signal = self.roofline_budget_model.signal_for(
                batch_size=len(batch),
                context_length=profiled_context_length,
                queued_verifier_tokens=batch_token_cost,
            )
            modeled_batch_service_ms = signal.service_time_ms(batch_token_cost)
            modeled_batch_service_ms /= float(self.target_replication_factor)
            theta_f_ms_per_token = (
                float(signal.theta_f_ms_per_token) / float(self.target_replication_factor)
            )
            compute_bound_batch_service_ms = theta_f_ms_per_token * batch_token_cost
        verify_finish_ms = batch_metadata.batch_start_ms + modeled_batch_service_ms
        lag_tbar = None
        lag_pbar = None
        lag_kbar = None
        if self.server_queue.lag_rule is not None:
            with update_work:
                lag_tbar, lag_pbar, lag_kbar = self.server_queue.lag_rule.on_batch_end(
                    batch_id=batch_metadata.batch_id,
                    k=batch_metadata.batch_size,
                    positions=batch_metadata.batch_token_cost,
                    start_ms=batch_metadata.batch_start_ms,
                    end_ms=verify_finish_ms,
                    new_questions=sum(request.starts_question for request in batch),
                )
        batch_metadata = VerificationBatchMetadata(
            batch_id=batch_metadata.batch_id,
            batch_size=batch_metadata.batch_size,
            batch_token_cost=batch_metadata.batch_token_cost,
            batch_token_budget=effective_budget,
            scheduler_name=batch_metadata.scheduler_name,
            measured_batch_service_ms=measured_batch_service_ms,
            modeled_batch_service_ms=modeled_batch_service_ms,
            compute_bound_batch_service_ms=compute_bound_batch_service_ms,
            theta_f_ms_per_token=theta_f_ms_per_token,
            batch_ready_ms=batch_metadata.batch_ready_ms,
            batch_start_ms=batch_metadata.batch_start_ms,
            verify_finish_ms=verify_finish_ms,
            forced_service=batch_metadata.forced_service,
            sum_capacity_value=batch_metadata.sum_capacity_value,
            backlog_token_cost=batch_metadata.backlog_token_cost,
            eligible_requests=batch_metadata.eligible_requests,
            clients_drafting=batch_metadata.clients_drafting,
            lag_rule_guard_fired=batch_metadata.lag_rule_guard_fired,
            lag_rule_active_set_size=batch_metadata.lag_rule_active_set_size,
            lag_rule_overdue_placed=batch_metadata.lag_rule_overdue_placed,
            lag_rule_skipped_by_client=batch_metadata.lag_rule_skipped_by_client,
            lag_rule_tbar=lag_tbar,
            lag_rule_pbar=lag_pbar,
            lag_rule_kbar=lag_kbar,
            lag_rule_dropped_by_client=batch_metadata.lag_rule_dropped_by_client,
            work_batch_ms=batch_work.elapsed_ms,
            work_batch_cpu_ms=batch_work.cpu_ms,
            work_batch_update_ms=update_work.elapsed_ms,
            work_batch_update_cpu_ms=update_work.cpu_ms,
        )
        self.server_available_at_ms = batch_metadata.verify_finish_ms + (
            update_work.elapsed_ms if self.bill_controller_work else 0.0
        )
        if self.scheduler_name == "wisp":
            # the selection that produced `batch`: no pop between the two (see _loop)
            self.wisp_decisions.extend(
                {"batch_id": batch_metadata.batch_id, **row}
                for row in self.server_queue.wisp_last_selection
            )
        for request, result in zip(batch, results):
            if self.causal_release_bound:
                self._released_bound[int(request.client_id)] = batch_metadata.verify_finish_ms
            request.future.set_result((batch_metadata, result))
