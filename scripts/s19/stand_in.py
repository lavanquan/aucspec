"""Stand-ins for the GPU, the two models and the clock: for the tests and for a dry run on a login node.

Everything that vLLM 0.9.1 does on the CPU is its own code: engine, scheduler, cache manager, state of the worker,
input of the forward pass, sampler, output. Made up are the forward pass, the kernel that compares drafts with the best
tokens (it is written for a GPU), and the times.

The model remembers by cache block. Each computed position writes its token, its place and a sum over all cells before
it into the cell that the block table gives. The next token is a hash of all cells up to this position. So a wrong
input, a wrong block, a wrong place, or a cell that was left from another text changes the tokens that follow. There are
no near ties. About one token in 300 is the end token.

Import this module before vLLM. It is never imported by a run on a GPU.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import pickle
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable, Iterator

os.environ.update(VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")

import numpy as np  # noqa: E402
import torch  # noqa: E402

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR.parents[1] / "legacy" / "src") not in sys.path:
    sys.path.insert(0, str(KIT_DIR.parents[1] / "legacy" / "src"))
import edge_specsim.target_client  # noqa: E402,F401  (makes vLLM importable beside this transformers)

try:
    import vllm._version  # noqa: E402,F401
except ImportError:  # a source tree that was never built has no version file
    _version = types.ModuleType("vllm._version")
    _version.__version__, _version.__version_tuple__ = "0.9.1", (0, 9, 1)
    sys.modules["vllm._version"] = _version
import vllm.platforms as platforms  # noqa: E402
from vllm.platforms.rocm import RocmPlatform  # noqa: E402

REAL_WORKER = "vllm.v1.worker.gpu_worker.Worker"
BLOCK = 16
VOCABULARY = 2048
END_TOKEN = 2
FIRST_WORD = 10                # the token ids below are special
END_ONE_IN = 300
DIE_MEMORY = 64 * 2**30
_engines = itertools.count()
START_WORKERS = False          # a test sets it, to see a worker process with the stand-in model


class StandInPlatform(RocmPlatform):
    """The platform of the cluster, so that its checks of the engine arguments run too. Only the worker is another one."""

    @classmethod
    def check_and_update_config(cls, vllm_config: Any) -> None:
        super().check_and_update_config(vllm_config)
        if vllm_config.parallel_config.distributed_executor_backend == "mp" and not START_WORKERS:
            # the model and the clock of this module live in one process; the arguments in meta.json keep what was asked
            print("stand-in: a worker process was asked for; the model runs in the main program instead", flush=True)
            vllm_config.parallel_config.distributed_executor_backend = "uni"
        if vllm_config.parallel_config.worker_cls == REAL_WORKER:
            # a class of its own for each engine, since vLLM adds the extension of an engine to the class
            name = f"StandInWorker{next(_engines)}"
            globals()[name] = type(name, (StandInWorker,), {})
            vllm_config.parallel_config.worker_cls = f"stand_in.{name}"

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False


platforms._current_platform = StandInPlatform()
torch.cuda.get_device_properties = lambda *_, **__: types.SimpleNamespace(
    gcnArchName="gfx90a:sramecc+:xnack-", total_memory=DIE_MEMORY, multi_processor_count=110)

import vllm.distributed.parallel_state as parallel_state  # noqa: E402
import vllm.v1.sample.rejection_sampler as rejection_sampler  # noqa: E402
from vllm.forward_context import get_forward_context  # noqa: E402
from vllm.v1.kv_cache_interface import FullAttentionSpec  # noqa: E402
from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # noqa: E402
from vllm.v1.worker.gpu_worker import Worker  # noqa: E402


# ---- clock ----

class Clock:
    """A timer that only the stand-in moves. cost(positions, requests) and layer_ms are in ms."""

    def __init__(self) -> None:
        self.now = 0.0
        self.cost: Callable[[int, int], float] = lambda positions, requests: 23.0 + 0.115 * positions
        self.draft_cost: Callable[[int, int], float] = lambda positions, requests: 10.0
        self.step_cost: Callable[[Any, bool], float] | None = None
        self.layer_ms = 0.9

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1000.0


CLOCK = Clock()


# ---- the kernel that compares drafts with the best tokens (v1/sample/rejection_sampler.py:433) ----

class GreedyKernel:
    def __getitem__(self, size: Any) -> Callable:
        return self.compare

    @staticmethod
    def compare(output: torch.Tensor, ends: torch.Tensor, drafts: torch.Tensor, best: torch.Tensor, bonus: torch.Tensor,
                is_greedy: Any, max_spec_len: int, num_warps: int) -> None:
        start = 0
        drafted, wanted, extra = drafts.tolist(), best.tolist(), bonus.flatten().tolist()
        for row, end in enumerate(ends.tolist()):
            for place in range(start, end):
                output[row, place - start] = wanted[place]
                if drafted[place] != wanted[place]:
                    break
            else:
                output[row, end - start] = extra[row]
            start = end


rejection_sampler.rejection_greedy_sample_kernel = GreedyKernel()


# ---- the model ----

MIX = np.uint64(0x9E3779B97F4A7C15)


def mixed(values: np.ndarray) -> np.ndarray:
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


class StandInModel:
    """differs: this model gives another token than the target at about one position in `differs`; 0 for the target."""

    def __init__(self, differs: int, clock: Clock, is_draft: bool | None = None) -> None:
        self.differs, self.clock = differs, clock
        self.is_draft = bool(differs) if is_draft is None else is_draft
        self.cells = np.zeros((0, 3), dtype=np.uint64)  # token, place, sum over the cells up to this one
        self.positions_seen: list[int] = []

    def __call__(self, input_ids: torch.Tensor, positions: torch.Tensor, **_: Any) -> torch.Tensor:
        batch = get_forward_context().attn_metadata["layer"]
        total = batch.positions
        tokens, places = input_ids[:total].numpy().astype(np.uint64), positions[:total].numpy().astype(np.uint64)
        self.cells[batch.slots[:total], :2] = np.stack([tokens, places], axis=1)
        hidden = torch.zeros((input_ids.shape[0], 2), dtype=torch.float32)
        index = np.arange(batch.lengths.max(initial=0), dtype=np.uint64)
        for row, length in enumerate(batch.lengths.tolist()):
            first, end = int(batch.starts[row]), int(batch.starts[row + 1])
            blocks = batch.blocks[row, :(length + BLOCK - 1) // BLOCK]
            slots = (blocks[:, None].astype(np.int64) * BLOCK + np.arange(BLOCK)).reshape(-1)[:length]
            seen = self.cells[slots]
            with np.errstate(over="ignore"):
                sums = np.cumsum(mixed(seen[:, 0] * MIX + seen[:, 1] * np.uint64(1_000_003) + index[:length]))
                new = slots[length - (end - first):]
                self.cells[new, 2] = seen[length - (end - first):, 2] = sums[length - (end - first):]
                state = mixed(np.cumsum(mixed(seen[:, 2] + index[:length])))[length - (end - first):]
            token = FIRST_WORD + (state >> np.uint64(20)) % np.uint64(VOCABULARY - FIRST_WORD)
            token[(state >> np.uint64(8)) % np.uint64(END_ONE_IN) == 0] = END_TOKEN
            if self.differs:
                other = (state >> np.uint64(40)) % np.uint64(self.differs) == 0
                token[other] = FIRST_WORD + (token[other] + np.uint64(1)) % np.uint64(VOCABULARY - FIRST_WORD)
            hidden[first:end, 0] = torch.from_numpy(token.astype(np.float32))
        self.positions_seen.append(total)
        if self.clock.step_cost is not None:
            self.clock.advance(self.clock.step_cost(batch, self.is_draft))
        else:
            cost = self.clock.draft_cost if self.is_draft else self.clock.cost
            self.clock.advance(cost(total, len(batch.lengths)))
        return hidden

    def compute_logits(self, hidden: torch.Tensor, _: Any) -> torch.Tensor:
        """The best token has logit 0, the next word -1, the one behind it -2 and so on."""
        self.clock.advance(self.clock.layer_ms)
        words = torch.arange(VOCABULARY, dtype=torch.float32)
        return -((words[None, :] - hidden[:, :1]) % VOCABULARY)


class Batch(types.SimpleNamespace):
    """positions, slots, blocks, lengths, starts of one forward pass"""


class BatchBuilder:
    """Takes from the batch of the runner what the attention would take (v1/attention/backends/triton_attn.py)."""

    def __init__(self, runner: GPUModelRunner) -> None:
        self.runner = runner

    def reorder_batch(self, input_batch: Any, scheduler_output: Any) -> bool:
        return False

    def use_cascade_attention(self, *_: Any, **__: Any) -> bool:
        return False

    def build(self, num_reqs: int, num_actual_tokens: int, max_query_len: int, common_prefix_len: int,
              common_attn_metadata: Any) -> Batch:
        table = self.runner.input_batch.block_table[0]
        return Batch(positions=num_actual_tokens, slots=table.slot_mapping_np[:num_actual_tokens].copy(),
                     blocks=table.get_cpu_tensor()[:num_reqs].numpy(),
                     lengths=common_attn_metadata.seq_lens.numpy().copy(),
                     starts=common_attn_metadata.query_start_loc.numpy().copy())


# ---- the worker ----

class StandInWorker(Worker):
    """The worker of vLLM on the CPU. What the scheduler sends goes through pickle first, as it does for two GPUs."""

    def init_device(self) -> None:
        self.device = torch.device("cpu")
        parallel_state._PP = types.SimpleNamespace(is_first_rank=True, is_last_rank=True, ranks=[0], world_size=1, destroy=lambda: None)
        parallel_state._TP = types.SimpleNamespace(is_first_rank=self.rank == 0, is_last_rank=True, ranks=[0], world_size=1, destroy=lambda: None)
        self.model_runner = GPUModelRunner(self.vllm_config, self.device)
        self.model_runner._sync_device = lambda: None

    def load_model(self) -> None:
        cfg = self.model_config.hf_config
        differs = int(getattr(cfg, "stand_in_differs", 0))
        is_draft = getattr(cfg, "stand_in_is_draft", None)
        self.model_runner.model = StandInModel(differs, CLOCK, None if is_draft is None else bool(is_draft))

    def get_kv_cache_spec(self) -> dict:
        return {"layer": FullAttentionSpec(BLOCK, 4, 64, torch.bfloat16, False)}

    def determine_available_memory(self) -> int:
        """num_gpu_blocks_override if it is given (this version of vLLM prints it and does not use it), else as many cache
        blocks as the 7B target gets (28 layers of 4 heads of 128 in 16 bits, weights and the rest 16 GB) or the 1.5B draft
        model (2 heads, 5 GB)."""
        page = self.get_kv_cache_spec()["layer"].page_size_bytes
        if self.cache_config.num_gpu_blocks_override is not None:
            return self.cache_config.num_gpu_blocks_override * page
        heads, rest = (2, 5) if self.model_runner.model.is_draft else (4, 16)
        memory = self.cache_config.gpu_memory_utilization * DIE_MEMORY - rest * 2**30
        blocks = int(memory // (28 * 2 * heads * 128 * 2 * BLOCK))
        return max(blocks, 4096) * page

    def initialize_from_config(self, kv_cache_config: Any) -> None:
        runner = self.model_runner
        runner.kv_cache_config = kv_cache_config
        runner.attn_metadata_builders = [BatchBuilder(runner)]
        runner.model.cells = np.zeros((kv_cache_config.num_blocks * BLOCK, 3), dtype=np.uint64)

    def compile_or_warm_up_model(self) -> None:
        pass

    def execute_model(self, scheduler_output: Any) -> Any:
        return self.model_runner.execute_model(pickle.loads(pickle.dumps(scheduler_output)))


# ---- a folder that looks like a model ----

CHAT_TEMPLATE = ("{% for message in messages %}{{ 'role ' + message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}"
                 "{% if add_generation_prompt %}{{ 'role assistant ' }}{% endif %}")


def model_folder(place: Path, differs: int = 0, is_draft: bool | None = None) -> Path:
    """Writes the settings and the tokenizer of a stand-in model, without weights. One word is one token."""
    draft_flag = bool(differs) if is_draft is None else is_draft
    tag = f"stand-in-draft-{differs}" if draft_flag else "stand-in-target"
    folder = place / tag
    folder.mkdir(parents=True, exist_ok=True)
    config = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "vocab_size": VOCABULARY, "hidden_size": 64,
              "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4,
              "max_position_embeddings": 32768, "torch_dtype": "bfloat16", "eos_token_id": END_TOKEN, "bos_token_id": 1,
              "tie_word_embeddings": False, "stand_in_differs": differs, "stand_in_is_draft": draft_flag}
    words = ["<unk>", "<s>", "</s>", "role", "system", "user", "assistant", "Summary:", "<a>", "<b>"]
    words += [f"w{i}" for i in range(VOCABULARY - len(words))]
    special = [{"id": i, "content": words[i], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
                "special": True} for i in range(3)]
    tokenizer = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": special, "normalizer": None,
                 "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
                 "post_processor": None,
                 "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never"},
                 "model": {"type": "WordLevel",
                           "vocab": {(word if i < 3 else "\u2581" + word): i for i, word in enumerate(words)},
                           "unk_token": "<unk>"}}
    settings = {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "</s>", "bos_token": "<s>", "unk_token": "<unk>",
                "pad_token": "</s>", "model_max_length": 32768, "chat_template": CHAT_TEMPLATE,
                "clean_up_tokenization_spaces": False}
    for name, content in (("config.json", config), ("tokenizer.json", tokenizer), ("tokenizer_config.json", settings)):
        (folder / name).write_text(json.dumps(content), encoding="utf-8")
    return folder


def articles(seed: int = 1) -> Iterator[str]:
    """Texts without end, as long as news articles, all different."""
    rng = np.random.default_rng(seed)
    while True:
        yield " ".join(f"w{i}" for i in rng.integers(0, VOCABULARY - FIRST_WORD, 700))


def questions(count: int, seed: int = 2) -> list[str]:
    """Prompts of 60 to 160 words."""
    rng = np.random.default_rng(seed)
    return [" ".join(f"w{i}" for i in rng.integers(0, VOCABULARY - FIRST_WORD, rng.integers(60, 160))) for _ in range(count)]


# ---- what check_timing.py and draft_timing.py load in a dry run ----

@functools.cache
def _place() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="s19-stand-in-")  # it goes when the process ends


def _folder(differs: int = 0, is_draft: bool | None = None) -> str:
    return str(model_folder(Path(_place().name), differs, is_draft))


def loop_pool_splits() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Synthetic GSM8K-sized splits (1,319 test + 7,473 train) for dry runs without reading HF datasets."""
    import s19_common as s19

    rng = np.random.default_rng(5200)
    def make(split: str, count: int) -> list[tuple[str, str]]:
        out = []
        for idx in range(count):
            length = int(rng.integers(80, 145))
            words = " ".join(f"w{i}" for i in rng.integers(0, VOCABULARY - FIRST_WORD, length))
            out.append((f"gsm8k-{split}-{idx}", words))
        return out
    return make("test", s19.POOL_TEST), make("train", s19.POOL_TRAIN)


def load_loop(args: Any, draft_differs: int = 18, *, set_clock: bool = True) -> Any:
    """Bench for placement_loop.py --dry-run. draft_differs=18 gives mean check tokens near 7.20 at g=8."""
    import placement_loop

    _one_process()
    if set_clock:
        scale = {"7b": 1.3, "14b": 2.0, "32b": 3.5}.get(getattr(args, "target", "7b"), 1.3)
        CLOCK.cost = lambda positions, requests, s=scale: s * (23.0 + 0.16 * positions)
        CLOCK.layer_ms = 0.9 * scale

    class StandInLoopBench(placement_loop.LoopBench):
        @staticmethod
        def found(models: Any) -> tuple[str, Path]:
            return _folder(0, False), Path(_folder(0, False))

        def draft_found(self) -> tuple[str, Path]:
            return _folder(draft_differs, True), Path(_folder(draft_differs, True))

        def load_raw_splits(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
            return loop_pool_splits()

        def verify_part_sha256(self, seed: int, part: list[tuple[str, str]]) -> None:
            pass  # synthetic dry-run prompts do not have the real GSM8K sha256

    return StandInLoopBench(args.target, args.check, args.draft_mode, args.none_mode, getattr(args, "target_process", "same"))


class Parts:
    """Replaces what a bench takes from the cluster: weights, dataset and the draft model of the agreement."""

    @staticmethod
    def found(models: Any) -> tuple[str, Path]:
        return _folder(), Path(_folder())

    def question_prompts(self) -> list[str]:
        return questions(64)

    def articles(self) -> Iterator[str]:
        return articles()

    def draft(self, context: list[int], answer: list[int]) -> list[int]:
        return [token if (place + len(context)) % 9 else FIRST_WORD for place, token in enumerate(answer)]


def _one_process() -> None:
    """A target on two GPUs runs as one process here."""
    import s18_common as sc

    sc.find_weights = lambda models, cache: Parts.found(models)
    sc.TARGETS = {name: sc.Target(target.models, 1, target.memory_share) for name, target in sc.TARGETS.items()}


def load_check(args: Any) -> Any:
    """The benches of check_timing.py with the stand-in model."""
    import check_timing

    _one_process()
    if args.check == "open":
        return type("StandInBench", (Parts, check_timing.OpenBench), {})(args.target, args.contexts,
                                                                         getattr(args, "target_process", "same"))
    return type("StandInBench", (Parts, check_timing.TodayBench), {})(args.target, args.contexts)


def load_draft(args: Any) -> Any:
    """The bench of draft_timing.py. The draft model gives another token than the target at one position in nine."""
    import draft_timing

    class StandInBench(Parts, draft_timing.DraftBench):
        def draft_found(self) -> tuple[str, Path]:
            return _folder(9), Path(_folder(9))

    _one_process()
    return StandInBench(*draft_timing.bench_arguments(args))
