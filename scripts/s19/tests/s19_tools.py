"""What the tests of this kit share: engines with the stand-in model, and altered copies of a module.

A must-fail test runs the same check on an altered copy of the code. An altered copy that still passes means that the
check sees nothing."""

from __future__ import annotations

import functools
import inspect
import itertools
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

KIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT_DIR))

import stand_in  # noqa: E402  (before vLLM)
import numpy as np  # noqa: E402
import open_answer  # noqa: E402
import pytest  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.engine.logprobs import LogprobsProcessor  # noqa: E402

MODELS = Path(tempfile.mkdtemp(prefix="s19-models-"))
_count = itertools.count()


def altered(module: types.ModuleType, *changes: tuple[str, str]) -> types.ModuleType:
    """A copy of the module with these replacements in its source, each of which must be found exactly once."""
    source = Path(module.__file__).read_text(encoding="utf-8")
    for old, new in changes:
        assert source.count(old) == 1, f"{source.count(old)} places for {old!r}"
        source = source.replace(old, new)
    name = f"{module.__name__}_altered_{next(_count)}"
    source = source.replace('"open_answer.', f'"{name}.')
    path = MODELS / f"{name}.py"  # a real file, since vLLM reads the source of the functions of a worker
    path.write_text(source, encoding="utf-8")
    copy = types.ModuleType(name)
    copy.__file__ = str(path)
    sys.modules[name] = copy
    exec(compile(source, str(path), "exec"), copy.__dict__)
    return copy


def altered_function(function: Any, *changes: tuple[str, str]) -> Any:
    """The same for one function of vLLM."""
    source = inspect.cleandoc("\n" + inspect.getsource(function))
    for old, new in changes:
        assert source.count(old) == 1, f"{source.count(old)} places for {old!r}"
        source = source.replace(old, new)
    names = dict(function.__globals__)
    exec(compile(source, function.__name__, "exec"), names)
    return names[function.__name__]


def rejects(check: Any, *arguments: Any) -> None:
    """The check of a test must fail for the altered copy. The reason is printed, since it may be the wrong one."""
    with pytest.raises(AssertionError) as caught:
        check(*arguments)
    print(f"must fail, and failed: {' '.join(str(caught.value).split())[:230]}")


_vllm = [(owner, name, getattr(owner, name)) for owner, name in ((KVCacheManager, "get_computed_blocks"),
                                                                 (LogprobsProcessor, "_update_prompt_logprobs"))]


def untouched_vllm() -> None:
    """Takes back the changes that today's check makes once for a process."""
    for owner, name, function in _vllm:
        setattr(owner, name, function)


def engine(module: types.ModuleType | None = open_answer, *, differs: int = 0, **more: Any) -> LLM:
    """An engine with the stand-in model. module: whose scheduler and worker it has; None for an untouched engine."""
    arguments = dict(model=str(stand_in.model_folder(MODELS, differs)), max_model_len=4096, generation_config="vllm",
                     gpu_memory_utilization=0.70, max_logprobs=5, enable_prefix_caching=True)
    compare = more.pop("compare", True)
    if module is not None:
        arguments = module.engine_arguments(arguments, compare)
    return LLM(**{**arguments, **more})


def answers(module: types.ModuleType = open_answer, **more: Any) -> Any:
    return module.OpenAnswers(engine(module, **more))


@functools.lru_cache(maxsize=None)
def untouched(differs: int) -> LLM:
    return engine(None, differs=differs, enable_prefix_caching=False)


@functools.lru_cache(maxsize=None)
def _ordinary(prompt: tuple[int, ...], limit: int, ignore_eos: bool, differs: int) -> tuple[int, ...]:
    params = SamplingParams(temperature=0.0, max_tokens=limit, ignore_eos=ignore_eos)
    out = untouched(differs).generate([{"prompt_token_ids": list(prompt)}], params, use_tqdm=False)
    return tuple(out[0].outputs[0].token_ids)


def ordinary(prompt: list[int], limit: int, ignore_eos: bool = True, differs: int = 0) -> list[int]:
    """The answer that an untouched engine writes, one token in each step."""
    return list(_ordinary(tuple(prompt), limit, ignore_eos, differs))


def prompts(count: int, length: int | None = None, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [rng.integers(stand_in.FIRST_WORD, stand_in.VOCABULARY, length or int(rng.integers(90, 130))).tolist()
            for _ in range(count)]


def another(token: int) -> int:
    """A token that is not this one and not the end token."""
    return stand_in.FIRST_WORD + (token + 1) % (stand_in.VOCABULARY - stand_in.FIRST_WORD)


def drafted(truth: list[int], have: int, count: int, right: int) -> list[int]:
    """`count` drafts behind the first `have` tokens of the truth, of which the first `right` are right."""
    return [truth[have + i] if i < right else another(truth[have + i]) for i in range(count)]


def model_of(found: Any) -> stand_in.StandInModel:
    return found.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model


def free_blocks(found: Any) -> int:
    return found.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
