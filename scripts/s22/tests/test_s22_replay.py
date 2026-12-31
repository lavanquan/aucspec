"""Tests of the files of a replay, from a dry run with small random models. Every file is computed anew here, on another way where there is one.

Wrong copies of replay_heads.py go through the same checks, which must fail."""

from __future__ import annotations

import csv
import dataclasses
import gzip
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT.parent / "s19/tests")]
import s22_common as s22  # noqa: E402
from s19_tools import altered, rejects  # noqa: E402

import torch  # noqa: E402

import head_model as hm  # noqa: E402
import replay_heads  # noqa: E402
import stand_in_heads  # noqa: E402
import target_states  # noqa: E402

CHANGED = {0: 5, 1: 0, 3: 9, 20: 2}      # answer -> place of a recorded token that the target did not choose


@pytest.fixture(scope="module", autouse=True)
def answers():
    """The recorded answers of the stand-in, of which four have one other token, so that not every gap is 0."""
    usual = stand_in_heads.StandInSource.answers
    found = usual(stand_in_heads.StandInSource("7b"))
    for number, place in CHANGED.items():
        tokens = list(found[number].tokens)
        tokens[place] = 3 + (tokens[place] + 100) % 290
        found[number] = dataclasses.replace(found[number], tokens=tuple(tokens))
    stand_in_heads.StandInSource.answers = lambda self: found
    yield found
    stand_in_heads.StandInSource.answers = usual


def rows_of(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def run(tmp_path, module=replay_heads, name="run") -> Path:
    folder = tmp_path / name
    folder.mkdir()
    assert module.main(["--target", "7b", "--out-dir", str(folder), "--dry-run"]) == 0
    assert (folder / "check.txt").read_text().splitlines()[0] == "DRY RUN OK"
    return folder


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    return run(tmp_path_factory.mktemp("replay"))


def check_target(folder: Path, answers) -> None:
    """Best token and gap at each place of the answers, from the whole model of transformers."""
    from transformers import AutoModelForCausalLM

    source = stand_in_heads.StandInSource("7b")
    model = AutoModelForCausalLM.from_pretrained(source.folder, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    rows, large = rows_of(folder / "target.csv.gz"), 0
    assert [(int(r["prompt"]), int(r["pos"]), int(r["recorded_token_id"])) for r in rows] == [
        (a.prompt, place, token) for a in answers for place, token in enumerate(a.tokens)]
    for answer, prompt in zip(answers, source.prompts()):
        if answer.prompt > 24:
            break
        with torch.inference_mode():
            logits = model(torch.tensor([prompt + list(answer.tokens)])).logits[0, len(prompt) - 1:-1].float()
        for row in (r for r in rows if int(r["prompt"]) == answer.prompt):
            one = logits[int(row["pos"])]
            wanted = float(one.max() - one[int(row["recorded_token_id"])])
            assert abs(float(row["gap"]) - wanted) < 0.05 and one[int(row["best_token_id"])] == one.max(), (row, wanted)
            large += wanted > 0.2
    assert large >= len(CHANGED)


def check_drafts(folder: Path, answers) -> None:
    """The starts, and each version of the two saved answers: from the states of its own layers, by the kind of its wiring."""
    rows = rows_of(folder / "drafts.csv.gz")
    found: dict[tuple, list] = {}
    for row in rows:
        found.setdefault((row["drafter"], row["version"], int(row["prompt"])), []).append(
            (int(row["start"]), [int(row[f"t{i}"]) for i in range(1, 17)]))
    source, wanted = stand_in_heads.StandInSource("7b"), set()
    for answer in answers:
        for drafter in (*s22.heads_of("7b"), s22.CONTROL):
            for version in hm.VERSIONS if answer.prompt < 16 and drafter != s22.CONTROL else ("right",):
                wanted.add((drafter, version, answer.prompt))
                assert [start for start, _ in found[drafter, version, answer.prompt]] == list(range(1, len(answer.tokens)))
    assert set(found) == wanted
    embedding, prompts = target_states.embedding_of(source.folder), source.prompts()
    layers = stand_in_heads.LAYERS
    for name in s22.heads_of("7b"):
        tensors, shape, _ = hm.read_head(source.head_folders[name])
        head = hm.Head(shape, tensors, embedding, torch.bfloat16, "cpu")
        for number in (0, 1):
            text = prompts[number] + list(answers[number].tokens)
            (one,) = target_states.text_states(source.folder, [text], [range(layers)], "cpu", torch.bfloat16)
            starts = [len(prompts[number]) + start for start in range(1, len(answers[number].tokens))]
            for version, shift in (("right", 0), ("layers_lower", -1), ("layers_higher", 1), ("token_not_shifted", 0),
                                   ("feedback_after_norm", 0), ("map_absolute", 0), ("residual_after_norm", 0)):
                states = torch.cat([one.states[layer + shift] for layer in (2, layers // 2, layers - 3)], dim=-1)
                chains = hm.replay(head, states, text, starts, 16, "right" if shift else version)
                assert [chain for _, chain in found[name, version, number]] == chains, (name, version, number)
                assert (version == "right") == (chains == [chain for _, chain in found[name, "right", number]]), (name, version)


def test_the_files_of_a_replay(good, answers):
    check_target(good, answers)
    check_drafts(good, answers)


@pytest.mark.parametrize("check, edit", [
    (check_drafts, ("enumerate(drafts, 1)]", "enumerate(drafts, 0)]")),
    (check_drafts, ("feature_input(one.states, layers, version)", 'feature_input(one.states, layers, "right")')),
    (check_drafts, ("text, starts_of(answer),\n", "text, [start - 1 for start in starts_of(answer)],\n")),
    (check_target, ("before = answer.prompt_tokens - 1 ", "before = answer.prompt_tokens - 2 "))],
    ids=["starts from 0", "right layers in every version", "starts one place too early", "gap of the place before"])
def test_a_wrong_replay_is_seen(tmp_path, answers, check, edit):
    rejects(check, run(tmp_path, altered(replay_heads, edit)), answers)
