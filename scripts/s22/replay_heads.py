"""Replays recorded answers of one target through its draft heads.

  replay_heads.py --target 7b|14b|32b --out-dir DIR [--dry-run]

The 64 recorded answers stand in answers/. The target reads each prompt with its answer in one forward pass; its hidden states are kept.
Then each head drafts a chain of 16 tokens from every place of every answer, from the second token of the answer on. A chain sees the
true states and tokens before its start, and behind it only its own drafts. The ordinary draft model (Qwen2.5-1.5B-Instruct) drafts from
the same places through the same loop. On the first 16 answers each head also runs with six other wirings (head_model.py).

DIR must exist and be empty. Files:
  target.csv.gz          for each token of an answer: the recorded token, the best one of this forward pass, and the best logit minus that
                         of the recorded token
  heads.json             for each head: sha256, tensors left over or missing, whether shapes and token map are those of the head
  drafts.csv.gz          one row for each chain: drafter, version, prompt, start, t1 to t16. start is the place in the answer, from 0, of
                         the first drafted token
  saved_<prompt>.safetensors   for two answers: the states at the layers that a head reads and at their neighbours, the tokens, and the
                         embedding of the target for each token that occurs
  meta.json, check.txt   OK or PROBLEM in the first line

Models and heads run in 16 bits (bfloat16). The files are written after each part, so a run that is stopped leaves what it has.
Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if it did not start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s22_common as s22  # noqa: E402
import replay_rows  # noqa: E402

import ordinary_decoding as od  # noqa: E402

s19, sc = s22.s19, s22.s19.sc
PARTS = {"7b": 1, "14b": 1, "32b": 2}       # in how many parts the target is loaded; the 32B target does not fit on one GPU
OTHER_VERSIONS_ANSWERS = 16
SAVED = (0, 1)
SEED = 5200


# ---- the ordinary draft model in the same loop ----

class ModelChains:
    """An ordinary model as a drafter for head_model.chains. All starts are read in one line of tokens behind the text: a mask lets a
    start see the text before it and its own drafts."""

    def __init__(self, model: Any) -> None:
        self.model, self.device = model, model.device

    def _read(self, tokens: Any, places: Any, seen: Any) -> Any:
        import torch

        there, dtype = self.cache.get_seq_length(), self.model.dtype
        # numbers and not true or false, which transformers refuses on a GPU: 0 is seen
        mask = torch.zeros(seen.shape, dtype=dtype, device=seen.device).masked_fill(~seen, torch.finfo(dtype).min)
        out = self.model(input_ids=tokens[None], position_ids=places[None], attention_mask=mask[None, None], past_key_values=self.cache,
                         cache_position=torch.arange(there, there + len(tokens), device=self.device), use_cache=True)
        return out.logits[0]

    def begin(self, tokens: Sequence[int], starts: Sequence[int]) -> Any:
        import torch
        from transformers import DynamicCache

        self.cache = DynamicCache()
        count = max(starts)
        places = torch.arange(count, device=self.device)
        logits = self._read(torch.tensor(list(tokens[:count]), device=self.device), places, places[None, :] <= places[:, None])
        self.at = torch.tensor(list(starts), device=self.device) - 1            # the last known place of each start
        self.seen = places[None, :] <= self.at[:, None]
        return logits[self.at]

    @staticmethod
    def token(logits: Any) -> Any:
        return logits.argmax(-1)

    def go_on(self, drafted: Any) -> Any:
        import torch

        self.at = self.at + 1
        self.seen = torch.cat((self.seen, torch.eye(len(drafted), dtype=torch.bool, device=self.device)), dim=1)
        return self._read(drafted, self.at, self.seen)


# ---- where models, prompts and heads come from ----

class Source:
    """On the cluster. stand_in_heads.py has the same parts with small random models."""

    device = "cuda:0"

    def __init__(self, target: str) -> None:
        self.target = target
        self.folder = self._found(sc.TARGETS[target].models)
        self.draft_folder = self._found((sc.DRAFT_MODEL,))
        self.head_folders = {name: s22.heads_dir() / name for name in s22.heads_of(target)}

    @staticmethod
    def _found(models: tuple[str, ...]) -> Path:
        found = sc.find_weights(models, os.environ.get("HF_HUB_CACHE"))
        if isinstance(found, list):
            raise RuntimeError("; ".join(found))
        return found[1]

    def head_problem(self, name: str) -> str | None:
        return s22.head_problem(name, self.head_folders[name])

    def answers(self) -> list[s22.Answer]:
        return s22.recorded_answers(self.target)

    def prompts(self) -> list[list[int]]:
        """The 64 prompts as token ids with the chat template, as in the run that gave the answers. The catalog has a known sha256."""
        import edge_specsim.target_client  # noqa: F401  (as in the earlier runs, before transformers is used)
        from agreement_by_position import load_catalog
        from transformers import AutoTokenizer

        run = sc.Run(sc.NATURAL, 64, SEED)
        split, seed, count = run.catalog
        texts = [s.prompt for s in load_catalog(dict(od.read_config()["dataset"], seed=seed), split, count)]
        if problem := sc.catalog_problem(run, texts):
            raise RuntimeError(problem)
        tokenizer = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        return [list(tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True))
                for text in texts[:s22.PROMPTS]]


def texts_of(answers: Sequence[s22.Answer], prompts: Sequence[list[int]]) -> list[list[int]]:
    """Prompt and answer. The length of each prompt must be that of the run that gave the answer."""
    if len(prompts) != len(answers):
        raise RuntimeError(f"{len(prompts)} prompts for {len(answers)} answers")
    for answer, prompt in zip(answers, prompts):
        if len(prompt) != answer.prompt_tokens:
            raise RuntimeError(f"prompt {answer.prompt} has {len(prompt)} tokens, {answer.prompt_tokens} in the recorded run")
    return [prompt + list(answer.tokens) for answer, prompt in zip(answers, prompts)]


# ---- the replay ----

class Replay:
    def __init__(self, source: Any, folder: Path) -> None:
        self.source, self.folder = source, folder
        self.rows: list[tuple[str, str, int, int, list[int]]] = []
        self.reports: dict[str, dict] = {}
        self.problems: list[str] = []

    def run(self) -> None:
        import torch
        from head_model import SHIFT, VERSIONS, Head, chains, feature_input, is_right, layers_read, read_head, replay
        from target_states import config_of, embedding_of, text_states

        source, device, dtype = self.source, self.source.device, torch.bfloat16
        self.answers = answers = source.answers()
        texts = texts_of(answers, source.prompts())
        layers = config_of(source.folder).num_hidden_layers
        read = layers_read(layers)
        around = sorted({i + shift for i in read for shift in (0, *SHIFT.values())})
        keep = [around if place < OTHER_VERSIONS_ANSWERS else read for place in range(len(texts))]
        found = text_states(source.folder, texts, keep, device, dtype, PARTS[source.target])
        self._write_target(answers, found)
        bad = [answers[place].prompt for place, one in enumerate(found) if not all(torch.isfinite(s).all() for s in one.states.values())]
        if bad:
            self.problems.append(f"the states of the prompts {bad} are not finite")

        def starts_of(answer: s22.Answer) -> list[int]:
            return [answer.prompt_tokens + start for start in range(1, len(answer.tokens))]

        def keep_chains(drafter: str, version: str, answer: s22.Answer, drafts: list[list[int]]) -> None:
            self.rows += [(drafter, version, answer.prompt, start, chain) for start, chain in enumerate(drafts, 1)]

        embedding = embedding_of(source.folder)
        for name, head_folder in source.head_folders.items():
            print(f"head {name}", flush=True)
            if problem := source.head_problem(name):
                self.problems.append(f"head {name}: {problem}")
                self.reports[name] = {"problem": problem}
                self._write_heads()
                continue
            tensors, shape, report = read_head(head_folder)
            self.reports[name] = {"sha256": s22.sha256_of(head_folder / "model.safetensors"), **report}
            self._write_heads()
            if not is_right(report):
                self.problems.append(f"head {name}: its tensors are not those of a head with one layer; see heads.json")
                continue
            head = Head(shape, tensors, embedding, dtype, device)
            for version in VERSIONS:
                for answer, text, one in zip(answers, texts, found):
                    if version == "right" or answer.prompt < OTHER_VERSIONS_ANSWERS:
                        keep_chains(name, version, answer, replay(head, feature_input(one.states, layers, version), text, starts_of(answer),
                                                                  replay_rows.CHAIN, version))
                self._write_drafts()
            del head, tensors
        self._save(texts, found, embedding, layers)

        print(f"draft model {s22.CONTROL}", flush=True)
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(source.draft_folder, torch_dtype=dtype, attn_implementation="sdpa",
                                                     local_files_only=True).to(device).eval()
        drafter = ModelChains(model)
        for answer, text in zip(answers, texts):
            keep_chains(s22.CONTROL, "right", answer, chains(drafter, text, starts_of(answer), replay_rows.CHAIN))
        self._write_drafts()
        self.problems += self.missing()

    # -- files --

    def _write_target(self, answers: Sequence[s22.Answer], found: Sequence[Any]) -> None:
        rows = []
        for answer, one in zip(answers, found):
            before = answer.prompt_tokens - 1                       # the place whose output is the first token of the answer
            rows += [(answer.prompt, pos, token, one.best[before + pos], f"{one.gap[before + pos]:.6g}")
                     for pos, token in enumerate(answer.tokens)]
        replay_rows.write_rows(self.folder / "target.csv.gz", replay_rows.TARGET_COLUMNS, rows)

    def _write_heads(self) -> None:
        (self.folder / "heads.json").write_text(json.dumps(self.reports, indent=1) + "\n", encoding="utf-8")

    def _write_drafts(self) -> None:
        replay_rows.write_drafts(self.folder / "drafts.csv.gz", self.rows)

    def _save(self, texts: Sequence[list[int]], found: Sequence[Any], embedding: Any, layers: int) -> None:
        import torch
        from safetensors.torch import save_file

        for place in SAVED:
            prompt = self.answers[place].prompt
            tokens = sorted({*texts[place], *(t for _, version, p, _, chain in self.rows if p == prompt and version == "right" for t in chain)})
            save_file({**{f"state_{i}": s.contiguous() for i, s in found[place].states.items()},
                       "tokens": torch.tensor(texts[place]), "prompt_tokens": torch.tensor(self.answers[place].prompt_tokens),
                       "layers": torch.tensor(layers), "embedded_tokens": torch.tensor(tokens),
                       "embeddings": embedding[torch.tensor(tokens)].contiguous()},
                      str(self.folder / f"saved_{prompt}.safetensors"))

    def missing(self) -> list[str]:
        """Every chain that the run should have and does not have."""
        from collections import Counter

        from head_model import VERSIONS

        have = Counter((drafter, version, prompt) for drafter, version, prompt, _, _ in self.rows)
        problems = []
        for drafter in (*(name for name in self.source.head_folders if name not in self._refused()), s22.CONTROL):
            for version in VERSIONS if drafter != s22.CONTROL else ("right",):
                count = sum(have[drafter, version, a.prompt] != len(a.tokens) - 1 for a in self.answers
                            if version == "right" or a.prompt < OTHER_VERSIONS_ANSWERS)
                if count:
                    problems.append(f"{drafter}, {version}: the chains of {count} answers are not complete")
        return problems

    def _refused(self) -> set[str]:
        from head_model import is_right

        return {name for name, report in self.reports.items() if "problem" in report or not is_right(report)}


# ---- one run ----

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(sc.TARGETS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", help="with small random models on the processor")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    folder = od.checked_folder(args.out_dir)
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # the first words of check.txt until the run ends; a run that is killed keeps them
    s19.write_check(folder, ["the run did not end"], [], args.dry_run)
    around = od.surroundings()
    meta = {"target": args.target, "dry_run": args.dry_run, **around, "precision": "bfloat16", "chain": replay_rows.CHAIN,
            "prompt_set": s19.PROMPT_SET, "answers_sha256": s22.ANSWERS_SHA256[args.target],
            "answers_with_other_versions": OTHER_VERSIONS_ANSWERS}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    problems, notes = [], []
    (notes if args.dry_run else problems).extend(od.tree_problems(around["commit"], around["tree_clean"]))
    replay = None
    try:
        if args.dry_run:
            import stand_in_heads

            source = stand_in_heads.StandInSource(args.target)
        else:
            source = Source(args.target)
        replay = Replay(source, folder)
        replay.run()
    except Exception as exc:  # noqa: BLE001 - the reason must stand in check.txt, the whole trace in the log
        traceback.print_exc()
        problems.append(f"the run stopped: {od.last_line(exc)}")
    problems += replay.problems if replay else []
    s19.write_check(folder, problems, notes, args.dry_run)
    print(f"replay_{args.target}: {'PROBLEM' if problems else 'OK'}")
    return od.EXIT_PROBLEM if problems else 0


if __name__ == "__main__":
    sys.exit(main())
