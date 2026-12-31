"""A target with the stand-in model in a worker process, as vLLM starts it with the "mp" option, beside a draft model in the main
program. Prints one JSON object: the processes, and the tokens of the same checks with and without the worker process.

A program of its own, since the worker is a fork of it. No GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "s19" / "tests"))
import s19_tools as tools  # noqa: E402  (before vLLM)

import check_timing as ch  # noqa: E402
import stand_in  # noqa: E402


def checks(answers) -> dict:  # noqa: ANN001
    """Three answers, of which one skips every second step. Each check has drafts that are right, wrong, or right in part."""
    texts = {name: prompt for name, prompt in enumerate(tools.prompts(3))}
    truth = {name: prompt + tools.ordinary(prompt, 60) for name, prompt in texts.items()}
    have = {}
    for name, prompt in texts.items():
        answers.ask(name, prompt, 40, ignore_eos=True)
    for name, (tokens, _, _) in answers.step({}).items():
        have[name] = len(texts[name]) + len(tokens)
        texts[name] = texts[name] + tokens
    for call in range(6):
        names = [name for name in answers.open if name or call % 2 == 0]
        drafts = {name: tools.drafted(truth[name], have[name], 5, right=(call + name) % 6) for name in names}
        for name, (tokens, _, _) in answers.step(drafts).items():
            have[name] += len(tokens)
            texts[name] = texts[name] + tokens
    return {"tokens": texts, "right": all(text == truth[name][:len(text)] for name, text in texts.items())}


def main() -> None:
    stand_in.START_WORKERS = True
    target = tools.answers(**ch.OWN_PROCESS)
    draft = tools.answers(differs=9, compare=False)
    found = checks(target)
    processes = ch.processes_of("target", target.llm, draft.llm)
    print(json.dumps({"processes": processes, "problems": ch.process_problems(processes),
                      "right": found["right"], "same": found == checks(tools.answers())}))


if __name__ == "__main__":
    main()
