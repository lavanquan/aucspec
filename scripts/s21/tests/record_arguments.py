"""What each line of a list would give to vLLM: record_arguments.py REPO, lines `script<TAB>arguments` on the standard input.

Runs the main function of each script of REPO up to the loading of the models, with a recorder in the place of vLLM. Prints one
JSON list for each line. REPO may be an earlier state of the repository."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

REPO = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(REPO / "scripts" / "s19"), str(REPO / "scripts" / "s18")]
import stand_in  # noqa: E402,F401  (before vLLM)
import vllm  # noqa: E402

import batched_scores  # noqa: E402
import check_timing  # noqa: E402
import draft_timing  # noqa: E402
import open_answer  # noqa: E402
import placement_loop  # noqa: E402
from edge_specsim import target_client  # noqa: E402

for module in (check_timing, draft_timing, open_answer, placement_loop, target_client):
    assert Path(module.__file__).is_relative_to(REPO), module.__file__
given: list[dict] = []


def recorder(kind: str):  # noqa: ANN201
    def record(**arguments):  # noqa: ANN003, ANN202
        given.append({"kind": kind, **json.loads(json.dumps(arguments))})
        return MagicMock()
    return record


def load_both(args, folder, bench, *rest, **more) -> int:  # noqa: ANN001, ANN002, ANN003
    bench.load_target()
    bench.load_draft()
    return 0


vllm.LLM = target_client.LLM = recorder("LLM")
target_client.VLLMCandidateVerifier = recorder("VLLMCandidateVerifier")
open_answer.OpenAnswers = open_answer.InputRecorder = batched_scores.BatchedScores = batched_scores.runner_of = MagicMock()
check_timing.od.VllmEngine.around = MagicMock()
check_timing.sc.find_weights = lambda models, cache: (models[0], Path("/weights/found"))
placement_loop.run_placement_loop = load_both
check_timing.execute = lambda args, name, load, *rest: load() and 0

out = []
for line in sys.stdin.read().splitlines():
    script, arguments = line.split("\t")
    given.clear()
    main = {"check_timing.py": check_timing, "draft_timing.py": draft_timing, "placement_loop.py": placement_loop}[Path(script).name].main
    with tempfile.TemporaryDirectory() as folder:
        main([*arguments.split(), "--out-dir", folder])
    out.append(list(given))
print("\nRESULT " + json.dumps(out))
