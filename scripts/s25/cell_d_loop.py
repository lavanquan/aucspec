#!/usr/bin/env python3
"""Cell D (M3) wrapper around scripts/s19/placement_loop.py for stateless verifier drafts up to 16.

Runs ordinary decoding (`none`), server-side 1.5B drafting (`server4`, `server8`, `server12`),
and fast-client 1.5B drafting (`clients8`, `clients12`, `clients16`) under the stateless verifier
(`--check today --arms all`) on 7B at 64 clients, rotating arm order by seed as in s19.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
EXTRA_PATHS = [
    str(KIT_DIR),
    str(REPO_ROOT / "legacy" / "src"),
    *(str(KIT_DIR.parent / name) for name in ("s19", "s18")),
]
sys.path[:0] = EXTRA_PATHS
os.environ["PYTHONPATH"] = os.pathsep.join([*EXTRA_PATHS, *filter(None, [os.environ.get("PYTHONPATH")])])

import s19_common as s19  # noqa: E402
import s25_common as s25  # noqa: E402
import placement_loop as pl  # noqa: E402
import step_timing as st  # noqa: E402


def _cell_d_arms_for(check: str, clients: int, client_kind: str, seed: int, all_arms: bool = False) -> list[str]:
    base = list(s25.CELL_D_ARMS)
    start = (seed - s19.PILOT_SEED) % len(base)
    return base[start:] + base[:start]


def _cell_d_resolve_accepted(args):
    return s19.AcceptedCheck(target=args.target, check="today", none="same_engine", draft="open_answers")


def install_patches() -> None:
    # Ensure native_tail >= max_drafts + 1 = 17 from engine startup
    st.DRAFTS = 16
    s19.arms_for = _cell_d_arms_for
    pl.resolve_accepted = _cell_d_resolve_accepted


def main(argv: list[str] | None = None) -> int:
    install_patches()
    return pl.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
