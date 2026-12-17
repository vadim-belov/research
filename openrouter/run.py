#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys

from mumbo.pipeline import Pipeline


STAGES = ("vocab", "items", "describe", "guess", "judge", "stats", "all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Mumbo-Jumbo 300-word experiment: vocab → items → describe → guess → judge → stats"
        )
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=STAGES,
        help="Pipeline stage to run (default: all). Completed JSON artifacts are skipped.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    pipeline = Pipeline()
    stage = args.stage
    if stage == "all":
        pipeline.run_all()
    elif stage == "vocab":
        pipeline.stage_vocab()
    elif stage == "items":
        pipeline.stage_items()
    elif stage == "describe":
        pipeline.stage_describe()
    elif stage == "guess":
        pipeline.stage_guess()
    elif stage == "judge":
        pipeline.stage_judge()
    elif stage == "stats":
        pipeline.stage_stats()
    else:
        parser.error(f"Unknown stage: {stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
