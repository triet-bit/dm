"""Dependency-gated Compact Plan02 entrypoint; no batch runs by default."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from instacart_mining.evaluation.plan02_runner import Experiment, digest, make_toy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Execute an explicit stage, or a wholly synthetic smoke workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["preflight", "pca", "lock", "pilot", "tendency", "null", "report", "smoke"],
    )
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/compact/plan02/run")
    parser.add_argument("--selection", type=Path)
    parser.add_argument(
        "--authorize-batch",
        action="store_true",
        help="Operator confirms coordinator resource authorization for this stage",
    )
    args = parser.parse_args()
    if args.stage == "smoke":
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Smoke requires a fresh output directory")
        upstream = make_toy(args.output / "synthetic_inputs")
        # Fixtures are sibling inputs, never production upstream; output remains separate.
        run = Experiment(upstream, args.output / "results", toy=True)
        run.preflight()
        run.pca()
        registry = json.loads((run.output / "representation_registry.json").read_text())
        selection = args.output / "synthetic_lock.json"
        selection.write_text(
            json.dumps(
                dict(
                    status="approved",
                    registry_sha256=digest(registry),
                    representations=["baseline"],
                    rationale="Synthetic integration only",
                )
            )
        )
        run.lock(selection)
        run.pilot()
        run.tendency()
        run.nulls()
        run.report()
        print(json.dumps(dict(status="smoke_complete", output=str(run.output))))
        return
    if args.upstream is None:
        parser.error("--upstream published manifest required; production dependency gate")
    run = Experiment(args.upstream, args.output, authorize_batch=args.authorize_batch)
    if args.stage == "lock":
        if args.selection is None:
            parser.error("--selection approved registry-bound B2 decision required")
        result = run.lock(args.selection)
    elif args.stage == "null":
        result = run.nulls()
    else:
        result = getattr(run, args.stage)()
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
