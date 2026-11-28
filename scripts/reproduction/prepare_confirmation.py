#!/usr/bin/env python3
"""Prepare the matched-budget confirmation campaign without launching jobs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mimicx.experiments import motion_study as study
from mimicx.experiments import motion_study_confirmation as confirmation


def prepare_confirmation(manifest: Path, runtime: Path, output: Path) -> dict:
    raw_runtime = study.read(runtime.expanduser())
    if any(key in raw_runtime for key in confirmation.CONTRACT_FIELDS):
        raise ValueError("Provide the unfrozen runtime JSON, not a campaign's prepared runtime.")

    # Normalize relative paths against the original runtime before copying it.
    campaign = study._build_campaign(manifest, runtime)
    record = confirmation._record(campaign)
    output = output.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    freeze_path = output / "freeze.json"
    runtime_path = output / "runtime.frozen.json"
    study.immutable_json(freeze_path, record)
    study.immutable_json(runtime_path, {
        **campaign["runtime"],
        "confirmation_contract": str(freeze_path),
        "confirmation_contract_sha256": study.digest(freeze_path),
    })
    prepared = study.prepare(manifest, runtime_path, output / "campaign")
    return {
        "campaign": str(output / "campaign" / "campaign.json"),
        "prepared_jobs": len(prepared["jobs"]),
        "executed_jobs": 0,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    try:
        result = prepare_confirmation(args.manifest, args.runtime, args.output)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Preparation failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
