"""Read-only preflight for the current Uni-Mol2 and BO model interfaces."""

from __future__ import annotations

import argparse
import json
from typing import Optional

from pool_bo.config import Config
from pool_bo.model_contracts import (
    UNIMOL2_TARGET_COUNT,
    active_data_contract,
    inspect_predictive_model,
)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check model interfaces for the selected quantum source without training or prediction",
    )
    parser.add_argument(
        "--only",
        choices=("all", "unimol2", "bo"),
        default="all",
        help="Model interface to inspect (default: all)",
    )
    parser.add_argument(
        "--unimol2-version",
        default="latest",
        help="Named Uni-Mol2 release or latest (default: latest)",
    )
    parser.add_argument(
        "--bo-model-dir",
        default="latest",
        help="Explicit BO model directory or latest (default: latest)",
    )
    args = parser.parse_args(argv)

    reports = {}
    target_interface = None
    if args.only in ("all", "unimol2"):
        from pool_bo.unimol2_predictor.inference_bundle import inspect_unimol2_release
        from pool_bo.unimol2_predictor.smoke_builder import load_manifest
        try:
            manifest = load_manifest()
        except (OSError, ValueError, KeyError, TypeError) as error:
            target_interface = {
                "status": "incompatible",
                "ready": False,
                "reason": str(error),
            }
        else:
            target_interface = {
                "status": "ready" if manifest.n_targets == UNIMOL2_TARGET_COUNT else "incompatible",
                "ready": manifest.n_targets == UNIMOL2_TARGET_COUNT,
                "n_targets": manifest.n_targets,
                "signature": manifest.signature,
                "identity_contract": manifest.identity_contract,
                "quantum_signature": manifest.quantum_signature,
                "fragment_descriptor_schema": manifest.fragment_descriptor_schema,
            }
        reports["unimol2"] = inspect_unimol2_release(
            None if args.unimol2_version == "latest" else args.unimol2_version
        ).to_dict()
    if args.only in ("all", "bo"):
        reports["bo"] = inspect_predictive_model(
            args.bo_model_dir,
            Config(),
        ).to_dict()

    ready = all(report["ready"] for report in reports.values())
    if target_interface is not None:
        ready = ready and target_interface["ready"]
    result = {
        "status": "ready" if ready else "retrain_required",
        "training_started": False,
        "quantum_started": False,
        "active_data_contract": active_data_contract(),
        "unimol2_target_interface": target_interface,
        "reports": reports,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
