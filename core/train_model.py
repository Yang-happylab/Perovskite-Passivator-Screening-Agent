# -*- coding: utf-8 -*-
"""
Model training: leak-resistant adaptive-PCA model competition.
"""

from .nested_ensemble import (
    _eval_nested_ensemble,
    run_nested_ensemble_training,
)
from ..paths import predictive_model_root, project_path, versioned_output
from ..model_contracts import (
    ModelContractError,
    inspect_predictive_model,
    resolve_predictive_model_dir,
)


def main():
    import argparse, os, sys
    from ..config import Config

    parser = argparse.ArgumentParser(
        description="Train adaptive-PCA Ridge/LGBM/GP predictive models")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to training CSV (default: training_data.csv)")
    parser.add_argument("--target-state", default=None,
                        help="Explicit bridge target_state.json for this training dataset")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="Evaluate a current-contract model directory, or the literal token 'latest'")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Validate a saved model interface without loading weights or evaluation data")
    parser.add_argument("--nested-ensemble", action="store_true",
                        help="Train the active adaptive-PCA model competition")
    parser.add_argument("--ensemble-size", type=int, default=None,
                        help="LGBM committee members (production default: 50)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Disable diagnostic plot generation (for minimal smoke tests)")
    parser.add_argument("--pca-max-components", type=int, choices=range(1, 21), default=None,
                        help="Safety cap for adaptive PCA search; all 1..cap are evaluated")
    parser.add_argument("--pca-selection-repeats", type=int, default=None,
                        help="Repeated-CV repeats used for model/component selection")
    parser.add_argument("--validation-seeds", type=int, default=None,
                        help="Number of fixed repeated-KFold seeds (production default: 50)")
    parser.add_argument("--target-workers", type=int, default=None,
                        help="Independent target workers when outer-fold workers=1 (default: 1)")
    parser.add_argument("--outer-fold-workers", type=int, default=None,
                        help="Independent strict-OOF outer-fold processes (default: 12; use 1 for serial reference/debug)")
    args = parser.parse_args()

    from .pipeline_io import load_and_prepare_data, setup_logging

    cfg = Config()
    cfg.TARGET_STATE_PATH = args.target_state
    if args.csv:
        cfg.CSV_PATH = str(project_path(args.csv))

    if args.model_dir and not args.nested_ensemble:
        import json
        report = inspect_predictive_model(args.model_dir, cfg)
        if args.preflight_only:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            if not report.ready:
                raise SystemExit(1)
            return
        try:
            model_dir, _ = resolve_predictive_model_dir(args.model_dir, cfg)
        except ModelContractError as error:
            print(f"[FAIL] {error}", file=sys.stderr)
            raise SystemExit(2) from None
        _eval_nested_ensemble(str(model_dir), cfg)
        return

    if args.preflight_only:
        parser.error("--preflight-only requires --model-dir and cannot be combined with --nested-ensemble")

    if args.nested_ensemble:
        if args.output_dir:
            output_dir = str(project_path(args.output_dir))
            os.makedirs(output_dir, exist_ok=False)
        else:
            output_dir = str(versioned_output(predictive_model_root(), "train"))
        setup_logging(output_dir, cfg)
        df = load_and_prepare_data(cfg)
        if cfg.USE_XTB_PROPERTIES:
            from .pipeline_io import training_quantum_rows
            df = training_quantum_rows(df, cfg, output_dir)
        from .training_context import save_training_context, validate_training_context
        save_training_context(output_dir, cfg)
        identity_columns = [column for column in (cfg.ID_COL, "batch", "canonical_smiles")
                            if column in df.columns]
        df[identity_columns].to_csv(os.path.join(output_dir, "training_rows.csv"), index=False)
        es = args.ensemble_size or cfg.LGBM_COMMITTEE_MEMBERS

        # Pass diagnostic options via cfg
        if args.no_plots:
            cfg._no_plots = True
        if args.pca_max_components is not None:
            cfg.PCA_MAX_COMPONENTS = args.pca_max_components
        if args.pca_selection_repeats is not None:
            cfg.PCA_SELECTION_REPEATS = args.pca_selection_repeats
        if args.ensemble_size is not None:
            cfg.LGBM_COMMITTEE_MEMBERS = args.ensemble_size
            cfg.LGBM_CV_COMMITTEE_MEMBERS = min(5, args.ensemble_size)
        if args.validation_seeds is not None:
            cfg.PCA_OUTER_REPEATS = args.validation_seeds
        if args.target_workers is not None:
            if args.target_workers < 1:
                parser.error("--target-workers must be at least 1")
            cfg.PCA_TARGET_WORKERS = args.target_workers
        if args.outer_fold_workers is not None:
            if args.outer_fold_workers < 1:
                parser.error("--outer-fold-workers must be at least 1")
            cfg.PCA_OUTER_FOLD_WORKERS = args.outer_fold_workers
        run_nested_ensemble_training(cfg, df, output_dir, ensemble_size=es)
        validate_training_context(output_dir, cfg)
        return

    parser.print_help()
    print("\nProduction usage:")
    print("  python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50")
    print("  python -m pool_bo.core.train_model --model-dir latest --preflight-only")


if __name__ == "__main__":
    main()
