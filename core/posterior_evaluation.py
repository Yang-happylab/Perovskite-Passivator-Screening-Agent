"""Compare posterior device measurements with one saved prediction run."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import islice, permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

from ..generation.molecule_identity import is_molecule_id
from ..paths import commercial_catalog_records_path, input_path, output_path, project_path, versioned_output
from .recommendation_run import RecommendationRunError, validate_recommendation_run
from .strength_stability import _PCE_COLUMN_RE, _normalize_id, compute_device_metrics


TARGETS = (
    ("strength", "Strength", "Strength (%)", "device_strength", 100, "#176A88"),
    ("stability", "Stability AUC", "Stability AUC", "device_stability_auc", 1, "#A05232"),
)


def _pairs(device_path: Path, catalog_path: Path, prediction_path: Path) -> pd.DataFrame:
    device = pd.read_csv(device_path, dtype={"ID": str, "mol_id": str, "CAS": str})
    identity_col = "mol_id" if "mol_id" in device else "CAS"
    if not {"ID", identity_col} <= set(device):
        raise ValueError("Posterior device data requires ID and either mol_id or CAS")
    device["ID"] = device["ID"].map(_normalize_id)
    device[identity_col] = device[identity_col].str.strip()
    pce = device.filter(regex=_PCE_COLUMN_RE.pattern)
    measured = pce.notna().any(axis=1)
    other = device.filter(regex=r"^(?:Voc \(V\)|Fill Factor \(%\)|Jsc \(mA/cm\^2\))(?:\.\d+)?$")
    if ((~measured) & (other.notna().any(axis=1) | device["ID"].eq("REF"))).any():
        raise ValueError("An REF or device measurement row has no PCE values")
    device = device.loc[measured]
    _, summary, _ = compute_device_metrics(device, stability_definition="vs_ref")
    pairs = device.loc[device["ID"].ne("REF"), ["ID", identity_col]].drop_duplicates()
    if len(pairs) < 2 or pairs["ID"].duplicated().any() or pairs[identity_col].duplicated().any():
        raise ValueError(f"Provide at least two measured samples with unique IDs and {identity_col} values")

    if identity_col == "CAS":
        catalog = pd.read_csv(catalog_path, usecols=["source_cas", "mol_id"], dtype=str).dropna()
        catalog = catalog.loc[catalog["source_cas"].isin(pairs["CAS"])].drop_duplicates()
        cas_counts = catalog.groupby("source_cas")["mol_id"].nunique()
        unresolved = pairs.loc[pairs["CAS"].map(cas_counts).ne(1), "CAS"]
        if not unresolved.empty:
            raise ValueError("CAS numbers without a unique catalog identity: " + ", ".join(unresolved.fillna("<blank>")))
        pairs = pairs.merge(catalog, left_on="CAS", right_on="source_cas", validate="one_to_one")
    if not pairs["mol_id"].map(is_molecule_id).all() or pairs["mol_id"].duplicated().any():
        raise ValueError("Each measured sample must have a distinct valid mol_id")
    means = [f"pred_{key}_mean" for key, *_ in TARGETS]
    predictions = pd.read_csv(prediction_path, usecols=["mol_id", "prediction_status", *means],
                              dtype={"mol_id": str})
    predictions = predictions.loc[predictions["mol_id"].isin(pairs["mol_id"])]
    pairs = pairs.merge(predictions, on="mol_id", how="left", validate="one_to_one")
    pairs[means] = pairs[means].apply(pd.to_numeric, errors="coerce")
    valid = pairs["prediction_status"].eq("eligible") & np.isfinite(pairs[means]).all(axis=1)
    missing = pairs.loc[~valid, "ID"]
    if not missing.empty:
        raise ValueError("Missing or ineligible saved predictions for: " + ", ".join(missing))
    return pairs.merge(summary, on="ID", validate="one_to_one")


def _rank_text(x: np.ndarray, y: np.ndarray) -> str:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return "Spearman rho = n/a\nKendall tau-b = n/a"
    rho, rho_p = spearmanr(x, y)
    tau, tau_p = kendalltau(x, y, variant="b")
    if len(x) <= 9:
        # Both statistics have a fixed denominator under permutation, including ties.
        rx = (2 * x - len(x) - 1).astype(int)
        ry = (2 * y - len(y) - 1).astype(int)
        left, right = np.triu_indices(len(x), 1)
        order_x = np.sign(rx[right] - rx[left])
        observed_rho = abs(ry @ rx)
        observed_tau = abs(np.sign(ry[right] - ry[left]) @ order_x)
        permutations_y = permutations(ry)
        total = extreme_rho = extreme_tau = 0
        while chunk := list(islice(permutations_y, 8192)):
            block = np.asarray(chunk)
            extreme_rho += np.count_nonzero(np.abs(block @ rx) >= observed_rho)
            orders = np.sign(block[:, right] - block[:, left])
            extreme_tau += np.count_nonzero(np.abs(orders @ order_x) >= observed_tau)
            total += len(block)
        rho_p, tau_p = extreme_rho / total, extreme_tau / total
    return f"Spearman rho = {rho:.3f}, p = {rho_p:.4f}\nKendall tau-b = {tau:.3f}, p = {tau_p:.4f}"


def _place_labels(ax, labels, x, y, occupied, color) -> None:
    renderer = ax.figure.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack((x, y)))
    lines = [line.get_path().transformed(line.get_transform()) for line in ax.lines]
    offsets = [(dx, dy) for dy in (0, 10, -10, 16, -16) for dx in (8, -8, 4, -4, 0) if dx or dy]
    for label, xi, yi in zip(labels, x, y):
        text = ax.annotate(label, (xi, yi), xytext=(8, 0), textcoords="offset points",
                           va="center", color=color, fontsize=10.7, zorder=5)
        for dx, dy in offsets:
            text.set_position((dx, dy))
            text.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            box = text.get_window_extent(renderer).padded(2)
            if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied)
                    and not any(box.padded(8).contains(px, py) for px, py in points)
                    and not any(line.intersects_bbox(box, filled=False) for line in lines)):
                occupied.append(box)
                break


def _prediction_metrics(predicted, measured):
    """Score the saved predictions directly on the measured scale."""
    predicted, measured = np.asarray(predicted, float), np.asarray(measured, float)
    residual = measured - predicted
    ss = float(np.square(measured - measured.mean()).sum())
    return {
        "n": len(measured),
        "predictive_r2": 1.0 - float(np.square(residual).sum()) / ss if ss > 0 else None,
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
    }


def _plot(pairs: pd.DataFrame, destination: Path, *, ranked: bool, provenance: str) -> None:
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import findfont
    from matplotlib.ticker import MaxNLocator

    findfont("Arial", fallback_to_default=False)
    fonts = {"font.family": "Arial", "font.size": 12,
             "axes.unicode_minus": False, "mathtext.fontset": "custom",
             "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"}
    labels = [identifier.replace("Posterior ", "P", 1) if identifier.startswith("Posterior ")
              else identifier for identifier in pairs["ID"]]
    ink = "#172736"
    with mpl.rc_context(fonts | {"text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                                 "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#8798A4"}):
        fig = Figure(figsize=(9, 4.38), dpi=240, facecolor="white")
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=.094, right=.976, bottom=.149, top=.890, wspace=.245)
        for letter, target, ax in zip("ab", TARGETS, fig.subplots(1, 2)):
            key, title, unit, column, scale, color = target
            x = scale * pairs[f"pred_{key}_mean"].to_numpy()
            y = scale * pairs[column].to_numpy()
            if ranked:
                x, y = rankdata(-x), rankdata(-y)
                limits = (.5, len(x) + .5)
                unit = "rank"
                stats = _rank_text(x, y)
            else:
                low, high = min(x.min(), y.min()), max(x.max(), y.max())
                pad = .08 * (high - low) if high > low else .05 * max(1, abs(low))
                limits = (low - pad, high + pad)
                r2 = _prediction_metrics(x, y)["predictive_r2"]
                stats = rf"Predictive $R^2$ = {r2:.3f}" if r2 is not None else r"Predictive $R^2$ = n/a"
            ax.set(xlim=limits, ylim=limits[::-1] if ranked else limits,
                   xlabel=f"Predicted {unit}", ylabel=f"Measured {unit}", aspect="equal")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=9 if ranked else 5, integer=ranked))
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(color="#E9EDF0", linewidth=.56)
            ax.set_title(title, fontsize=17, fontweight="bold", pad=12)
            ax.set_title(letter, loc="left", x=-.08, fontsize=21, fontweight="bold", pad=12)
            ideal_range = (1, len(x)) if ranked else limits
            ideal, = ax.plot(ideal_range, ideal_range, "--", color="#8D9CA7", lw=1.05, zorder=2)
            ax.scatter(x, y, s=52, color=color, edgecolor="white", lw=.85, zorder=4)
            legend = ax.legend([ideal], [r"Ideal ($y = x$)"], title=stats, alignment="left",
                               loc="best" if ranked else "upper left", fontsize=11, borderpad=.32,
                               title_fontsize=11, facecolor="white", edgecolor="none", framealpha=1)
            fig.canvas.draw()
            _place_labels(ax, labels, x, y, [legend.get_window_extent()], color)
        fig.savefig(destination, metadata={"Description": provenance})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Saved full-pool prediction directory, relative to the project root or absolute")
    args = parser.parse_args(argv)
    run = project_path(args.run_dir)
    device = input_path("posterior_device.csv")
    try:
        manifest = validate_recommendation_run(run)
        device_hash = sha256(device.read_bytes()).hexdigest()
        pairs = _pairs(device, commercial_catalog_records_path(), run / "candidate_predictions_raw.csv")
    except (OSError, ValueError, RecommendationRunError) as exc:
        parser.error(str(exc))
    model = Path(manifest["model_dir"]).name
    provenance = f"Device input: {device.name}, SHA-256 {device_hash}. Prediction run: {run.name}. Model: {model}."
    scratch = project_path("tmp")
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="posterior_", dir=scratch) as workspace:
        stage = Path(workspace) / "evaluation"
        stage.mkdir()
        pd.DataFrame([
            {"target": key, **_prediction_metrics(pairs[f"pred_{key}_mean"], pairs[column])}
            for key, _, _, column, _, _ in TARGETS
        ]).to_csv(stage / "prediction_metrics.csv", index=False, encoding="utf-8")
        _plot(pairs, stage / "rank_rank.png", ranked=True, provenance=provenance)
        _plot(pairs, stage / "predicted_vs_measured.png", ranked=False, provenance=provenance)
        if sha256(device.read_bytes()).hexdigest() != device_hash:
            parser.error("The posterior device input changed while rendering. Run the evaluation again.")
        destination = versioned_output(output_path("posterior_evaluation"), staged=stage)
    print(f"Saved two figures for {len(pairs)} paired samples from {run.name}: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
