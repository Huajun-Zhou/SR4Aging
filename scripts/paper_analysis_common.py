from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"

TARGET_TO_MLR_FEATURES = {
    "Fe": [0, 1, 8, 10],
    "Hardness": [0, 6, 8, 9],
}

TARGET_TO_RESIDUAL_LIMIT = {
    "Fe": 0.2,
    "Hardness": 4.0,
}

TARGET_TO_RESIDUAL_TICKS = {
    "Fe": [-0.15, 0.0, 0.15],
    "Hardness": [-3.0, 0.0, 3.0],
}


@dataclass
class FoldData:
    x_train_only: np.ndarray
    y_train_only: np.ndarray
    x_train_display: np.ndarray
    y_train_display: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def load_csv_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def load_fold_data(target: str, fold: int, dataset_root: Path, feature_indices: list[int] | None) -> FoldData:
    train_path = dataset_root / "train" / f"{target}_fold_{fold}.txt.csv"
    val_path = dataset_root / "val" / f"{target}_fold_{fold}.txt.csv"
    test_path = dataset_root / "test" / f"{target}_fold_{fold}.txt.csv"

    train = load_csv_matrix(train_path)
    val = load_csv_matrix(val_path)
    test = load_csv_matrix(test_path)

    x_train_only = train[:, :-1]
    x_val = val[:, :-1]
    x_test = test[:, :-1]
    if feature_indices is not None:
        x_train_only = x_train_only[:, feature_indices]
        x_val = x_val[:, feature_indices]
        x_test = x_test[:, feature_indices]

    return FoldData(
        x_train_only=x_train_only.astype(float),
        y_train_only=train[:, -1].astype(float),
        x_train_display=np.concatenate([x_val, x_train_only]).astype(float),
        y_train_display=np.concatenate([val[:, -1], train[:, -1]]).astype(float),
        x_test=x_test.astype(float),
        y_test=test[:, -1].astype(float),
    )


def build_model(model_name: str):
    if model_name == "mlr":
        return LinearRegression()
    if model_name == "xgboost":
        return XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=0,
            objective="reg:squarederror",
        )
    raise ValueError(f"Unsupported model: {model_name}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def summarize_runs(metrics_by_fold: list[dict[str, float]]) -> dict[str, float]:
    keys = ["rmse", "mae", "r2"]
    summary = {}
    for key in keys:
        values = np.array([item[key] for item in metrics_by_fold], dtype=float)
        summary[f"mean_{key}"] = float(values.mean())
        summary[f"std_{key}"] = float(values.std())
    return summary


def plot_parity(y_train: np.ndarray, y_train_pred: np.ndarray, y_test: np.ndarray, y_test_pred: np.ndarray, target: str, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 6))
    scatter_width = 0.65
    scatter_height = 0.65
    margin_size = 0.05
    residual_height = 0.1
    ax_scatter = plt.axes([0.2, 0.3, scatter_width, scatter_height])
    ax_marg_x = plt.axes([0.2, 0.95, scatter_width, margin_size])
    ax_marg_y = plt.axes([0.85, 0.3, margin_size, scatter_height])
    ax_residual = plt.axes([0.2, 0.28 - residual_height, scatter_width, residual_height], sharex=ax_scatter)

    train_metrics = compute_metrics(y_train, y_train_pred)
    test_metrics = compute_metrics(y_test, y_test_pred)
    true_values = np.concatenate([y_train, y_test])
    predicted_values = np.concatenate([y_train_pred, y_test_pred])

    ax_scatter.scatter(y_train, y_train_pred, c="#2E5C8A", s=15, alpha=0.5, label="Train")
    ax_scatter.scatter(y_test, y_test_pred, c="#D35400", s=15, alpha=0.5, label="Test")
    ax_scatter.legend(fontsize=15)
    ax_scatter.set_ylabel("Predicted Values", fontsize=18)
    ax_scatter.tick_params(axis="y", labelsize=14)
    ax_scatter.text(
        0.98,
        0.02,
        (
            f"Train RMSE: {train_metrics['rmse']:.3f}\n"
            f"Train R²: {train_metrics['r2']:.3f}\n"
            f"Test RMSE: {test_metrics['rmse']:.3f}\n"
            f"Test R²: {test_metrics['r2']:.3f}"
        ),
        transform=ax_scatter.transAxes,
        fontsize=14,
        verticalalignment="bottom",
        horizontalalignment="right",
    )
    lower = min(true_values.min(), predicted_values.min())
    upper = max(true_values.max(), predicted_values.max())
    ax_scatter.plot([lower, upper], [lower, upper], "--", c="gray", alpha=0.7)

    sns.kdeplot(true_values, ax=ax_marg_x, fill=True)
    ax_marg_x.set(xticks=[], yticks=[], xlim=ax_scatter.get_xlim(), xlabel="", ylabel="")
    sns.kdeplot(y=predicted_values, ax=ax_marg_y, fill=True)
    ax_marg_y.set(xticks=[], yticks=[], ylim=ax_scatter.get_ylim(), xlabel="", ylabel="")

    residuals = predicted_values - true_values
    ax_residual.scatter(true_values, residuals, c="#7A8B99", alpha=0.4, s=15)
    ax_residual.axhline(0, color="gray", linestyle="--", alpha=0.8)
    ticks = TARGET_TO_RESIDUAL_TICKS[target]
    for tick in ticks:
        if tick != 0:
            ax_residual.axhline(tick, color="gray", linestyle="--", alpha=0.8)
    ax_residual.set_xlabel("True Values", fontsize=18)
    ax_residual.set_ylabel("Errors", fontsize=18)
    ax_residual.set_yticks(ticks)
    limit = TARGET_TO_RESIDUAL_LIMIT[target]
    ax_residual.set_ylim(-limit, limit)
    ax_residual.tick_params(axis="y", labelsize=14)
    ax_residual.tick_params(axis="x", labelsize=14)

    for ax in [ax_marg_x, ax_marg_y]:
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax_scatter.spines["top"].set_visible(False)
    ax_scatter.spines["right"].set_visible(False)
    plt.setp(ax_scatter.get_xticklabels(), visible=False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def evaluate_model(
    model_name: str,
    target: str,
    dataset_root: Path,
    output_dir: Path,
    representative_fold: int = 3,
    figure_stem: str | None = None,
    artifact_stem: str | None = None,
) -> dict:
    feature_indices = TARGET_TO_MLR_FEATURES[target] if model_name == "mlr" else None
    metrics_by_fold = []
    representative_payload = None

    for fold in range(1, 6):
        fold_data = load_fold_data(target, fold, dataset_root, feature_indices)
        model = build_model(model_name)
        model.fit(fold_data.x_train_only, fold_data.y_train_only)
        y_test_pred = model.predict(fold_data.x_test)
        fold_metrics = compute_metrics(fold_data.y_test, y_test_pred)
        fold_metrics["fold"] = fold
        metrics_by_fold.append(fold_metrics)

        if fold == representative_fold:
            y_train_pred = model.predict(fold_data.x_train_display)
            representative_payload = {
                "y_train": fold_data.y_train_display,
                "y_train_pred": y_train_pred,
                "y_test": fold_data.y_test,
                "y_test_pred": y_test_pred,
            }

    summary = summarize_runs(metrics_by_fold)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or f"{model_name}_{target.lower()}"
    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps({"fold_metrics": metrics_by_fold, "summary": summary}, indent=2), encoding="utf-8")

    csv_path = output_dir / f"{stem}_fold_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "rmse", "mae", "r2"])
        writer.writeheader()
        writer.writerows(metrics_by_fold)

    if representative_payload is not None and figure_stem is not None:
        plot_parity(
            representative_payload["y_train"],
            representative_payload["y_train_pred"],
            representative_payload["y_test"],
            representative_payload["y_test_pred"],
            target,
            output_dir / f"{figure_stem}.png",
        )

    return {"fold_metrics": metrics_by_fold, "summary": summary}
