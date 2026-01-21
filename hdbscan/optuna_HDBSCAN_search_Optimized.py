# hdbscan_optuna_hdbcv.py
import os
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import Tuple, Optional, Dict

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics.pairwise import cosine_distances, pairwise_distances

import hdbscan
from hdbscan.validity import validity_index  # DBCV

import optuna
from optuna.pruners import MedianPruner


# ----------------------- Helpers -----------------------

def load_features(csv_path: str) -> Tuple[pd.DataFrame, str, pd.DataFrame]:
    """
    Loads a CSV and returns (original_df, id_col_name, numeric_features_df).
    Assumes the ID column is 'ClassName' if present; otherwise the first column.
    Numeric features are taken from columns 1..end (excluding the ID column).
    """
    df = pd.read_csv(csv_path)
    id_col = "ClassName" if "ClassName" in df.columns else df.columns[0]
    X = df.iloc[:, 1:].select_dtypes(include=[np.number]).fillna(0.0).astype(float)
    return df, id_col, X


def prepare_for_metric(X: np.ndarray, metric: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Returns (X_use, D_precomputed).
    - For 'cosine': standardize + L2-normalize + precompute cosine distance matrix.
    - For 'euclidean': standardize only; no precomputed distance (None).
    """
    if metric == "cosine":
        X_std = StandardScaler().fit_transform(X)
        X_l2 = normalize(X_std)
        D = cosine_distances(X_l2)
        return X_l2, D
    elif metric == "euclidean":
        X_std = StandardScaler().fit_transform(X)
        return X_std, None
    else:
        raise ValueError(f"Unsupported metric: {metric}")


def noise_ratio(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 1.0
    return float(np.sum(labels == -1) / len(labels))


def pick_epsilon_range(X: np.ndarray) -> Dict[str, Tuple[float, float]]:
    """
    Heuristic epsilon ranges from pairwise distance percentiles (5th..75th)
    for both Euclidean and Cosine metrics.
    """
    # Euclidean
    Xe = StandardSizer = StandardScaler()
    Xe = StandardSizer.fit_transform(X)
    De = pairwise_distances(Xe, metric="euclidean")
    ue = De[np.triu_indices_from(De, k=1)]
    eu_lo, eu_hi = np.percentile(ue, 5), np.percentile(ue, 75)

    # Cosine
    Xc = StandardScaler().fit_transform(X)
    Xc = normalize(Xc)
    Dc = cosine_distances(Xc)
    uc = Dc[np.triu_indices_from(Dc, k=1)]
    co_lo, co_hi = np.percentile(uc, 5), np.percentile(uc, 75)

    # Guards
    def guard(lo, hi):
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return 1e-3, 1.0
        return float(lo), float(hi)

    return {
        "euclidean": guard(eu_lo, eu_hi),
        "cosine": guard(co_lo, co_hi),
    }


# ----------------------- Main -----------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Input CSV with ID column then numeric features.")
    ap.add_argument("--csv_out_dir", default="cluster_csv_out", help="Directory for CSV outputs.")
    ap.add_argument("--json_out_dir", default="cluster_json_out", help="Directory for JSON outputs.")
    ap.add_argument("--summary_csv", default="optuna_trials_summary.csv", help="Trials summary CSV path.")
    ap.add_argument("--n_trials", type=int, default=100, help="Optuna trials.")
    ap.add_argument("--study_name", default="hdbscan_search", help="Optuna study name.")
    ap.add_argument("--storage", default="sqlite:///hdbscan.sqlite", help='Optuna storage URL (e.g., "sqlite:///study.db").')
    ap.add_argument("--seed", type=int, default=42)
    # ap.add_argument("--min_cluster_size_lo", type=int, default=4)
    # ap.add_argument("--min_cluster_size_hi", type=int, default=15)
    return ap.parse_args()


def main():
    args = parse_args()

    # Create output dirs
    Path(args.csv_out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.json_out_dir).mkdir(parents=True, exist_ok=True)

    # Load data
    feature_df, id_col, X_df = load_features(args.csv)
    X = X_df.values
    n, d = X.shape
    print(f"Loaded: n={n}, d={d}, id_col='{id_col}' from '{args.csv}'")

    # Heuristic epsilon ranges (per metric)
    eps_ranges = pick_epsilon_range(X)

    # ----------------- Optuna objective (pure HDBCV) -----------------
    def objective(trial: optuna.Trial):
        # ---- Search space ----
        metric = trial.suggest_categorical("metric", ["euclidean", "cosine"])
        min_cluster_size = trial.suggest_int("min_cluster_size",
                                             4,
                                             15,
                                             step=1)
        min_samples = trial.suggest_categorical("min_samples",
                                                [None, 1, 2, 3, 4, 5, 8, 10, 12, 15])
        cluster_selection_method = trial.suggest_categorical("cluster_selection_method", ["eom", "leaf"])
        alpha = trial.suggest_float("alpha", 0.8, 2.0, step=0.2)

        # Epsilon adapted to metric using percentile ranges
        lo, hi = eps_ranges[metric]
        cluster_selection_epsilon = trial.suggest_float(
            "cluster_selection_epsilon",
            lo, hi,
            step=max((hi - lo) / 20.0, 1e-6)  # coarse linear grid; guard tiny ranges
        )

        # ---- Prep inputs for chosen metric ----
        X_use, D = prepare_for_metric(X, metric)

        # ---- Fit HDBSCAN ----
        if metric == "cosine":
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="precomputed",
                cluster_selection_method=cluster_selection_method,
                cluster_selection_epsilon=cluster_selection_epsilon,
                alpha=alpha,
                approx_min_span_tree=False,
                prediction_data=True
            )
            labels = clusterer.fit_predict(D)       # precomputed distances
            validity_X = X_use                      # DBCV on features (euclidean)
        else:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="euclidean",
                cluster_selection_method=cluster_selection_method,
                cluster_selection_epsilon=cluster_selection_epsilon,
                alpha=alpha,
                approx_min_span_tree=False,
                prediction_data=True
            )
            labels = clusterer.fit_predict(X_use)
            validity_X = X_use

        # ---- Basic stats / early pruning ----
        n_non_noise = int(np.sum(labels != -1))
        uniq_clusters = sorted(list(set(labels) - {-1}))
        n_clusters = len(uniq_clusters)

        trial.set_user_attr("n_clusters", n_clusters)
        trial.set_user_attr("noise_ratio", float(np.mean(labels == -1)))

        if n_non_noise < 5 or n_clusters < 1:
            raise optuna.TrialPruned()

        # ---- Objective: PURE HDBCV ----
        try:
            dbcv = float(validity_index(validity_X, labels, metric="euclidean"))
        except Exception:
            raise optuna.TrialPruned()

        # Report & prune
        trial.report(dbcv, step=1)
        if trial.should_prune():
            raise optuna.TrialPruned()

        # Log for analysis
        trial.set_user_attr("DBCV", dbcv)
        return dbcv

    # ----------------- Run study -----------------
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    if args.storage:
        study = optuna.create_study(study_name=args.study_name,
                                    storage=args.storage,
                                    direction="maximize",
                                    load_if_exists=True,
                                    pruner=pruner)
    else:
        study = optuna.create_study(direction="maximize", pruner=pruner)

    print("Starting Optuna search (objective=HDBCV)...")
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    # ----------------- Save trial summary -----------------
    rows = []
    for t in study.trials:
        r = {"number": t.number, "state": str(t.state), "value": t.value}
        r.update(t.params)
        r.update(t.user_attrs)
        rows.append(r)
    results_df = pd.DataFrame(rows)
    if "value" in results_df.columns:
        results_df.sort_values(by=["state", "value"], ascending=[True, False], inplace=True)
    results_df.to_csv(args.summary_csv, index=False)
    print(f"Search summary saved → {args.summary_csv}")

    # ----------------- Rebuild best & save partition -----------------
    best = study.best_trial
    print("\nBest trial:")
    print("  number:", best.number)
    print("  value :", best.value)
    print("  params:", best.params)
    print("  attrs :", best.user_attrs)

    best_params = best.params
    metric = best_params["metric"]
    X_use, D = prepare_for_metric(X, metric)

    if metric == "cosine":
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=best_params["min_cluster_size"],
            min_samples=best_params["min_samples"],
            metric="precomputed",
            cluster_selection_method=best_params["cluster_selection_method"],
            cluster_selection_epsilon=best_params["cluster_selection_epsilon"],
            alpha=best_params["alpha"],
            approx_min_span_tree=False,
            prediction_data=True
        )
        labels = clusterer.fit_predict(D)
    else:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=best_params["min_cluster_size"],
            min_samples=best_params["min_samples"],
            metric="euclidean",
            cluster_selection_method=best_params["cluster_selection_method"],
            cluster_selection_epsilon=best_params["cluster_selection_epsilon"],
            alpha=best_params["alpha"],
            approx_min_span_tree=False,
            prediction_data=True
        )
        labels = clusterer.fit_predict(X_use)

    best_csv = os.path.join(args.csv_out_dir, "best_hdbscan_partition.csv")
    best_json = os.path.join(args.json_out_dir, "best_hdbscan_partition.json")

    df_out = feature_df.copy()
    df_out["Cluster"] = labels
    df_out.to_csv(best_csv, index=False)

    partition = df_out.groupby("Cluster")[id_col].apply(list).to_dict()
    with open(best_json, "w") as jf:
        json.dump({
            "best_params": best_params,
            "objective": "hdbcv",
            "best_value": best.value,
            "labels_partition": partition
        }, jf, indent=2)

    print(f"Best partition saved →\n  {best_csv}\n  {best_json}")


if __name__ == "__main__":
    main()