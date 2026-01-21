# optuna_code_embeddings.py
import os
import argparse
import json
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader, Dataset

from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

import optuna

# ------------- Args -------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Input CSV with at least ['ClassName','Code'] and optional ['Label']")
    ap.add_argument("--n_trials", type=int, default=20, help="Optuna trials")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="emb_out")
    ap.add_argument("--study_name", default="code_embed_search")
    ap.add_argument("--storage", default=None, help="Optional Optuna storage URL (e.g., sqlite:///study.db)")
    return ap.parse_args()

# ------------- Repro -------------
def set_seed(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

# ------------- Data -------------
class CodeDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        return self.texts[idx]

# ------------- Pooling -------------
def mean_pooling(last_hidden, attention_mask):
    # (B, T, H)
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    masked = last_hidden * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

def last4_mean(hidden_states, attention_mask):
    # hidden_states: tuple of length L with (B, T, H)
    last4 = torch.stack(hidden_states[-4:], dim=0)  # (4, B, T, H)
    avg = last4.mean(dim=0)                          # (B, T, H)
    return mean_pooling(avg, attention_mask)

def cls_pooling(last_hidden):
    # Take CLS token (pos 0)
    return last_hidden[:, 0, :]

# ------------- Embedding -------------
@torch.inference_mode()
def embed_codes(model_name, codes, pooling, max_length, batch_size=8, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Need hidden states for last4_mean
    output_hidden = pooling == "last4_mean"
    model = AutoModel.from_pretrained(model_name, output_hidden_states=output_hidden).to(device)
    model.eval()

    ds = CodeDataset(codes)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    embs = []
    for batch in tqdm(dl, desc=f"Embedding ({model_name}, {pooling}, L={max_length})", leave=False):
        tokens = tokenizer(
            list(batch),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(device)

        out = model(**tokens)
        if pooling == "cls":
            pooled = cls_pooling(out.last_hidden_state)
        elif pooling == "mean":
            pooled = out.last_hidden_state.mean(dim=1)
        elif pooling == "mean_masked":
            pooled = mean_pooling(out.last_hidden_state, tokens["attention_mask"])
        elif pooling == "last4_mean":
            pooled = last4_mean(out.hidden_states, tokens["attention_mask"])
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        embs.append(pooled.detach().cpu().numpy())

    return np.vstack(embs)

# ------------- Reduction -------------
def reduce_pca(X, n_components):
    # Standardize → PCA → L2 normalize (good for cosine distance)
    X_std = StandardScaler(with_mean=True, with_std=True).fit_transform(X)
    pca = PCA(n_components=n_components, random_state=0)
    X_red = pca.fit_transform(X_std)
    X_norm = normalize(X_red)  # L2
    return X_norm, pca

# ------------- Objective (supervised or unsupervised) -------------
def eval_supervised_knn(X, y, seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs = []
    for train_idx, test_idx in skf.split(X, y):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        # Simple cosine kNN often works well on embeddings
        clf = KNeighborsClassifier(n_neighbors=5, metric="cosine")
        clf.fit(Xtr, ytr)
        accs.append(clf.score(Xte, yte))
    return float(np.mean(accs))

def eval_unsupervised_silhouette(X, k_range=range(2, 9), seed=42):
    best = -1.0
    for k in k_range:
        # 'n_init="auto"' is fine on new sklearn; for broader compatibility use 10
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X)
        # Need > 1 cluster and < n_samples clusters
        if len(set(labels)) <= 1 or len(set(labels)) >= len(labels):
            continue
        score = silhouette_score(X, labels, metric="cosine")
        if score > best:
            best = score
    return float(best)

# ------------- Optuna Objective -------------
class Searcher:
    def __init__(self, df, seed, device, outdir):
        self.df = df
        self.seed = seed
        self.device = device
        self.outdir = outdir

    def __call__(self, trial: optuna.Trial):
        model_name = trial.suggest_categorical("model_name", [
            "microsoft/codebert-base",
            "microsoft/graphcodebert-base"
        ])
        pooling = trial.suggest_categorical("pooling", ["cls", "mean", "mean_masked", "last4_mean"])
        max_length = trial.suggest_int("max_length", 128, 512, step=64)
        pca_components = trial.suggest_int("pca_components", 32, 256, step=16)
        batch_size = trial.suggest_categorical("batch_size", [8, 12, 16])

        codes = self.df["Code"].astype(str).tolist()
        embs = embed_codes(
            model_name=model_name,
            codes=codes,
            pooling=pooling,
            max_length=max_length,
            batch_size=batch_size,
            device=self.device
        )

        # ---- FIX: clamp PCA components to legal range ----
        n_samples, n_features = embs.shape
        pca_components_eff = min(pca_components, n_samples, n_features)
        if pca_components_eff < 2 and min(n_samples, n_features) >= 2:
            pca_components_eff = 2
        trial.set_user_attr("pca_components_requested", pca_components)
        trial.set_user_attr("pca_components_effective", pca_components_eff)

        X_red, _ = reduce_pca(embs, pca_components_eff)

        if "Label" in self.df.columns:
            y = self.df["Label"].values
            score = eval_supervised_knn(X_red, y, seed=self.seed)
            trial.set_user_attr("mode", "supervised_knn_acc")
        else:
            score = eval_unsupervised_silhouette(X_red, k_range=range(2, 9), seed=self.seed)
            trial.set_user_attr("mode", "unsupervised_silhouette")

        # Log size info
        trial.set_user_attr("n_samples", len(codes))
        trial.set_user_attr("raw_dim", embs.shape[1])
        trial.set_user_attr("reduced_dim", X_red.shape[1])

        return score

# ------------- Main -------------
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)

    df = pd.read_csv(args.csv)
    if not {"ClassName", "Code"}.issubset(df.columns):
        raise ValueError("CSV must contain at least ['ClassName','Code'] columns")
    print(f"Loaded {len(df)} classes from {args.csv}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create / load study
    if args.storage:
        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            direction="maximize",
            load_if_exists=True
        )
    else:
        study = optuna.create_study(direction="maximize")

    searcher = Searcher(df=df, seed=args.seed, device=device, outdir=args.outdir)
    study.optimize(searcher, n_trials=args.n_trials, show_progress_bar=True)

    print("\nBest trial:")
    print(study.best_trial.number, study.best_trial.value, study.best_trial.params)
    best_params = study.best_trial.params
    mode = study.best_trial.user_attrs.get("mode", "unknown")

    # ---------- Rebuild best embeddings & save ----------
    print("\nRecomputing embeddings with best params and saving results...")
    embs = embed_codes(
        model_name=best_params["model_name"],
        codes=df["Code"].astype(str).tolist(),
        pooling=best_params["pooling"],
        max_length=best_params["max_length"],
        batch_size=best_params["batch_size"],
        device=device
    )

    # ---- FIX: clamp again for the final PCA ----
    n_samples, n_features = embs.shape
    pca_components_eff = min(best_params["pca_components"], n_samples, n_features)
    if pca_components_eff < 2 and min(n_samples, n_features) >= 2:
        pca_components_eff = 2

    X_red, pca = reduce_pca(embs, pca_components_eff)

    # Build output DF
    feature_cols = [f"feature_{i}" for i in range(X_red.shape[1])]
    out_df = pd.concat(
        [df[["ClassName"]].reset_index(drop=True), pd.DataFrame(X_red, columns=feature_cols)],
        axis=1
    )

    # Filenames
    stem = os.path.splitext(os.path.basename(args.csv))[0]
    params_path = os.path.join(args.outdir, f"{stem}_best_params.json")
    embeddings_path = os.path.join(args.outdir, f"{stem}_embeddings_pca.csv")

    out_df.to_csv(embeddings_path, index=False)
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_params": best_params,
            "best_value": study.best_value,
            "mode": mode,
            "n_samples": len(df),
            "raw_dim": int(n_features),
            "reduced_dim": X_red.shape[1],
            "pca_components_effective": int(pca_components_eff)
        }, f, indent=2)

    print(f"\nSaved embeddings → {embeddings_path}")
    print(f"Saved best params → {params_path}")

if __name__ == "__main__":
    main()