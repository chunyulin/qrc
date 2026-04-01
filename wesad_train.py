"""
wesad_train.py
==============
Load pre-extracted reservoir features (.npz) produced by wesad_qrc_par.py
and run Leave-One-Subject-Out cross-validation.

Because all slow reservoir computation was done in wesad_qrc_par.py,
this script starts in seconds and is cheap to re-run with different
classifier settings.

Usage
-----
  python wesad_train.py [options]

  --features DIR    Directory of .npz files       (default: ./features)
  --subjects N [N…] Override subject list
  --alpha  FLOAT    Ridge regularisation alpha     (default: 1.0)
  --window  SEC     Filter to a specific window length  (must match preprocess)
  --overlap SEC     Filter to a specific overlap        (must match preprocess)
"""

import argparse
import os
import sys
import numpy as np
from sklearn.linear_model    import RidgeClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (classification_report,
                                     confusion_matrix, f1_score)
from sklearn.model_selection import LeaveOneGroupOut
import warnings
warnings.filterwarnings("ignore")

# shared config
from wesad_config import WINDOW_SEC, OVERLAP_SEC, CLASS_NAMES
from wesad_qrc_par import feature_filename, load_meta


# 1.  FEATURE LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_subject_features(features_dir, sid, window_sec, overlap_sec):
    """
    Load one subject's feature .npz.
    Returns (X, y) or (None, None) if file is missing.
    """
    path = os.path.join(features_dir,
                        feature_filename(sid, window_sec, overlap_sec))
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    return data["X"], data["y"]


def load_all_features(features_dir, subject_ids, window_sec, overlap_sec):
    """
    Load features for all subjects.

    Returns
    -------
    X_all  : ndarray (total_windows, feat_dim)
    y_all  : ndarray (total_windows,)
    groups : ndarray (total_windows,)   — subject ID per window
    """
    X_list, y_list, groups = [], [], []

    for sid in subject_ids:
        X, y = load_subject_features(features_dir, sid, window_sec, overlap_sec)
        if X is None:
            print(f"  S{sid:02d}: .npz not found — skipped "
                  f"(run wesad_qrc_par.py first)")
            continue
        if len(y) == 0:
            print(f"  S{sid:02d}: no windows in cache — skipped")
            continue

        print(f"  S{sid:02d}: {len(y):3d} windows  "
              f"(bl={np.sum(y==0)}, st={np.sum(y==1)}, am={np.sum(y==2)})")
        X_list.append(X)
        y_list.append(y)
        groups.extend([sid] * len(y))

    if not X_list:
        raise RuntimeError(
            "No feature files found.  "
            "Run wesad_qrc_par.py to generate them first."
        )

    return np.vstack(X_list), np.concatenate(y_list), np.array(groups)


# 2.  LOSO CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def run_loso(features_dir,
             subject_ids  = None,
             window_sec   = None,
             overlap_sec  = None,
             alpha        = 1.0):
    """
    Leave-One-Subject-Out cross-validation on pre-extracted features.

    Parameters
    ----------
    features_dir : str    Directory containing .npz files and meta.npz.
    subject_ids  : list   Override the subject list from meta.npz.
    window_sec   : float  Window length filter (must match preprocessed files).
    overlap_sec  : float  Overlap filter       (must match preprocessed files).
    alpha        : float  Ridge regularisation strength.
    """
    # ── resolve parameters from meta.npz ─────────────────────────────────────
    meta = load_meta(features_dir)
    if meta:
        win  = window_sec  if window_sec  is not None else meta["window_sec"]
        ol   = overlap_sec if overlap_sec is not None else meta["overlap_sec"]
        sids = subject_ids or meta["subject_ids"]
        print(f"\n  [meta] feat_dim={meta['feat_dim']}  "
              f"seed={meta['seed']}  subjects={meta['subject_ids']}")
    else:
        win  = window_sec  or WINDOW_SEC
        ol   = overlap_sec if overlap_sec is not None else OVERLAP_SEC
        sids = subject_ids or [s for s in range(2, 18) if s != 12]
        print("  [meta] meta.npz not found — using defaults")

    step_sec    = win - ol
    overlap_pct = 100 * ol / win

    print("\n" + "=" * 62)
    print("WESAD LOSO Training  —  Feedback Quantum Reservoir Computing")
    print(f"  Features dir : {features_dir}")
    print(f"  Window       : {win}s   Overlap : {ol}s "
          f"({overlap_pct:.0f}%)   Step : {step_sec}s")
    print(f"  Subjects     : {sids}")
    print(f"  Ridge alpha  : {alpha}")
    print("=" * 62 + "\n")

    print("Loading feature files ...")
    X_all, y_all, groups = load_all_features(features_dir, sids, win, ol)
    print(f"\n  Total: {len(y_all)} windows  feat_dim={X_all.shape[1]}\n")

    # ── LOSO ──────────────────────────────────────────────────────────────────
    logo     = LeaveOneGroupOut()
    scaler   = StandardScaler()
    fold_f1s = []
    all_preds, all_true = [], []

    print("--- LOSO Cross-Validation")

    for fold, (tr, te) in enumerate(logo.split(X_all, y_all, groups)):
        X_tr = scaler.fit_transform(X_all[tr])
        X_te = scaler.transform(X_all[te])

        clf = RidgeClassifier(alpha=alpha, class_weight="balanced")
        clf.fit(X_tr, y_all[tr])
        preds = clf.predict(X_te)

        f1 = f1_score(y_all[te], preds, average="macro", zero_division=0)
        fold_f1s.append(f1)
        all_preds.extend(preds)
        all_true.extend(y_all[te])

        test_sid = groups[te[0]]
        print(f"  Fold {fold+1:02d}  test=S{test_sid:02d}  "
              f"n_test={len(te):3d}  macro-F1={f1:.4f}")

    # ── results ───────────────────────────────────────────────────────────────
    print(f"Mean macro-F1 : {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    print(f"Min  macro-F1 : {np.min(fold_f1s):.4f}"
          f"Max : {np.max(fold_f1s):.4f}")

    print("\nOverall Classification Report:")
    print(classification_report(all_true, all_preds,
                                labels=list(range(len(CLASS_NAMES))),
                                target_names=CLASS_NAMES,
                                zero_division=0))

    cm = confusion_matrix(all_true, all_preds)
    print("Confusion Matrix  (rows=true, cols=predicted):")
    header = "            " + "  ".join(f"{n:>9}" for n in CLASS_NAMES)
    print(header)
    for i, lbl in enumerate(CLASS_NAMES):
        row = "  ".join(f"{cm[i, j]:9d}" for j in range(len(CLASS_NAMES)))
        print(f"  {lbl:<10}  {row}")
    print("=" * 62 + "\n")

    return fold_f1s, np.array(all_true), np.array(all_preds)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WESAD 3-class LOSO-CV on pre-extracted features.")
    parser.add_argument("--features", default="features", help="Directory of .npz feature files (default: ./features)." )
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="Subject IDs to include (default: all in meta.npz)." )
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge regularisation alpha (default: 1.0)." )
    parser.add_argument("--window", type=float, default=None,help="Window length in seconds (overrides meta.npz)." )
    parser.add_argument("--overlap", type=float, default=None, help="Overlap in seconds (overrides meta.npz)." )
    args = parser.parse_args()

    run_loso(
        features_dir = args.features,
        subject_ids  = args.subjects,
        window_sec   = args.window,
        overlap_sec  = args.overlap,
        alpha        = args.alpha,
    )
