"""
wesad_qrc_par.py
===================
Load raw WESAD pickles, apply baseline normalisation,
extract sliding-window reservoir features, and save per-subject .npz files.

Each worker gets its own reservoir weights (same seed → identical weights)

Usage
-----
  python wesad_qrc_par.py <wesad_root> [options]

  positional:
    wesad_root          Directory containing S2/S2.pkl, S3/S3.pkl, ...

  optional:
    --out  DIR          Output directory for .npz files  (default: ./features)
    --window  SEC       Window length in seconds          (default: 60)
    --overlap SEC       Overlap in seconds                (default: 0)
    --subjects  N [N …] Subject IDs to process            (default: all)
    --seed  INT         RNG seed for reservoirs           (default: 42)
    --jobs  INT         Parallel workers (-1 = all CPUs)  (default: -1)
    --force             Re-process even if .npz exists    (default: skip)

Output
------
  features/
    S2_w60_ol0.npz    ->  arrays:  X (n_windows, feat_dim)
                                   y (n_windows,)
                                   subject_id  (scalar)
                                   window_sec  (scalar)
                                   overlap_sec (scalar)
    S3_w60_ol0.npz
    ...
    meta.npz           ->  feat_dim, window_sec, overlap_sec, seed,
                           subject_ids (list of successfully processed IDs)
"""

import argparse
import os
import time
import pickle
import warnings

import numpy as np
from joblib import Parallel, delayed, cpu_count

warnings.filterwarnings("ignore")

# ── shared config & reservoir ────────────────────────────────────────────────
from wesad_config import *
"""
(
    SENSOR_GROUPS, LABEL_MAP, VALID_LABELS,
    WINDOW_SEC, OVERLAP_SEC, LABEL_FS, WASHOUT_FRAC,
    BASELINE_LABEL, BASELINE_TRIM, RANGE_NORM_KEYS,
    build_sub_reservoirs, build_fusion_reservoir,
)"""


# ─────────────────────────────────────────────────────────────────────────────
# 1.  BASELINE NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

def _upsample_mask(label_mask, n_label_samples, n_signal_samples):
    """
    Project a boolean mask from label-stream resolution to signal resolution
    via nearest-neighbour index mapping.
    """
    idx       = np.arange(n_signal_samples)
    label_idx = np.clip(
        (idx * n_label_samples / n_signal_samples).astype(int),
        0, n_label_samples - 1,
    )
    return label_mask[label_idx]


def _baseline_stats(arr, baseline_mask_signal, use_range=False):
    """
    Compute (mu, scale) from the middle (1 - 2*BASELINE_TRIM) fraction
    of baseline samples.

    use_range=True  ->  scale = peak-to-peak range  (for TEMP channels)
    use_range=False ->  scale = std                  (all other channels)

    Both are floored at 1e-8 to prevent division by zero.
    """
    vals = arr[baseline_mask_signal]
    n    = len(vals)

    if n == 0:
        vals = arr           # fallback: whole signal

    lo, hi  = int(BASELINE_TRIM * n), int((1 - BASELINE_TRIM) * n)
    trimmed = vals[lo:hi] if hi > lo else vals

    mu    = trimmed.mean(0, keepdims=True)
    scale = (trimmed.max(0, keepdims=True) - trimmed.min(0, keepdims=True)
             if use_range else trimmed.std(0, keepdims=True))
    scale[scale < 1e-8] = 1.0
    return mu, scale


def normalise_by_baseline(subject_data):
    """
    Normalise every signal channel against the subject's own baseline segment.

    Expresses each sample as "how many baseline-SDs away from personal rest",
    making cross-subject comparisons meaningful regardless of individual
    physiological baseline levels.

    - TEMP signals use peak-to-peak baseline range as the denominator
      (baseline std ~= 0 for slow-drifting skin temperature).
    - All other signals use baseline std.
    - The middle 80 % of the baseline is used to avoid warm-up artefacts.
    - If no baseline label is found, falls back to whole-signal z-score.
    """
    labels   = subject_data["labels"]
    n_labels = len(labels)
    bl_mask  = (labels == BASELINE_LABEL)

    if bl_mask.sum() == 0:
        print("    WARNING: no baseline label found -- using global z-score")

    result = {"labels": labels}

    for key in (k for k in subject_data if k != "labels"):
        arr   = subject_data[key].astype(np.float64)
        n_sig = len(arr)

        sig_bl_mask = (np.ones(n_sig, dtype=bool)
                       if bl_mask.sum() == 0
                       else _upsample_mask(bl_mask, n_labels, n_sig))

        mu, scale   = _baseline_stats(arr, sig_bl_mask,
                                      use_range=(key in RANGE_NORM_KEYS))
        result[key] = (arr - mu) / scale

    return result

def normalise_z(subject_data):
    labels   = subject_data["labels"]
    n_labels = len(labels)

    result = {"labels": labels}

    for key in subject_data:
        if key == "labels": continue
        arr   = subject_data[key].astype(np.float64)
        mu  = arr.mean(0, keepdims=True)
        std = arr.std(0,  keepdims=True)
        result[key] = (arr - mu) / std
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 2.  RAW DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_subject(pkl_path):
    """
    Load a WESAD subject pickle and apply baseline normalisation.

    Returns a dict of baseline-normalised numpy arrays keyed by signal name,
    plus 'labels'.  Returns None if the file does not exist.
    """
    if not os.path.exists(pkl_path):
        return None

    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    chest = data["signal"]["chest"]
    wrist = data["signal"]["wrist"]

    raw = dict(
        labels     = data["label"].flatten(),
        chest_ecg  = chest["ECG"].reshape(-1, 1),
        chest_eda  = chest["EDA"].reshape(-1, 1),
        chest_emg  = chest["EMG"].reshape(-1, 1),
        chest_resp = chest["Resp"].reshape(-1, 1),
        chest_temp = chest["Temp"].reshape(-1, 1),
        chest_acc  = chest["ACC"],                  # (T, 3)
        wrist_bvp  = wrist["BVP"].reshape(-1, 1),
        wrist_eda  = wrist["EDA"].reshape(-1, 1),
        wrist_temp = wrist["TEMP"].reshape(-1, 1),
        wrist_acc  = wrist["ACC"],                  # (T, 3)
    )

    return raw

# ─────────────────────────────────────────────────────────────────────────────
# 3.  WINDOWING
# ─────────────────────────────────────────────────────────────────────────────

def extract_windows(subject_data, window_sec=WINDOW_SEC, overlap_sec=OVERLAP_SEC):
    """
    Yield (mapped_label, {group_name: window_array}) for every valid
    sliding window.

    Parameters
    ----------
    window_sec  : int    Window length in seconds.
    overlap_sec : float  Overlap between consecutive windows in seconds.
                         0 = non-overlapping.  Must be in [0, window_sec).

    Label is assigned by majority vote over the 700-Hz label stream.
    Windows where the majority label is not in VALID_LABELS are skipped.
    """
    if not (0 <= overlap_sec < window_sec):
        raise ValueError(
            f"overlap_sec={overlap_sec} must be in [0, window_sec={window_sec})"
        )

    step_sec = window_sec - overlap_sec
    labels   = subject_data["labels"]
    n_labels = len(labels)

    win_700  = int(round(window_sec * LABEL_FS))
    step_700 = int(round(step_sec   * LABEL_FS))

    for start_700 in range(0, n_labels - win_700 + 1, step_700):
        end_700 = start_700 + win_700
        seg     = labels[start_700:end_700]
        unique, counts = np.unique(seg, return_counts=True)
        maj    = unique[counts.argmax()]
        if maj not in VALID_LABELS:
            continue
        mapped = LABEL_MAP[maj]

        group_wins = {}
        ok = True
        for gname, (sig_key, fs, _, _) in SENSOR_GROUPS.items():
            win_len   = int(round(window_sec * fs))
            start_sig = int(round(start_700 * fs / LABEL_FS))
            end_sig   = start_sig + win_len
            arr = subject_data[sig_key]
            if end_sig > len(arr):
                ok = False
                break
            group_wins[gname] = arr[start_sig:end_sig]  # already normalised

        if ok:
            yield mapped, group_wins


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RESERVOIR FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(subject_data, sub_reservoirs, fusion_reservoir=None,
                     window_sec=WINDOW_SEC, overlap_sec=OVERLAP_SEC):
    """
    Drive reservoirs with every sliding window and collect feature vectors.

    Per window:
      1. Each sub-reservoir processes its sensor group -> [mean,std,min,max].
      2. Sub-summaries are padded to equal length and stacked as time-steps
         for the fusion reservoir.
      3. Concat( all sub-summaries, fusion summary ) = one feature vector.

    Returns
    -------
    X : ndarray (n_windows, feat_dim)
    y : ndarray (n_windows,)          integer labels 0/1/2
    """
    X_list, y_list = [], []

    for label, group_wins in extract_windows(subject_data, window_sec, overlap_sec):
        sub_feats = []
        for gname, res in sub_reservoirs.items():
            U       = group_wins[gname]              ##  (win*fs, channels[1:3])
            washout = max(1, int(WASHOUT_FRAC * len(U)))
            feat    = res.run_window_summary(U, washout=washout)  ## (4*N_res, )
            sub_feats.append(feat)
        concat_feats = np.concatenate(sub_feats) 
        #print(concat_feats.shape)
        #ddwsdas
         
        if fusion_reservoir is not None:
            max_dim = max(f.shape[0] for f in sub_feats)   
            padded  = [np.pad(f, (0, max_dim - f.shape[0])) for f in sub_feats]
            U_fuse  = np.stack(padded)             # (n_groups, max_dim)  ## "time series of a number(u(t))" -> "sensor seriers" of "featuer"
            fuse_v  = fusion_reservoir.run_window_summary(U_fuse, washout=0)
            final   = np.concatenate([concat_feats, fuse_v])
        else:
            final = concat_feats

        X_list.append(final)
        y_list.append(label)

    if not X_list:
        return np.empty((0, 0)), np.empty(0, dtype=int)
    return np.array(X_list), np.array(y_list, dtype=int)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FEATURE FILE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def feature_filename(sid, window_sec, overlap_sec):
    ol     = float(overlap_sec)
    ol_str = str(int(ol)) if ol == int(ol) else str(ol).replace(".", "p")
    return f"S{sid}_w{int(window_sec)}_ol{ol_str}.npz"


def save_subject_features(out_dir, sid, X, y, window_sec, overlap_sec):
    fname = os.path.join(out_dir, feature_filename(sid, window_sec, overlap_sec))
    np.savez_compressed(
        fname,
        X           = X,
        y           = y,
        subject_id  = np.array(sid),
        window_sec  = np.array(window_sec),
        overlap_sec = np.array(overlap_sec),
    )
    return fname


def save_meta(out_dir, feat_dim, window_sec, overlap_sec, seed, subject_ids):
    np.savez(
        os.path.join(out_dir, "meta.npz"),
        feat_dim    = np.array(feat_dim),
        window_sec  = np.array(window_sec),
        overlap_sec = np.array(overlap_sec),
        seed        = np.array(seed),
        subject_ids = np.array(subject_ids),
    )


def load_meta(features_dir):
    """
    Load the meta.npz written by save_meta().
    Returns a dict with feat_dim, window_sec, overlap_sec, seed, subject_ids,
    or None if meta.npz does not exist.
    """
    meta_path = os.path.join(features_dir, "meta.npz")
    if not os.path.exists(meta_path):
        return None
    m = np.load(meta_path, allow_pickle=True)
    return {
        "feat_dim"    : int(m["feat_dim"]),
        "window_sec"  : float(m["window_sec"]),
        "overlap_sec" : float(m["overlap_sec"]),
        "seed"        : int(m["seed"]),
        "subject_ids" : m["subject_ids"].tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PARALLEL WORKER  (real data)
# ─────────────────────────────────────────────────────────────────────────────

def _process_one_subject(sid, pkl_path, out_dir,
                         window_sec, overlap_sec, seed, force, norm, fusion):
    """
    Worker function executed by each joblib process for real WESAD data.

    Each worker independently builds its own reservoir copies from the same
    seed, so weights are identical across workers and runs.  No shared mutable
    state -- workers only write to their own per-subject .npz file.

    Returns a result dict:
      status   : 'done' | 'cached' | 'skipped' | 'error'
      sid      : subject id
      n_win    : number of windows extracted  (0 if not done)
      feat_dim : feature dimension            (0 if not done)
      elapsed  : wall-clock seconds
      counts   : label counts dict  {bl, st, am}
      msg      : optional message / error string
    """
    out_file = os.path.join(out_dir, feature_filename(sid, window_sec, overlap_sec))

    # ── cache hit ────────────────────────────────────────────────────────────
    if os.path.exists(out_file) and not force:
        return dict(status="cached", sid=sid, n_win=0, feat_dim=0,
                    elapsed=0.0, counts={}, msg=out_file)

    # ── pkl missing ──────────────────────────────────────────────────────────
    if not os.path.exists(pkl_path):
        return dict(status="skipped", sid=sid, n_win=0, feat_dim=0,
                    elapsed=0.0, counts={}, msg=f"pkl not found: {pkl_path}")

    t0 = time.perf_counter()
    try:
        # Build reservoirs inside the worker (same seed -> same weights)
        sub_res    = build_sub_reservoirs(seed=seed)
        fusion_res = build_fusion_reservoir(seed=seed + 50) if fusion else None

        subj = load_subject(pkl_path)
        if   norm == "baseline": subj = normalise_by_baseline(subj)
        elif norm == "z":        subj = normalise_z(subj)

        if subj is None:
            return dict(status="skipped", sid=sid, n_win=0, feat_dim=0,
                        elapsed=time.perf_counter() - t0, counts={},
                        msg="load_subject returned None")

        X, y = extract_features(subj, sub_res, fusion_res,
                                 window_sec=window_sec,
                                 overlap_sec=overlap_sec)

        if len(y) == 0:
            return dict(status="skipped", sid=sid, n_win=0, feat_dim=0,
                        elapsed=time.perf_counter() - t0, counts={},
                        msg="no valid windows")

        save_subject_features(out_dir, sid, X, y, window_sec, overlap_sec)

        counts = {
            "bl": int(np.sum(y == 0)),
            "st": int(np.sum(y == 1)),
            "am": int(np.sum(y == 2)),
        }
        return dict(status="done", sid=sid, n_win=len(y),
                    feat_dim=X.shape[1], elapsed=time.perf_counter() - t0,
                    counts=counts, msg="")

    except Exception as exc:
        return dict(status="error", sid=sid, n_win=0, feat_dim=0,
                    elapsed=time.perf_counter() - t0, counts={},
                    msg=str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN PREPROCESSING LOOP  (parallel)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_SUBJECT_IDS = [s for s in range(2, 18) if s != 12]


def preprocess(wesad_root, out_dir, window_sec, overlap_sec, seed,
               subject_ids, force, n_jobs=-1, norm="baseline", fusion=False):
    """
    Load each subject in parallel, extract reservoir features, save .npz.

    Parameters
    ----------
    wesad_root  : str   Root directory of WESAD dataset.
    out_dir     : str   Output directory for .npz files.
    window_sec  : int   Window length in seconds.
    overlap_sec : float Overlap in seconds (0 = non-overlapping).
    seed        : int   RNG seed -- same seed reproduces identical weights.
    subject_ids : list  Subject IDs to process.
    force       : bool  Re-process even if .npz already exists.
    n_jobs      : int   Parallel workers.  -1 = all CPUs, 1 = serial.
    """
    os.makedirs(out_dir, exist_ok=True)

    step_sec    = window_sec - overlap_sec
    overlap_pct = 100 * overlap_sec / window_sec
    n_workers   = cpu_count() if n_jobs == -1 else min(n_jobs, len(subject_ids))

    print("\n" + "=" * 62)
    print("WESAD Preprocessing  --  Feedback Quantum Reservoir Features")
    print(f"  WESAD root  : {wesad_root}")
    print(f"  Output dir  : {out_dir}")
    print(f"  Window      : {window_sec}s   Overlap : {overlap_sec}s "
          f"({overlap_pct:.0f}%)   Step : {step_sec}s")
    print(f"  Subjects    : {subject_ids}")
    print(f"  Seed        : {seed}")
    print(f"  Norm        : {norm}")
    print(f"  Workers     : {n_workers}  (n_jobs={n_jobs})")
    print(f"  Fusion      : {fusion}")
    print("=" * 62 + "\n")

    pkl_paths = [
        os.path.join(wesad_root, f"S{sid}", f"S{sid}.pkl")
        for sid in subject_ids
    ]

    total_start = time.perf_counter()

    # loky backend: separate processes, no GIL, no shared state.
    # Each worker independently reconstructs the same reservoir from seed.
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_process_one_subject)(
            sid, pkl, out_dir, window_sec, overlap_sec, seed, force, norm, fusion
        )
        for sid, pkl in zip(subject_ids, pkl_paths)
    )

    # Print results in subject-ID order regardless of completion order
    processed = []
    feat_dim  = None

    for r in sorted(results, key=lambda x: x["sid"]):
        sid = r["sid"]
        if r["status"] == "cached":
            print(f"  S{sid:02d}: cache hit  -- {r['msg']}  (skipping)")
            processed.append(sid)
        elif r["status"] == "done":
            c = r["counts"]
            print(f"  S{sid:02d}: {r['n_win']:3d} windows "
                  f"(bl={c['bl']}, st={c['st']}, am={c['am']})  "
                  f"feat_dim={r['feat_dim']}  [{r['elapsed']:.1f}s]")
            processed.append(sid)
            feat_dim = r["feat_dim"]
        elif r["status"] == "skipped":
            print(f"  S{sid:02d}: skipped -- {r['msg']}")
        elif r["status"] == "error":
            print(f"  S{sid:02d}: ERROR -- {r['msg']}")

    if feat_dim is None and processed:
        first    = os.path.join(out_dir,
                                feature_filename(processed[0], window_sec, overlap_sec))
        feat_dim = int(np.load(first)["X"].shape[1])

    if processed and feat_dim is not None:
        save_meta(out_dir, feat_dim, window_sec, overlap_sec, seed, processed)

    total = time.perf_counter() - total_start
    print(f"\nDone.  {len(processed)} subjects  "
          f"feat_dim={feat_dim}  total={total:.1f}s")
    print(f"Features saved to: {out_dir}/\n")
    return processed


# ─────────────────────────────────────────────────────────────────────────────
# 8.  SYNTHETIC SUBJECT GENERATOR  (for testing without real data)
# ─────────────────────────────────────────────────────────────────────────────

def make_synthetic_subject(n_windows=20, seed=0):
    """
    Generate a synthetic WESAD-shaped subject dict with class-separable
    signals and a large subject-level baseline offset (to exercise baseline
    normalisation).  Guarantees all 3 label classes are present.
    """
    rng = np.random.default_rng(seed)

    # Guarantee >=2 baseline windows (for normalise_by_baseline)
    # and at least 1 window per class so all 3 labels always appear.
    n_bl   = max(2, n_windows // 3)
    n_st   = max(1, n_windows // 3)
    n_am   = max(1, n_windows - n_bl - n_st)
    window_labels = np.concatenate([
        np.ones(n_bl,         dtype=int),   # 1 = baseline
        np.full(n_st, 2,      dtype=int),   # 2 = stress
        np.full(n_am, 3,      dtype=int),   # 3 = amusement
    ])
    rng.shuffle(window_labels)

    labels = np.repeat(window_labels, WINDOW_SEC * LABEL_FS)
    offset = rng.uniform(-5, 5)   # dramatic inter-subject baseline offset

    def _sig(fs, ch=1, class_shift=False):
        n   = n_windows * WINDOW_SEC * fs
        sig = rng.standard_normal((n, ch)) + offset
        if class_shift:
            for w_idx, lbl in enumerate(window_labels):
                s = w_idx * WINDOW_SEC * fs
                e = s     + WINDOW_SEC * fs
                if e <= n:
                    sig[s:e] += (lbl - 2) * 0.5
        return sig

    raw = dict(
        labels     = labels,
        chest_ecg  = _sig(700, 1, class_shift=True),
        chest_eda  = _sig(700, 1, class_shift=True),
        chest_emg  = _sig(700, 1),
        chest_resp = _sig(700, 1, class_shift=True),
        chest_temp = _sig(700, 1),
        chest_acc  = _sig(700, 3),
        wrist_bvp  = _sig(64,  1, class_shift=True),
        wrist_eda  = _sig(4,   1, class_shift=True),
        wrist_temp = _sig(4,   1),
        wrist_acc  = _sig(32,  3),
    )
    return normalise_by_baseline(raw)


def _process_one_synthetic(sid, out_dir, window_sec, overlap_sec,
                            seed, n_windows, force, fusion):
    """Worker for parallel synthetic preprocessing."""
    out_file = os.path.join(out_dir, feature_filename(sid, window_sec, overlap_sec))

    if os.path.exists(out_file) and not force:
        return dict(status="cached", sid=sid, n_win=0, feat_dim=0,
                    elapsed=0.0, counts={}, msg=out_file)

    t0 = time.perf_counter()
    try:
        sub_res    = build_sub_reservoirs(seed=seed)
        fusion_res = build_fusion_reservoir(seed=seed + 50) if fusion else None

        subj = make_synthetic_subject(n_windows=n_windows, seed=seed + sid)
        X, y = extract_features(subj, sub_res, fusion_res,
                                 window_sec=window_sec, overlap_sec=overlap_sec)

        if len(y) == 0:
            return dict(status="skipped", sid=sid, n_win=0, feat_dim=0,
                        elapsed=time.perf_counter() - t0, counts={},
                        msg="no valid windows")

        save_subject_features(out_dir, sid, X, y, window_sec, overlap_sec)
        counts = {
            "bl": int(np.sum(y == 0)),
            "st": int(np.sum(y == 1)),
            "am": int(np.sum(y == 2)),
        }
        return dict(status="done", sid=sid, n_win=len(y),
                    feat_dim=X.shape[1], elapsed=time.perf_counter() - t0,
                    counts=counts, msg="")

    except Exception as exc:
        return dict(status="error", sid=sid, n_win=0, feat_dim=0,
                    elapsed=time.perf_counter() - t0, counts={},
                    msg=str(exc))


def preprocess_synthetic(out_dir, n_subjects=6, n_windows=20, seed=42,
                         window_sec=WINDOW_SEC, overlap_sec=OVERLAP_SEC,
                         force=False, n_jobs=-1, fusion=False):
    """
    Run the full preprocessing pipeline on synthetic data in parallel.
    Useful for verifying correctness without the real WESAD dataset.
    """
    os.makedirs(out_dir, exist_ok=True)
    n_workers = cpu_count() if n_jobs == -1 else min(n_jobs, n_subjects)

    print("\n" + "=" * 62)
    print("SYNTHETIC Preprocessing  --  no real WESAD data needed")
    print(f"  {n_subjects} subjects x ~{n_windows} windows each")
    print(f"  Window={window_sec}s  Overlap={overlap_sec}s  Seed={seed}")
    print(f"  Workers={n_workers}  (n_jobs={n_jobs})")
    print(f"  Fusion={fusion}")
    print("=" * 62 + "\n")

    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=1)(
        delayed(_process_one_synthetic)(
            sid, out_dir, window_sec, overlap_sec, seed, n_windows, force, fusion
        )
        for sid in range(n_subjects)
    )

    processed = []
    feat_dim  = None

    for r in sorted(results, key=lambda x: x["sid"]):
        sid = r["sid"]
        if r["status"] == "cached":
            print(f"  S{sid}: cache hit -- skipping")
            processed.append(sid)
        elif r["status"] == "done":
            c = r["counts"]
            print(f"  S{sid}: {r['n_win']:3d} windows "
                  f"(bl={c['bl']}, st={c['st']}, am={c['am']})  "
                  f"feat_dim={r['feat_dim']}  [{r['elapsed']:.1f}s]")
            processed.append(sid)
            feat_dim = r["feat_dim"]
        elif r["status"] == "skipped":
            print(f"  S{sid}: skipped -- {r['msg']}")
        elif r["status"] == "error":
            print(f"  S{sid}: ERROR -- {r['msg']}")

    if feat_dim is None and processed:
        first    = os.path.join(out_dir,
                                feature_filename(processed[0], window_sec, overlap_sec))
        feat_dim = int(np.load(first)["X"].shape[1])

    if processed and feat_dim is not None:
        save_meta(out_dir, feat_dim, window_sec, overlap_sec, seed, processed)

    print(f"\nSynthetic features saved to: {out_dir}/\n")
    return processed


# ─────────────────────────────────────────────────────────────────────────────
# 9.  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess WESAD: extract reservoir features -> .npz files."
    )
    parser.add_argument(
        "wesad_root", nargs="?", default=None,
        help="Path to WESAD root dir (contains S2/, S3/, ...). "
             "Omit to run synthetic demo.",
    )
    parser.add_argument(
        "--out", default="features",
        help="Output directory for .npz feature files (default: ./features).",
    )
    parser.add_argument(
        "--window", type=float, default=WINDOW_SEC,
        help=f"Window length in seconds (default: {WINDOW_SEC}).",
    )
    parser.add_argument(
        "--overlap", type=float, default=OVERLAP_SEC,
        help=f"Overlap in seconds (default: {OVERLAP_SEC}). Must be < --window.",
    )
    parser.add_argument(
        "--subjects", type=int, nargs="+", default=None,
        help="Subject IDs to process (default: 2-17 excl. 12).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for reservoir weights (default: 42).",
    )
    parser.add_argument(
        "--jobs", type=int, default=-1,
        help="Parallel workers: -1 = all CPUs, 1 = serial (default: -1).",
    )
    parser.add_argument("--norm", default="baseline", help="Normalization by baseline or by usual standardization" )
    parser.add_argument("--force", action="store_true", help="Re-process subjects even if their .npz already exists." )
    parser.add_argument("--fusion", action="store_true")
    args = parser.parse_args()

    if args.wesad_root:
        subject_ids = args.subjects or DEFAULT_SUBJECT_IDS
        preprocess(
            wesad_root  = args.wesad_root,
            out_dir     = args.out,
            window_sec  = int(args.window),
            overlap_sec = args.overlap,
            seed        = args.seed,
            subject_ids = subject_ids,
            force       = args.force,
            fusion      = args.fusion,
            norm        = args.norm,
            n_jobs      = args.jobs,
        )
    else:
        print("No wesad_root given -- running synthetic demo.\n")
        preprocess_synthetic(
            out_dir     = args.out,
            window_sec  = int(args.window),
            overlap_sec = args.overlap,
            seed        = args.seed,
            force       = args.force,
            fusion      = args.fusion,
            n_jobs      = args.jobs,
        )
