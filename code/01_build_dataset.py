"""
Build the tensor cache for the Frontiers AI/DL paper (fast pipeline).

Per-participant processing:
  - load 9 sessions of HS_P{p}_S{s}.mat
  - load trial metadata from P{p}_AllLifts.mat
  - extract one 1-s sustained-hold epoch per trial
  - EEG: detrend + CAR + BP 1-100 Hz + notch 50 Hz (no ICA)
  - EMG: detrend + BP 20-500 Hz + notch 50 Hz + decimate 4 kHz -> 500 Hz
  - INTERFERENCE EMG only (no rectification)
  - per-trial z-score per channel for both modalities, computed on full session
    before epoching (so the same scaling applies across trials of one session)

Cache layout, one .npz per participant under  Second_dataset/cache/P{p}.npz:
  eeg          float32 (n_trials, 32, 500)
  emg          float32 (n_trials, 5,  500)
  y_weight     int8    (n_trials,)   in {0,1,2}        -- 165, 330, 660 g
  y_surface    int8    (n_trials,)   in {0,1,2}        -- sandpaper, suede, silk
  session      int8    (n_trials,)
  lift_in_run  int16   (n_trials,)
  valid_mask   bool    (n_trials,)

Rationale for skipping ICA: the TNSRE paper used ICA for clean coherence
estimates because coherence is sensitive to non-neural artifact (blinks, line
noise, drift). For deep models we keep the raw conditioned signal; the network
can learn to discount artifact patterns and any preprocessing equivalent of
ICA can be added as an ablation. Skipping ICA also makes the pipeline run
within the workspace timing budget.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import butter, decimate, filtfilt, iirnotch

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE_DIR = DATA_DIR / "cache_v2"
CACHE_DIR.mkdir(exist_ok=True)

FS_EEG = 500
FS_EMG = 4000
FS_TARGET = 500
WIN_S = 1.0
WIN_SAMPLES = int(WIN_S * FS_TARGET)

WEIGHT_CODE = {1: 0, 2: 1, 4: 2}    # CurW codes -> 165, 330, 660 g
SURFACE_CODE = {1: 0, 2: 1, 3: 2}   # CurS codes -> sandpaper, suede, silk


# -------------------- filters (cached coefficients) --------------------
_B_EEG, _A_EEG = butter(4, [1.0 / 250, 100.0 / 250], btype="band")
_B_EMG, _A_EMG = butter(4, [20.0 / 2000, 500.0 / 2000], btype="band")
_BN_EEG, _AN_EEG = iirnotch(50.0, 30.0, FS_EEG)
_BN_EMG, _AN_EMG = iirnotch(50.0, 30.0, FS_EMG)


def preprocess_eeg(eeg):
    x = eeg.astype(np.float32, copy=False) - eeg.mean(axis=0).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)                  # CAR
    x = filtfilt(_B_EEG, _A_EEG, x, axis=0).astype(np.float32)
    x = filtfilt(_BN_EEG, _AN_EEG, x, axis=0).astype(np.float32)
    # per-channel z-score across the session
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (x / sd).astype(np.float32)


def preprocess_emg(emg):
    x = emg.astype(np.float32, copy=False) - emg.mean(axis=0).astype(np.float32)
    x = filtfilt(_B_EMG, _A_EMG, x, axis=0).astype(np.float32)
    x = filtfilt(_BN_EMG, _AN_EMG, x, axis=0).astype(np.float32)
    x = decimate(x, 4, ftype="iir", zero_phase=True, axis=0)
    x = decimate(x, 2, ftype="iir", zero_phase=True, axis=0).astype(np.float32)
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (x / sd).astype(np.float32)


# -------------------- hold-window detection --------------------
def find_hold_window(lf, fs, t_lift, t_repl):
    i0 = max(0, int(t_lift * fs))
    i1 = min(len(lf), int(t_repl * fs))
    if i1 - i0 < int(0.5 * fs):
        return None
    seg = lf[i0:i1]
    peak = seg.max()
    if peak <= 0:
        return None
    mask = seg > 0.70 * peak
    if not mask.any():
        return None
    diffs = np.diff(mask.astype(np.int8))
    starts = np.where(diffs == 1)[0] + 1
    ends = np.where(diffs == -1)[0] + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, len(mask)]
    lengths = ends - starts
    k = lengths.argmax()
    s, e = i0 + starts[k], i0 + ends[k]
    trim = int(0.300 * fs)
    s += trim
    e -= trim
    if e - s < int(1.5 * fs):
        return None
    return s, e


def fallback_window(t_ledon, t_ledoff, fs):
    s = int((t_ledon + 1.0) * fs)
    e = int((t_ledoff - 0.5) * fs)
    if e - s < int(1.5 * fs):
        return None
    return s, e


def crop_common_window(s, e, n_samples):
    centre = (s + e) // 2
    half = WIN_SAMPLES // 2
    a = max(0, centre - half)
    b = a + WIN_SAMPLES
    if b > n_samples:
        b = n_samples
        a = b - WIN_SAMPLES
    return a, b


# -------------------- per-participant build --------------------
def load_alllifts(p):
    m = sio.loadmat(DATA_DIR / f"P{p}_AllLifts.mat", squeeze_me=True, struct_as_record=False)
    P = m["P"]
    cols = list(P.ColNames)
    return P.AllLifts, {c: i for i, c in enumerate(cols)}


def build_participant(p):
    t0 = time.time()
    print(f"\n=== P{p:02d} ===", flush=True)
    lifts, ix = load_alllifts(p)

    eeg_e, emg_e = [], []
    yw, ys, sess, lid, valid = [], [], [], [], []
    n_sess = 0

    for run in range(1, 10):
        path = DATA_DIR / f"HS_P{p}_S{run}.mat"
        if not path.exists():
            continue
        ts = time.time()
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        hs = m["hs"]
        eeg = preprocess_eeg(hs.eeg.sig)
        emg = preprocess_emg(hs.emg.sig)
        kin = hs.kin.sig
        lf = (kin[:, 16] + kin[:, 17]).astype(np.float32)

        run_lifts = lifts[lifts[:, ix["Run"]] == run]
        for r in run_lifts:
            t_start = r[ix["StartTime"]]
            t_lift = r[ix["tLiftOff"]] + t_start if not np.isnan(r[ix["tLiftOff"]]) else np.nan
            t_repl = r[ix["tReplace"]] + t_start if not np.isnan(r[ix["tReplace"]]) else np.nan
            t_on = r[ix["LEDOn"]] + t_start
            t_off = r[ix["LEDOff"]] + t_start
            cw = int(r[ix["CurW"]]) if not np.isnan(r[ix["CurW"]]) else -1
            cs = int(r[ix["CurS"]]) if not np.isnan(r[ix["CurS"]]) else -1
            lift_no = int(r[ix["Lift"]])

            window = None
            if not (np.isnan(t_lift) or np.isnan(t_repl)):
                window = find_hold_window(lf, FS_EEG, t_lift, t_repl)
            if window is None:
                window = fallback_window(t_on, t_off, FS_EEG)

            if window is None:
                eeg_e.append(np.zeros((32, WIN_SAMPLES), dtype=np.float32))
                emg_e.append(np.zeros((5, WIN_SAMPLES), dtype=np.float32))
                yw.append(WEIGHT_CODE.get(cw, -1)); ys.append(SURFACE_CODE.get(cs, -1))
                sess.append(run); lid.append(lift_no); valid.append(False)
                continue
            s_idx, e_idx = window
            a, b = crop_common_window(s_idx, e_idx, eeg.shape[0])
            if b - a != WIN_SAMPLES:
                eeg_e.append(np.zeros((32, WIN_SAMPLES), dtype=np.float32))
                emg_e.append(np.zeros((5, WIN_SAMPLES), dtype=np.float32))
                yw.append(WEIGHT_CODE.get(cw, -1)); ys.append(SURFACE_CODE.get(cs, -1))
                sess.append(run); lid.append(lift_no); valid.append(False)
                continue

            eeg_e.append(eeg[a:b, :].T.copy())
            emg_e.append(emg[a:b, :].T.copy())
            yw.append(WEIGHT_CODE.get(cw, -1)); ys.append(SURFACE_CODE.get(cs, -1))
            sess.append(run); lid.append(lift_no); valid.append(True)

        n_sess += 1
        print(f"  S{run}: {len(run_lifts):3d} trials in {time.time()-ts:.1f}s", flush=True)

    out = dict(
        eeg=np.stack(eeg_e, 0).astype(np.float32),
        emg=np.stack(emg_e, 0).astype(np.float32),
        y_weight=np.asarray(yw, dtype=np.int8),
        y_surface=np.asarray(ys, dtype=np.int8),
        session=np.asarray(sess, dtype=np.int8),
        lift_in_run=np.asarray(lid, dtype=np.int16),
        valid_mask=np.asarray(valid, dtype=bool),
    )
    n_valid = int(out["valid_mask"].sum())
    print(f"P{p:02d}: {out['eeg'].shape[0]} trials ({n_valid} valid), "
          f"{n_sess} sessions, total {time.time()-t0:.1f}s", flush=True)
    return out


def save_participant(p, blob):
    pass  # save handled in main() via /tmp + mv


def main():
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    if args:
        ps = [int(x) for x in args]
    else:
        ps = list(range(1, 13))
    for p in ps:
        out = CACHE_DIR / f"P{p}.npz"
        if not force and out.exists() and out.stat().st_size > 1024:
            try:
                _ = np.load(out)["valid_mask"]
                print(f"P{p:02d}: cache exists & valid, skip", flush=True)
                continue
            except Exception as e:
                print(f"P{p:02d}: cache exists but unreadable ({e}), rebuilding", flush=True)
        blob = build_participant(p)
        # write to /tmp first, then mv to cache (works around OneDrive write locks)
        tmp_path = Path("/tmp") / f"P{p}.npz"
        np.savez_compressed(tmp_path, **blob)
        import shutil
        shutil.move(str(tmp_path), str(out))
        print(f"  saved {out.name} ({out.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
