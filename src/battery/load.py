"""Load the raw batch files: 124 cells from the paper, plus the unseen 2019 batch.

The HDF5 layout, exclusions, continuation merges and split indices follow the authors'
public "Load Data" notebook (github.com/rdbraatz/data-driven-prediction-of-battery-
cycle-life-before-capacity-degradation). Run with:  python -m battery.load
"""
from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "cells.pkl"
UNSEEN = ROOT / "data" / "processed" / "unseen.pkl"

BATCH_DATES = {1: "2017-05-12", 2: "2017-06-30", 3: "2018-04-12", 4: "2019-01-24"}  # 4: unseen batch
SUFFIX = "_batchdata_updated_struct_errorcorrect.mat"

# Q(V) and the temperature integral are kept for early cycles only: every model in this
# project uses at most cycle 100, and all cycles would take several hundred MB.
N_EARLY = 110

# Q(V) is stored on the same grid for every cell in all three files.
VOLTAGE = np.linspace(3.5, 2.0, 1000)

# Normal samples are ~0.08 min apart; every faulty gap in cycles 2-100 exceeds 100 min.
MAX_GAP_MIN = 10.0

# Cells the authors drop, by 0-based position in each file.
EXCLUDED = {
    1: {i: "never reached 80% capacity" for i in (8, 10, 12, 13, 22)},
    2: {},
    3: {i: "noisy channel" for i in (2, 23, 32, 37, 42, 43)},
}

# Batch 1 cells whose test continued in batch 2:
# batch 2 position -> (batch 1 position, cycles added to cycle life by the authors).
CONTINUED = {7: (0, 662), 8: (1, 981), 9: (2, 1060), 15: (3, 208), 16: (4, 482)}

# Labeled 4.8C in the files, but the measured charging current is 4.36C, as in the paper's
# Supplementary Table 9.
POLICY_FIX = {f"b3c{i}": "4.36C(80%)-4.36C" for i in (7, 10, 16, 45)}

SUMMARY_FIELDS = {
    "cycle": "cycle",
    "QD": "QDischarge",
    "QC": "QCharge",
    "IR": "IR",
    "Tavg": "Tavg",
    "Tmin": "Tmin",
    "Tmax": "Tmax",
    "chargetime": "chargetime",
}


def raw_path(batch: int) -> Path:
    return RAW / f"{BATCH_DATES[batch]}{SUFFIX}"


def _text(f: h5py.File, ref) -> str:
    """MATLAB strings are stored as arrays of character codes."""
    return "".join(chr(int(c)) for c in np.asarray(f[ref]).ravel() if c)


def _barcode(f: h5py.File, ref) -> str:
    """Decode a barcode saved as a MATLAB string object.

    The cell holds only an object id (element 4). The characters sit in the file's
    MCOS table as a length (element 4) followed by packed UTF-16 code units.
    """
    object_id = int(np.asarray(f[ref]).ravel()[4])
    raw = np.asarray(f[f["#subsystem#/MCOS"][0, object_id + 1]]).ravel()
    return raw[5:].tobytes().decode("utf-16-le")[: int(raw[4])].upper()


def row(cycle: int) -> int:
    """Array row of a cycle number. The files count cycles from 1, so cycle 100 is row 99.

    In batch 1, cycle 1 is an all-zero placeholder, so features start at cycle 2.
    """
    return cycle - 1


def temperature_time_integral(t: np.ndarray, temp: np.ndarray, max_gap: float = np.inf,
                              backward: bool = False) -> float:
    """Trapezoidal integral of can temperature over time in one cycle (deg C * min).

    Clock jumps longer than max_gap minutes, forward or backward, are left out.
    backward=True keeps backward jumps: the bug present when the unseen batch was first
    scored, kept only so that the one-shot result can be reproduced (NOTES.md).
    """
    if t.size < 2 or t.size != temp.size:
        return float("nan")
    dt = np.diff(t)
    keep = (dt if backward else np.abs(dt)) <= max_gap
    return float(np.sum((dt * (temp[1:] + temp[:-1]) / 2)[keep]))


def read_batch(batch: int) -> list[dict]:
    """Read every cell in one raw file, before exclusions and merges."""
    cells = []
    with h5py.File(raw_path(batch), "r") as f:
        b = f["batch"]
        for i in range(b["summary"].shape[0]):
            s = f[b["summary"][i, 0]]
            summary = {k: np.asarray(s[v]).ravel().astype(float) for k, v in SUMMARY_FIELDS.items()}
            cyc = f[b["cycles"][i, 0]]
            n = min(N_EARLY, cyc["Qdlin"].shape[0])
            qdlin = np.full((n, 1000), np.nan, dtype=np.float32)
            t_int = np.full(n, np.nan)
            t_int_nogap = np.full(n, np.nan)
            t_int_first_run = np.full(n, np.nan)
            for j in range(n):
                q = np.asarray(f[cyc["Qdlin"][j, 0]]).ravel()
                if q.size == 1000:
                    qdlin[j] = q
                t = np.asarray(f[cyc["t"][j, 0]]).ravel().astype(float)
                temp = np.asarray(f[cyc["T"][j, 0]]).ravel().astype(float)
                t_int[j] = temperature_time_integral(t, temp)
                t_int_nogap[j] = temperature_time_integral(t, temp, MAX_GAP_MIN)
                t_int_first_run[j] = temperature_time_integral(t, temp, MAX_GAP_MIN, backward=True)
            cells.append(
                {
                    "cell_id": f"b{batch}c{i}",
                    "batch": batch,
                    "batch_date": BATCH_DATES[batch],
                    "index": i,
                    "barcode": _barcode(f, b["barcode"][i, 0]),
                    "policy": POLICY_FIX.get(f"b{batch}c{i}", _text(f, b["policy_readable"][i, 0])
                                             .removesuffix("-newstructure")),
                    "cycle_life": float(np.asarray(f[b["cycle_life"][i, 0]]).ravel()[0]),
                    "summary": summary,
                    "Qdlin": qdlin,
                    "T_integral": t_int,
                    "T_integral_nogap": t_int_nogap,
                    "T_integral_first_run": t_int_first_run,
                }
            )
    return cells


def merge_continued(batch1: list[dict], batch2: list[dict]) -> list[dict]:
    """Append batch 2 continuations to their batch 1 cells; return the rest of batch 2."""
    for j, (i, added) in CONTINUED.items():
        head, tail = batch1[i], batch2[j]
        if head["barcode"] != tail["barcode"]:
            raise ValueError(f"{head['cell_id']} and {tail['cell_id']} are different cells")
        n_head = head["summary"]["cycle"].size
        for k in head["summary"]:
            extra = tail["summary"][k] + (n_head if k == "cycle" else 0)
            head["summary"][k] = np.concatenate([head["summary"][k], extra])
        head["cycle_life"] += added
        head["continued_as"] = tail["cell_id"]
    return [c for c in batch2 if c["index"] not in CONTINUED]


def assign_splits(cells: list[dict]) -> None:
    """Paper split: batches 1+2 alternate primary test / train; batch 3 is secondary."""
    dev = [c for c in cells if c["batch"] in (1, 2)]
    primary = set(range(0, len(dev), 2)) | {83}
    for k, c in enumerate(dev):
        c["split"] = "primary" if k in primary else "train"
    for c in cells:
        if c["batch"] == 3:
            c["split"] = "secondary"


def build() -> list[dict]:
    # Two workers: each holds one multi-GB file open, so this stays light on memory.
    with ProcessPoolExecutor(max_workers=2) as pool:
        raw = dict(zip((1, 2, 3), pool.map(read_batch, (1, 2, 3))))
    raw[2] = merge_continued(raw[1], raw[2])
    cells = [c for b in (1, 2, 3) for c in raw[b] if c["index"] not in EXCLUDED[b]]
    assign_splits(cells)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED, "wb") as fh:
        pickle.dump(cells, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return cells


def load_cells() -> list[dict]:
    """Return the processed cells, building them from the raw files if needed."""
    if not PROCESSED.exists():
        return build()
    with open(PROCESSED, "rb") as fh:
        return pickle.load(fh)



def load_unseen(first_run: bool = False) -> list[dict]:
    """The 45 cells of the 2019 batch, which no model was trained or tuned on.

    first_run=True returns the data as it was when the one-shot test was run.
    """
    if not UNSEEN.exists():
        cells = [{**c, "split": "unseen"} for c in read_batch(4)]
        UNSEEN.parent.mkdir(parents=True, exist_ok=True)
        with open(UNSEEN, "wb") as fh:
            pickle.dump(cells, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(UNSEEN, "rb") as fh:
        cells = pickle.load(fh)
    if first_run:
        cells = [{**c, "T_integral_nogap": c["T_integral_first_run"]} for c in cells]
    return cells


if __name__ == "__main__":
    print(f"{len(build())} cells written to {PROCESSED.relative_to(ROOT)}")
