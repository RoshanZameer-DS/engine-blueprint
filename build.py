"""Build index.html: the blueprint page with the FD001 engine histories inside it.

Reads the existing predictive-maintenance project (read only). Run: python build.py
Predictions are out-of-fold: each engine is scored by a model that did not train on it.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SRC = Path(os.environ.get("ENGINE_SRC", Path.home() / "github-portfolio" / "aviation-engine-predictive-maintenance"))
BASE = 20  # cycles that define "this engine when it was fresh"

SECTIONS = [
    {"id": "fan", "name": "Fan", "sensors": [("s8", "Fan speed"), ("s13", "Corrected fan speed"), ("s15", "Bypass ratio")]},
    {"id": "lpc", "name": "Low-pressure compressor", "sensors": [("s2", "Outlet temperature")]},
    {"id": "hpc", "name": "High-pressure compressor", "sensors": [("s3", "Outlet temperature"), ("s7", "Outlet pressure"),
                                                                 ("s11", "Outlet static pressure"), ("s17", "Bleed enthalpy")]},
    {"id": "comb", "name": "Combustor", "sensors": [("s12", "Fuel flow to pressure ratio")]},
    {"id": "hpt", "name": "High-pressure turbine", "sensors": [("s9", "Core speed"), ("s14", "Corrected core speed"),
                                                              ("s20", "Coolant bleed")]},
    {"id": "lpt", "name": "Low-pressure turbine", "sensors": [("s4", "Outlet temperature"), ("s21", "Coolant bleed")]},
]
SENSORS = [s for sec in SECTIONS for s, _ in sec["sensors"]]


def drift(x: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Smoothed distance from the engine's own early average, in fleet standard deviations. Past cycles only."""
    smooth = pd.DataFrame(x).ewm(span=10, adjust=False).mean().to_numpy()
    seen = np.arange(1, len(x) + 1)[:, None]
    base = np.cumsum(x, axis=0) / seen  # running mean while fewer than BASE cycles exist
    base[BASE:] = base[BASE - 1]
    return (smooth - base) / sd


def payload() -> dict:
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    raw = pd.read_csv(SRC / "data" / "raw" / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
    oof = pd.read_csv(SRC / "artifacts" / "oof_predictions.csv.gz")
    oof = oof[oof.fd == "FD001"]
    sd = raw[SENSORS].std().to_numpy()
    engines = []
    for unit, g in raw.sort_values(["unit", "cycle"]).groupby("unit"):
        o = oof[oof.unit == unit].sort_values("cycle")
        assert len(o) == len(g), f"engine {unit}: predictions and readings differ"
        d = drift(g[SENSORS].to_numpy(), sd)
        engines.append({
            "unit": int(unit), "life": len(g),
            # same 3-cycle smoothing the maintenance policy uses
            "pred": o["pred"].rolling(3, min_periods=1).mean().round().astype(int).tolist(),
            "drift": {s: np.round(d[:, i], 2).tolist() for i, s in enumerate(SENSORS)},
        })
    return {"sections": SECTIONS, "engines": engines}


def build() -> Path:
    html = (HERE / "template.html").read_text(encoding="utf-8")
    out = HERE / "index.html"
    out.write_text(html.replace("__DATA__", json.dumps(payload(), separators=(",", ":"))), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
