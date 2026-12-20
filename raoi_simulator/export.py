# -*- coding: utf-8 -*-
"""
Exportación de resultados a Excel (.xlsx).

Hojas: runs (una fila por corrida), summary (formato largo: condición × métrica),
medians (formato ancho), meta (reproducibilidad).
"""

import datetime
import json
import os
import platform
import subprocess
from typing import Optional

import numpy as np
import pandas as pd

from . import config, fuzzy_influence

_CONDITION_COLS = ["condition_id", "w_I_mode", "rule_set", "individuals",
                   "n_predators", "n_preys", "obstacle_scenario"]


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or "n/d"
    except (OSError, subprocess.SubprocessError):
        return "n/d"


def _w_i_mode(df: pd.DataFrame) -> pd.Series:
    return df["use_fuzzy"].astype(int).map({0: "fixed", 1: "fuzzy"})


def _summary_long(df: pd.DataFrame, cond_cols: list, metric_keys: list) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(cond_cols, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(cond_cols, key))
        for m in metric_keys:
            v = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(dtype=float)
            rows.append({
                **base, "metric": m, "n_valid": int(v.size), "n_runs": int(len(g)),
                "median": float(np.median(v)) if v.size else np.nan,
                "q1":     float(np.percentile(v, 25)) if v.size else np.nan,
                "q3":     float(np.percentile(v, 75)) if v.size else np.nan,
                "mean":   float(v.mean()) if v.size else np.nan,
                "std":    float(v.std(ddof=1)) if v.size > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def _style(ws, freeze_cols: int = 0) -> None:
    from openpyxl.styles import Font
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = ws.cell(row=2, column=freeze_cols + 1)
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 42)


def save_xlsx(rows: list, path: str,
              metric_keys: Optional[list] = None,
              meta: Optional[dict] = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    if "use_fuzzy" in df.columns:
        df.insert(df.columns.get_loc("use_fuzzy") + 1, "w_I_mode", _w_i_mode(df))

    cond_cols = [c for c in _CONDITION_COLS if c in df.columns]
    if metric_keys is None:
        skip = set(cond_cols) | {"replica", "seed", "use_fuzzy", "n_obstacles"}
        metric_keys = [c for c in df.select_dtypes("number").columns if c not in skip]
    metric_keys = [m for m in metric_keys if m in df.columns]

    summary = _summary_long(df, cond_cols, metric_keys)
    medians = (summary.pivot(index=cond_cols, columns="metric", values="median")
                      .reindex(columns=metric_keys).reset_index())

    info = {
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_corridas": len(df),
        "semilla_base": config.SEED,
        "w_I_fijo": config.RAOI_WEIGHTS["w_I"],
        "W_I_MIN": fuzzy_influence.W_I_MIN,
        "W_I_MAX": fuzzy_influence.W_I_MAX,
        "DENSITY_SATURATION": fuzzy_influence.DENSITY_SATURATION,
        "FUZZY_RULE_SET": config.FUZZY_RULE_SET,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    for k, v in (meta or {}).items():
        info[k] = (json.dumps(v, ensure_ascii=False, default=str)
                   if isinstance(v, (dict, list)) else v)

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="runs", index=False)
        summary.to_excel(xw, sheet_name="summary", index=False)
        medians.to_excel(xw, sheet_name="medians", index=False)
        pd.DataFrame(list(info.items()), columns=["key", "value"]).to_excel(
            xw, sheet_name="meta", index=False)
        _style(xw.sheets["runs"], freeze_cols=1)
        _style(xw.sheets["summary"], freeze_cols=len(cond_cols))
        _style(xw.sheets["medians"], freeze_cols=len(cond_cols))
        _style(xw.sheets["meta"])
    return path


def save_xlsx_for_csv(rows: list, csv_path: str, task: str,
                      meta: Optional[dict] = None,
                      metric_keys: Optional[list] = None) -> str:
    """Escribe el .xlsx con el mismo nombre que el CSV (foraging, prey-predator)."""
    xlsx = save_xlsx(rows, os.path.splitext(csv_path)[0] + ".xlsx",
                     metric_keys=metric_keys, meta={"task": task, **(meta or {})})
    print(f"  Excel: {xlsx}")
    return xlsx


def _flatten_metrics(m: dict, n_stim: int) -> dict:
    """Escalares tal cual; listas de longitud n_estímulos se abren en <clave>_s1, _s2…"""
    out = {}
    for k, v in m.items():
        if isinstance(v, (bool, int, float, np.integer, np.floating)):
            out[k] = v
        elif isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v)
            if arr.ndim == 1 and arr.dtype.kind in "biuf" and len(arr) == n_stim:
                for i, x in enumerate(arr, 1):
                    out[f"{k}_s{i}"] = float(x)
    return out


def save_xlsx_aggregation(result_dict: dict, csv_path: str) -> str:
    """Excel de la corrida estadística de agregación (una fila por réplica)."""
    cfg = result_dict["config"]
    n_stim = len(cfg["stimuli"])
    rows = []
    for rep, m in enumerate(result_dict["all"]):
        desc = {"replica": rep, "seed": cfg.get("seed_base", config.SEED) + rep,
                "individuals": cfg["individuals"], "n_stimuli": n_stim,
                "n_obstacles": len(cfg["obstacles"]),
                "use_fuzzy": int(bool(cfg["use_fuzzy"]))}
        flat = {k: v for k, v in _flatten_metrics(m, n_stim).items() if k not in desc}
        rows.append({**desc, **flat})
    metric_keys = [k for k in rows[0] if k not in
                   {"replica", "seed", "individuals", "n_stimuli", "n_obstacles", "use_fuzzy"}]
    return save_xlsx_for_csv(rows, csv_path, "aggregation",
                             meta={"replicas": len(rows), "config": cfg},
                             metric_keys=metric_keys)
