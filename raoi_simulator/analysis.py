# -*- coding: utf-8 -*-
"""
Análisis pareado de los CSV del diseño factorial (foraging y prey-predator).

Compara dos niveles de un factor con corridas pareadas: mismas condiciones
y misma semilla, cambiando solo ese factor. Hace dos comparaciones:

  use_fuzzy — w_I fijo contra w_I difuso, para cada base de reglas presente.
  rule_set  — 'stimulus_count' contra 'task_adapted', solo con w_I difuso.

Para cada condición y métrica reporta mediana [Q1, Q3] de cada nivel, la
prueba de rangos con signo de Wilcoxon, el p ajustado por Holm sobre las
métricas de esa condición y el tamaño de efecto de correlación rango-biserial
pareada r ∈ [−1, 1] (positivo: el segundo nivel da valores mayores).

Salidas, junto al CSV de entrada:
  <nombre>_paired.csv  — una fila por (comparación, condición, métrica).
  <nombre>_paired.md   — la misma tabla en Markdown, lista para revisar.
  <nombre>_figures/    — diagramas de caja de las métricas principales.

Uso:
    python -m raoi_simulator.analysis results/experiments/foraging_factorial_<fecha>.csv

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import argparse
import csv
import math
import os
from typing import Optional

import numpy as np

from . import foraging, prey_predator

_METRIC_KEYS = {"foraging": foraging.METRIC_KEYS, "prey_predator": prey_predator.METRIC_KEYS}

KEY_METRICS: dict = {
    "foraging": [
        "completion_time", "success_fraction", "mean_search_time", "mean_delivery_time",
        "distance_traveled_mean", "collision_rate",
    ],
    "prey_predator": [
        "completion_time", "success_fraction", "mean_capture_time", "prey_crowding_excess",
        "distance_traveled_mean", "collision_rate",
    ],
}
"""Métricas que se grafican en los diagramas de caja de cada tarea."""

_ID_COLUMNS = {"condition_id", "replica", "seed", "task"}


# ══════════════════════════════════════════════════════════════════════════════
# Lectura y emparejamiento
# ══════════════════════════════════════════════════════════════════════════════

def _parse(value: str):
    """Convierte una celda del CSV a int, float o deja el texto."""
    for cast in (int, float):
        try:
            return cast(value)
        except (TypeError, ValueError):
            pass
    return value


def load_rows(path: str) -> list:
    """
    Lee un CSV de run_factorial.

    Args:
        path: Ruta del CSV.

    Returns:
        Lista de dicts con los valores convertidos a número cuando aplica.
    """
    with open(path, newline="") as fh:
        return [{k: _parse(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _param_columns(rows: list, task: str) -> list:
    """Columnas de parámetros: todo lo que no es métrica ni identificador."""
    metrics = set(_METRIC_KEYS[task])
    return [c for c in rows[0] if c not in metrics and c not in _ID_COLUMNS]


def _pairs(rows: list, params: list, factor: str, level_a, level_b, ignore: tuple = ()) -> dict:
    """
    Agrupa corridas pareadas por condición.

    Dos corridas forman un par si coinciden en todos los parámetros excepto
    factor (y las columnas de ignore) y en la réplica.

    Returns:
        Dict condición → lista de pares (fila_a, fila_b), condición como
        tupla de (parámetro, valor).
    """
    keep = [c for c in params if c != factor and c not in ignore]
    side_a, side_b = {}, {}
    for r in rows:
        cond = tuple((c, r[c]) for c in keep)
        if r[factor] == level_a:
            side_a[(cond, r["replica"])] = r
        elif r[factor] == level_b:
            side_b[(cond, r["replica"])] = r
    groups: dict = {}
    for key in sorted(set(side_a) & set(side_b), key=str):
        groups.setdefault(key[0], []).append((side_a[key], side_b[key]))
    return groups


# ══════════════════════════════════════════════════════════════════════════════
# Estadística
# ══════════════════════════════════════════════════════════════════════════════

def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """
    Correlación rango-biserial pareada (tamaño de efecto de Wilcoxon).

    r = (suma de rangos de diferencias positivas − suma de negativas) / suma
    total, con diferencias d = b − a y sin contar las diferencias nulas.

    Args:
        a, b: Valores pareados del primer y segundo nivel.

    Returns:
        r ∈ [−1, 1]. 0 si todas las diferencias son nulas.
    """
    from scipy.stats import rankdata

    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """
    p bilateral de la prueba de rangos con signo de Wilcoxon.

    Returns:
        p ∈ [0, 1]; 1.0 si todas las diferencias son nulas; NaN con menos de
        dos pares.
    """
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2:
        return float("nan")
    if np.all(a == b):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def holm(pvalues: list) -> list:
    """
    Ajuste de Holm-Bonferroni.

    Args:
        pvalues: Lista de p (NaN se conserva como NaN).

    Returns:
        Lista de p ajustados en el mismo orden.
    """
    idx = [i for i, p in enumerate(pvalues) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    out = list(pvalues)
    running = 0.0
    m = len(order)
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvalues[i]))
        out[i] = running
    return out


def _summary(values: np.ndarray) -> str:
    """Mediana [Q1, Q3] con formato corto."""
    if values.size == 0:
        return "—"
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return f"{med:.3g} [{q1:.3g}, {q3:.3g}]"


def compare(
    rows:    list,
    task:    str,
    factor:  str,
    level_a,
    level_b,
    ignore:  tuple = (),
    label:   Optional[str] = None,
) -> list:
    """
    Compara dos niveles de un factor con corridas pareadas.

    Args:
        rows:    Filas del CSV ya filtradas para esta comparación.
        task:    'foraging' o 'prey_predator'.
        factor:  Columna a comparar.
        level_a: Nivel de referencia.
        level_b: Nivel comparado.
        ignore:  Columnas que no cuentan para emparejar.
        label:   Nombre de la comparación en la salida.

    Returns:
        Lista de dicts, una por (condición, métrica).
    """
    params  = _param_columns(rows, task)
    varying = {c for c in params if len({r[c] for r in rows}) > 1}
    out = []
    for cond, pairs in _pairs(rows, params, factor, level_a, level_b, ignore).items():
        shown = [(c, v) for c, v in cond if c in varying]
        block = []
        for metric in _METRIC_KEYS[task]:
            a = np.array([float(x[metric]) for x, _ in pairs], dtype=float)
            b = np.array([float(y[metric]) for _, y in pairs], dtype=float)
            ok = ~(np.isnan(a) | np.isnan(b))
            a, b = a[ok], b[ok]
            block.append({
                "comparison": label or f"{factor}: {level_a} vs {level_b}",
                "condition":  ", ".join(f"{c}={v}" for c, v in shown) or "all",
                "metric":     metric,
                "n_pairs":    int(a.size),
                "level_a":    _summary(a),
                "level_b":    _summary(b),
                "p":          wilcoxon_p(a, b),
                "r":          rank_biserial(a, b) if a.size else float("nan"),
            })
        for row, p_adj in zip(block, holm([r["p"] for r in block])):
            row["p_holm"] = p_adj
        out.extend(block)
    return out


def analyze(path: str, make_figures: bool = True) -> list:
    """
    Corre las comparaciones disponibles en un CSV y guarda tablas y figuras.

    Args:
        path:         CSV de run_factorial.
        make_figures: Si True, guarda los diagramas de caja.

    Returns:
        Lista de filas de resultados (ver compare()).
    """
    rows = load_rows(path)
    if not rows:
        raise ValueError(f"{path} no tiene filas.")
    task = rows[0]["task"]
    if task not in _METRIC_KEYS:
        raise ValueError(f"Tarea desconocida en el CSV: {task}.")

    results = []
    rule_sets = sorted({r["rule_set"] for r in rows if r["use_fuzzy"] == 1})
    if {0, 1} <= {r["use_fuzzy"] for r in rows}:
        # Las corridas con w_I fijo no dependen de la base de reglas: se
        # comparan contra las difusas de cada base.
        fixed = [r for r in rows if r["use_fuzzy"] == 0]
        for rs in rule_sets:
            fuzzy = [r for r in rows if r["use_fuzzy"] == 1 and r["rule_set"] == rs]
            results += compare(fixed + fuzzy, task, "use_fuzzy", 0, 1,
                               ignore=("rule_set",), label=f"fixed vs fuzzy w_I ({rs})")
    if len(rule_sets) == 2:
        fuzzy_rows = [r for r in rows if r["use_fuzzy"] == 1]
        results += compare(fuzzy_rows, task, "rule_set", rule_sets[0], rule_sets[1],
                           label=f"rule_set: {rule_sets[0]} vs {rule_sets[1]}")

    stem = os.path.splitext(path)[0]
    _write_csv(results, f"{stem}_paired.csv")
    _write_markdown(results, f"{stem}_paired.md")
    print(f"  Tabla: {stem}_paired.csv")
    print(f"  Tabla: {stem}_paired.md")

    if make_figures:
        from .plots import plot_factorial_boxplots

        params  = _param_columns(rows, task)
        varying = [c for c in params if len({r[c] for r in rows}) > 1
                   and c not in ("use_fuzzy", "rule_set", "n_obstacles")]
        fig_dir = f"{stem}_figures"
        labeled = [{**r, "w_I": "fixed" if r["use_fuzzy"] == 0 else f"fuzzy ({r['rule_set']})"}
                   for r in rows]
        if {0, 1} <= {r["use_fuzzy"] for r in rows}:
            plot_factorial_boxplots(labeled, KEY_METRICS[task], "w_I", varying, task, fig_dir)
        if len(rule_sets) == 2:
            plot_factorial_boxplots([r for r in rows if r["use_fuzzy"] == 1], KEY_METRICS[task],
                                    "rule_set", varying, task, fig_dir)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Exportación
# ══════════════════════════════════════════════════════════════════════════════

_COLUMNS = ["comparison", "condition", "metric", "n_pairs", "level_a", "level_b",
            "p", "p_holm", "r"]


def _write_csv(results: list, path: str) -> None:
    """Guarda los resultados como CSV."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_COLUMNS)
        w.writeheader()
        w.writerows(results)


def _write_markdown(results: list, path: str) -> None:
    """Guarda los resultados como tablas Markdown, una por comparación y condición."""
    lines, current = [], None
    for r in results:
        head = (r["comparison"], r["condition"])
        if head != current:
            current = head
            lines += ["", f"### {r['comparison']}", "", f"{r['condition']}", "",
                      "| metric | n | A: median [Q1, Q3] | B: median [Q1, Q3] | p (Holm) | r |",
                      "|---|---|---|---|---|---|"]
        p = "—" if math.isnan(r["p_holm"]) else f"{r['p_holm']:.3g}"
        rr = "—" if math.isnan(r["r"]) else f"{r['r']:+.2f}"
        lines.append(f"| {r['metric']} | {r['n_pairs']} | {r['level_a']} | {r['level_b']} | {p} | {rr} |")
    with open(path, "w") as fh:
        fh.write("\n".join(lines).lstrip() + "\n")


def main() -> None:
    """Punto de entrada de línea de comandos."""
    ap = argparse.ArgumentParser(description="Análisis pareado de un CSV factorial RAOI.")
    ap.add_argument("csv", help="CSV generado por raoi_simulator.experiments")
    ap.add_argument("--no-figures", action="store_true", help="no generar diagramas de caja")
    a = ap.parse_args()
    analyze(a.csv, make_figures=not a.no_figures)


if __name__ == "__main__":
    main()
