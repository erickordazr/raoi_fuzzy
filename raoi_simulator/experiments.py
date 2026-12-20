# -*- coding: utf-8 -*-
"""
Diseños factoriales para foraging y prey-predator con w_I difuso.

Genera todas las combinaciones de factores binarios (o de más niveles),
ejecuta R réplicas por condición con semillas config.SEED + réplica y
guarda una fila por corrida en un solo CSV. Las corridas son independientes,
así que se pueden repartir en varios procesos (n_jobs).

Uso:
    from raoi_simulator.experiments import run_factorial

    rows = run_factorial("foraging", replicas=60, n_jobs=4)
    rows = run_factorial(
        "prey_predator", replicas=60,
        factors={"use_fuzzy": [False, True], "n_predators": [20, 50],
                 "obstacles": ["none", "medium"]},
    )

Desde consola:
    python -m raoi_simulator.experiments foraging 60 --jobs 4
    python -m raoi_simulator.experiments foraging 60 --jobs 4 --progress

Con --progress no se corre el diseño factorial: se comparan w_I fijo, difuso
con 'stimulus_count' y difuso con 'task_adapted' en la configuración base, y
se guardan las figuras de avance de la tarea y de w_I en el tiempo.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import argparse
import datetime
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

from tqdm import tqdm

from . import config
from . import foraging
from . import prey_predator


# ── Configuración por defecto de cada tarea ──────────────────────────────────

_RADII = config.RAOI_RADII

BASE_PARAMS: dict = {
    "foraging": {
        "n_objects":   config.FORAGING_DEFAULT_OBJECTS,
        "individuals": config.DEFAULT_INDIVIDUALS,
        "r_r": _RADII["r_repulsion"], "o_r": _RADII["r_orientation"],
        "a_r": _RADII["r_attraction"],
        "i_r": config.FORAGING_DEFAULT_INFLUENCE_RADIUS,
        "obj_r": config.FORAGING_OBJECT_SENSOR_RADIUS,
        "nest_r_s": config.FORAGING_NEST_STIMULUS_RADIUS,
        "box_r_s":  config.FORAGING_BOX_STIMULUS_RADIUS,
        "obstacles": "none", "use_fuzzy": True, "rule_set": config.FUZZY_RULE_SET,
    },
    "prey_predator": {
        "n_predators": config.PREY_PREDATOR_DEFAULT_PREDATORS,
        "n_preys":     config.PREY_PREDATOR_DEFAULT_PREYS,
        "r_r": _RADII["r_repulsion"], "o_r": _RADII["r_orientation"],
        "a_r": _RADII["r_attraction"],
        "i_r": config.PREY_PREDATOR_DEFAULT_INFLUENCE_RADIUS,
        "prey_r_r": config.PREY_REPULSION_RADIUS_RECOMMENDED,
        "prey_r_s": config.PREY_STIMULUS_RADIUS,
        "obstacles": "none", "use_fuzzy": True, "rule_set": config.FUZZY_RULE_SET,
    },
}
"""Parámetros fijos por tarea; 'obstacles' es una clave de config.OBSTACLES_SCENARIOS."""

DEFAULT_FACTORS: dict = {
    "foraging": {
        "use_fuzzy":   [False, True],
        "rule_set":    ["stimulus_count", "task_adapted"],
        "individuals": [20, 50],
        "obstacles":   ["none", "medium"],
    },
    "prey_predator": {
        "use_fuzzy":   [False, True],
        "rule_set":    ["stimulus_count", "task_adapted"],
        "n_predators": [20, 50],
        "obstacles":   ["none", "medium"],
        "n_preys":     [1, 3],
    },
}
"""
Diseño del paper COMIA 2027. Tres modos de w_I (fijo 0.2, difuso
'stimulus_count' y difuso 'task_adapted'; las condiciones con w_I fijo se
corren una sola vez porque ahí la base de reglas no interviene) × tamaño del
enjambre {20, 50} × obstáculos {none, medium}, más número de presas {1, 3}
en prey-predator: 12 condiciones en foraging y 24 en prey-predator.
"""

_TASKS = {"foraging": foraging, "prey_predator": prey_predator}


def build_conditions(task: str, factors: Optional[dict] = None, base: Optional[dict] = None) -> list:
    """
    Enumera las condiciones del diseño factorial completo.

    Args:
        task:    'foraging' o 'prey_predator'.
        factors: Dict factor → lista de niveles. None → DEFAULT_FACTORS[task].
        base:    Parámetros fijos que sobrescriben BASE_PARAMS[task].

    Returns:
        Lista de dicts (condition_id + parámetros de run(), con 'obstacles'
        todavía como clave de escenario).
    """
    factors = factors if factors is not None else DEFAULT_FACTORS[task]
    params0 = {**BASE_PARAMS[task], **(base or {})}
    names = list(factors.keys())
    conditions = []
    seen = set()
    for levels in itertools.product(*(factors[n] for n in names)):
        cond = dict(params0)
        cond.update(dict(zip(names, levels)))
        # Con w_I fijo las bases de reglas no intervienen: se corre una sola vez.
        if not cond["use_fuzzy"] and "rule_set" in factors:
            cond["rule_set"] = factors["rule_set"][0]
        key = tuple(sorted((k, str(v)) for k, v in cond.items()))
        if key in seen:
            continue
        seen.add(key)
        cond["condition_id"] = len(conditions) + 1
        conditions.append(cond)
    return conditions


def _run_one(args: tuple) -> dict:
    """Ejecuta una corrida (condición, réplica) y devuelve su fila de CSV."""
    task, cond, replica = args
    module = _TASKS[task]
    params = {k: v for k, v in cond.items() if k != "condition_id"}
    obs_key = params["obstacles"]
    params["obstacles"] = config.OBSTACLES_SCENARIOS[obs_key]
    _, _, metrics = module.run(**params, animation=False, seed=config.SEED + replica)
    row = {"condition_id": cond["condition_id"], "obstacle_scenario": obs_key}
    row.update(module._row(params, replica, metrics))
    return row


def run_factorial(
    task:       str,
    replicas:   int,
    factors:    Optional[dict] = None,
    base:       Optional[dict] = None,
    n_jobs:     int = 1,
    output_dir: str = "results/experiments",
) -> list:
    """
    Ejecuta el diseño factorial completo y guarda un CSV con todas las corridas.

    Args:
        task:       'foraging' o 'prey_predator'.
        replicas:   Réplicas por condición (semillas SEED + 0 … SEED + R − 1).
        factors:    Factores y niveles. None → DEFAULT_FACTORS[task].
        base:       Parámetros fijos que sobrescriben BASE_PARAMS[task].
        n_jobs:     Procesos en paralelo (1 = secuencial).
        output_dir: Carpeta de salida.

    Returns:
        Lista de filas (dicts), ordenada por condición y réplica.
    """
    if task not in _TASKS:
        raise ValueError(f"Tarea desconocida: {task}. Usa 'foraging' o 'prey_predator'.")
    conditions = build_conditions(task, factors, base)
    jobs = [(task, c, r) for c in conditions for r in range(replicas)]

    rows = []
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for row in tqdm(ex.map(_run_one, jobs, chunksize=1), total=len(jobs),
                            desc=task, unit="run", ncols=72):
                rows.append(row)
    else:
        for job in tqdm(jobs, desc=task, unit="run", ncols=72):
            rows.append(_run_one(job))

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = foraging.save_csv(rows, os.path.join(output_dir, f"{task}_factorial_{stamp}.csv"))
    print(f"\n  {len(conditions)} condiciones × {replicas} réplicas = {len(rows)} corridas")
    print(f"  CSV: {path}")

    # Excel junto al CSV (mismo nombre). Si faltan pandas/openpyxl se omite y
    # el CSV, que es el que lee analysis.py, queda intacto.
    try:
        from .export import save_xlsx
        xlsx = save_xlsx(
            rows, os.path.splitext(path)[0] + ".xlsx",
            metric_keys=_TASKS[task].METRIC_KEYS,
            meta={"task": task, "replicas": replicas, "n_conditions": len(conditions),
                  "factors": factors if factors is not None else DEFAULT_FACTORS[task],
                  "base": {**BASE_PARAMS[task], **(base or {})}},
        )
        print(f"  Excel: {xlsx}")
    except ImportError:
        print("  (Excel omitido: instala pandas y openpyxl con "
              "'pip install pandas openpyxl')")
    return rows


PROGRESS_GROUPS: dict = {
    "Fixed w_I":                  {"use_fuzzy": False},
    "Fuzzy w_I (stimulus_count)": {"use_fuzzy": True, "rule_set": "stimulus_count"},
    "Fuzzy w_I (task_adapted)":   {"use_fuzzy": True, "rule_set": "task_adapted"},
}
"""Grupos que compara run_progress_comparison (etiquetas en inglés para las figuras)."""


def _run_metrics(args: tuple) -> dict:
    """Ejecuta una corrida y devuelve su dict de métricas completo (con 'series')."""
    task, params, replica = args
    params = dict(params)
    params["obstacles"] = config.OBSTACLES_SCENARIOS[params["obstacles"]]
    return _TASKS[task].run(**params, animation=False, seed=config.SEED + replica)[2]


def run_progress_comparison(
    task:       str,
    replicas:   int,
    base:       Optional[dict] = None,
    n_jobs:     int = 1,
    output_dir: str = "results/experiments",
) -> dict:
    """
    Compara w_I fijo y difuso en el tiempo y guarda las figuras de avance.

    Corre los grupos de PROGRESS_GROUPS con los mismos parámetros base y las
    mismas semillas, y genera dos figuras: fracción de la tarea completada
    contra iteración y w_I aplicado contra iteración (mediana e IQR).

    Args:
        task:       'foraging' o 'prey_predator'.
        replicas:   Réplicas por grupo (semillas SEED + 0 … SEED + R − 1).
        base:       Parámetros que sobrescriben BASE_PARAMS[task].
        n_jobs:     Procesos en paralelo (1 = secuencial).
        output_dir: Carpeta de salida; las figuras van a output_dir/figures.

    Returns:
        Dict etiqueta → lista de dicts de métricas por réplica.
    """
    from .plots import plot_influence_weight_timeline, plot_task_progress

    if task not in _TASKS:
        raise ValueError(f"Tarea desconocida: {task}. Usa 'foraging' o 'prey_predator'.")
    params0 = {**BASE_PARAMS[task], **(base or {})}
    jobs = [(task, {**params0, **over}, r)
            for over in PROGRESS_GROUPS.values() for r in range(replicas)]

    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(tqdm(ex.map(_run_metrics, jobs, chunksize=1), total=len(jobs),
                                desc=task, unit="run", ncols=72))
    else:
        results = [_run_metrics(j) for j in tqdm(jobs, desc=task, unit="run", ncols=72)]

    groups = {label: results[g * replicas:(g + 1) * replicas]
              for g, label in enumerate(PROGRESS_GROUPS)}
    fig_dir = os.path.join(output_dir, "figures")
    plot_task_progress(groups, task, fig_dir)
    plot_influence_weight_timeline(groups, task, fig_dir)
    return groups


def main() -> None:
    """Punto de entrada de línea de comandos."""
    ap = argparse.ArgumentParser(description="Diseño factorial RAOI con w_I difuso.")
    ap.add_argument("task", choices=list(_TASKS))
    ap.add_argument("replicas", type=int, nargs="?", default=config.EXPERIMENT_REPLICAS,
                    help=f"réplicas por condición (por defecto {config.EXPERIMENT_REPLICAS})")
    ap.add_argument("--jobs", type=int, default=1, help="procesos en paralelo")
    ap.add_argument("--out", default="results/experiments", help="carpeta de salida")
    ap.add_argument("--rules", choices=["stimulus_count", "task_adapted"], default=None,
                    help="usa una sola base de reglas en lugar de comparar las dos")
    ap.add_argument("--progress", action="store_true",
                    help="en lugar del factorial, compara w_I fijo y difuso en el tiempo y guarda figuras")
    a = ap.parse_args()
    if a.progress:
        run_progress_comparison(a.task, a.replicas, n_jobs=a.jobs, output_dir=a.out)
        return
    factors = dict(DEFAULT_FACTORS[a.task])
    base = None
    if a.rules:
        factors.pop("rule_set")
        base = {"rule_set": a.rules}
    run_factorial(a.task, a.replicas, factors=factors, base=base,
                  n_jobs=a.jobs, output_dir=a.out)


if __name__ == "__main__":
    main()
