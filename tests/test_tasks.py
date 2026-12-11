# -*- coding: utf-8 -*-
"""
Pruebas de humo e invariantes de las tareas de foraging y prey-predator.

Ejecutar con:
    python -m pytest tests -q
"""

import math

import numpy as np
import pytest

from raoi_simulator import config, foraging, prey_predator
from raoi_simulator.environment import clear_of_obstacles
from raoi_simulator.fuzzy_influence import (
    DENSITY_SATURATION, W_I_MAX, W_I_MIN, compute_density, compute_wi,
)
from raoi_simulator.metrics import target_distribution_entropy

OBS = config.OBSTACLES_SCENARIOS["medium"]


@pytest.fixture(autouse=True)
def short_runs(monkeypatch):
    """Acota las corridas para que las pruebas tarden segundos."""
    monkeypatch.setattr(config, "FORAGING_MIN_ITER", 150)
    monkeypatch.setattr(config, "FORAGING_ITERS_PER_TRIP", 150)
    monkeypatch.setattr(config, "PREY_PREDATOR_MIN_ITER", 150)
    monkeypatch.setattr(config, "PREY_PREDATOR_ITERS_PER_CAPTURE", 50)


@pytest.mark.parametrize("use_fuzzy", [False, True])
def test_foraging_shapes_and_weights(use_fuzzy):
    rep, objs, m = foraging.run(10, 10, 0.3, 1.0, 2.0, obstacles=OBS,
                                use_fuzzy=use_fuzzy, seed=42)
    assert rep.shape[1:] == (10, 8)
    assert objs.shape[1:] == (10, 2)
    assert 0.0 <= m["success_fraction"] <= 1.0
    if use_fuzzy:
        assert W_I_MIN - 1e-9 <= m["influence_weight_mean"] <= W_I_MAX + 1e-9
    else:
        assert m["influence_weight_mean"] == pytest.approx(config.RAOI_WEIGHTS["w_I"])
        assert m["influence_weight_std"] == pytest.approx(0.0)


def test_foraging_reproducible():
    a = foraging.run(10, 10, 0.3, 1.0, 2.0, use_fuzzy=True, seed=7)[0]
    b = foraging.run(10, 10, 0.3, 1.0, 2.0, use_fuzzy=True, seed=7)[0]
    assert np.array_equal(a, b)


def test_robots_never_inside_obstacles():
    rep, _, _ = foraging.run(10, 10, 0.3, 1.0, 2.0, obstacles=OBS, seed=3)
    body = config.ROBOT_BODY_RADIUS
    for t in range(rep.shape[0]):
        for i in range(rep.shape[1]):
            assert clear_of_obstacles(rep[t, i, 0], rep[t, i, 1], OBS, body - 1e-3)


@pytest.mark.parametrize("use_fuzzy", [False, True])
def test_prey_predator_shapes_and_weights(use_fuzzy):
    rep, alive, m = prey_predator.run(10, 2, 0.3, 1.0, 2.0, 3.0, 0.6,
                                      obstacles=OBS, use_fuzzy=use_fuzzy, seed=42)
    assert rep.shape[1:] == (12, 8)
    assert alive.shape[1] == 2
    assert m["n_captured"] == int(np.sum(~alive[-1]))
    if not use_fuzzy:
        assert m["influence_weight_mean"] == pytest.approx(config.RAOI_WEIGHTS["w_I"])


def test_preys_start_away_from_predators():
    rep, _, _ = prey_predator.run(30, 3, 0.3, 1.0, 2.0, 3.0, 0.6, seed=1)
    pred, prey = rep[0, :30, :2], rep[0, 30:, :2]
    d = np.min(np.linalg.norm(pred[:, None, :] - prey[None, :, :], axis=2))
    # Una iteración de movimiento (< 0.5 m) separa el spawn del primer registro.
    assert d > config.PREY_PREDATOR_MIN_START_DISTANCE - 1.0


def test_target_entropy_bounds():
    alive = np.ones((2, 2), dtype=bool)
    uniform = np.array([[0, 1], [1, 0]])
    single  = np.array([[0, 0], [0, 0]])
    assert target_distribution_entropy(uniform, alive) == pytest.approx(1.0)
    assert target_distribution_entropy(single, alive) == pytest.approx(0.0)
    assert math.isnan(target_distribution_entropy(single, np.ones((2, 1), dtype=bool)))


@pytest.mark.parametrize("rule_set", ["stimulus_count", "task_adapted"])
def test_rule_sets_run(rule_set):
    _, _, mf = foraging.run(10, 10, 0.3, 1.0, 2.0, rule_set=rule_set, seed=5)
    _, _, mp = prey_predator.run(10, 3, 0.3, 1.0, 2.0, 3.0, 0.6, rule_set=rule_set, seed=5)
    for m in (mf, mp):
        assert W_I_MIN - 1e-9 <= m["influence_weight_mean"] <= W_I_MAX + 1e-9


def test_invalid_rule_set():
    with pytest.raises(ValueError):
        foraging.run(5, 5, 0.3, 1.0, 2.0, rule_set="otra", seed=1)


def test_large_predator_swarm_places_preys():
    rep, _, _ = prey_predator.run(50, 3, 0.3, 1.0, 2.0, 3.0, 0.6, seed=42)
    assert rep.shape[1] == 53


def test_new_task_metrics():
    _, _, mf = foraging.run(10, 10, 0.3, 1.0, 2.0, use_fuzzy=True, seed=42)
    _, _, mp = prey_predator.run(10, 2, 0.3, 1.0, 2.0, 3.0, 0.6, use_fuzzy=True, seed=42)
    for m in (mf, mp):
        assert m["distance_traveled_mean"] > 0.0
        assert 0.0 <= m["collision_rate"] <= 1.0
    s = mf["series"]
    assert s["delivered"][-1] == mf["delivered"] and s["total"] == 10
    assert np.all(np.diff(s["delivered"]) >= 0)
    assert mp["series"]["captured"][-1] == mp["n_captured"]
    for k in ("influence_weight_mean_searching", "influence_weight_mean_carrying"):
        assert math.isnan(mf[k]) or W_I_MIN - 1e-9 <= mf[k] <= W_I_MAX + 1e-9
    assert math.isnan(mp["prey_crowding_excess"]) or mp["prey_crowding_excess"] >= 0.0


def test_localization_and_collision_metrics():
    from raoi_simulator.metrics import collision_rate, localization_stats

    # Robot 0 llega al estímulo en t=2; robot 1 nunca llega.
    rep = np.zeros((4, 2, 2))
    rep[:, 0] = [[5.0, 0.0], [3.0, 0.0], [0.5, 0.0], [0.0, 0.0]]
    rep[:, 1] = [[9.0, 9.0]] * 4
    loc = localization_stats(rep, [{"x": 0.0, "y": 0.0, "r": 1.0}])
    assert loc["mean_localization_time"] == pytest.approx((2 + 4) / 2)
    assert loc["failure_rate"] == pytest.approx(0.5)
    touching = np.zeros((1, 2, 2))
    touching[0, 1, 0] = config.ROBOT_BODY_RADIUS
    assert collision_rate(touching) == pytest.approx(1.0)


def test_paired_analysis(tmp_path):
    from raoi_simulator import analysis, experiments

    factors = {"use_fuzzy": [False, True], "rule_set": ["stimulus_count", "task_adapted"]}
    conds = experiments.build_conditions("prey_predator", factors, {"n_predators": 10, "n_preys": 2})
    assert len(conds) == 3  # w_I fijo se corre una sola vez
    experiments.run_factorial("prey_predator", 2, factors=factors,
                              base={"n_predators": 10, "n_preys": 2}, output_dir=str(tmp_path))
    csv_path = next(p for p in tmp_path.iterdir() if p.suffix == ".csv")
    res = analysis.analyze(str(csv_path), make_figures=False)
    comps = {r["comparison"] for r in res}
    assert len(comps) == 3
    # Métricas que pueden ser NaN (p. ej. sin capturas) pierden esos pares.
    assert all(r["n_pairs"] == 2 for r in res if r["metric"] == "completion_time")
    assert all(0 <= r["n_pairs"] <= 2 for r in res)
    assert all(-1.0 <= r["r"] <= 1.0 for r in res if not math.isnan(r["r"]))


def test_robot_collisions_separate_bodies():
    from raoi_simulator.environment import resolve_robot_collisions

    body = config.ROBOT_BODY_RADIUS
    C = np.zeros((3, 6))
    C[:, 0] = [5.0, 5.0 + 0.5 * body, 5.0]
    C[:, 1] = [5.0, 5.0, 5.0]           # robots 0 y 2 con el mismo centro
    movable = np.array([True, True, False])
    resolve_robot_collisions(C, body, 10.0, movable=movable, passes=10)
    assert C[2, 0] == 5.0 and C[2, 1] == 5.0  # el fijo no se mueve
    d = np.linalg.norm(C[:, None, :2] - C[None, :, :2], axis=-1)
    assert np.all(d[np.triu_indices(3, 1)] >= 2 * body - 1e-6)


def test_collision_rate_near_zero_with_physical_contacts():
    assert config.ROBOT_COLLISIONS
    _, _, m = prey_predator.run(30, 3, 0.3, 1.0, 2.0, 3.0, 0.6, use_fuzzy=True, seed=42)
    assert m["collision_rate"] < 0.01


def test_stimulus_radii_are_configurable():
    from raoi_simulator import experiments

    _, _, a = prey_predator.run(10, 2, 0.3, 1.0, 2.0, 3.0, 0.6, seed=4)
    _, _, b = prey_predator.run(10, 2, 0.3, 1.0, 2.0, 3.0, 0.6,
                                prey_r_s=config.PREY_STIMULUS_RADIUS, seed=4)
    assert a["completion_time"] == b["completion_time"]
    _, _, c = foraging.run(10, 10, 0.3, 1.0, 2.0, nest_r_s=3.0, box_r_s=1.0, seed=4)
    assert 0.0 <= c["success_fraction"] <= 1.0
    row = experiments._run_one(("foraging", experiments.build_conditions("foraging")[0], 0))
    assert row["nest_r_s"] == config.FORAGING_NEST_STIMULUS_RADIUS


def test_wi_limits_reached_exactly():
    # Robot aislado sobre la fuente: solo reglas "alto" → W_I_MAX exacto.
    assert compute_wi(0.0, 0.0, 1) == pytest.approx(W_I_MAX)
    # Grupo denso con la fuente en el borde: solo reglas "bajo" → W_I_MIN exacto.
    assert compute_wi(1.0, 1.0, 1) == pytest.approx(W_I_MIN)
    for e1 in (0.0, 0.3, 0.55, 0.8, 1.0):
        for e2 in (0.0, 0.35, 0.6, 1.0):
            for n in (1, 2):
                assert W_I_MIN - 1e-12 <= compute_wi(e1, e2, n) <= W_I_MAX + 1e-12


def test_density_is_local():
    assert compute_density(0) == 0.0
    assert compute_density(DENSITY_SATURATION // 2) == pytest.approx(0.5)
    assert compute_density(DENSITY_SATURATION) == 1.0
    assert compute_density(3 * DENSITY_SATURATION) == 1.0
