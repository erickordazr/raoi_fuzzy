# -*- coding: utf-8 -*-
"""
Tarea de foraging con peso de influencia difuso y obstáculos.

El enjambre debe localizar objetos distribuidos en una zona de caja
(objectbox), transportarlos individualmente y depositarlos en el nest.
La tarea termina cuando todos los objetos han sido entregados o se alcanza
el límite de iteraciones.

Sensores:
  - Sensor de luz, radio r_I (argumento i_r) y campo config.FOV_STIMULUS_SENSOR:
    percibe el nest y la zona de objetos, que son fuentes de luz de radios r_s
    (argumentos nest_r_s y box_r_s; por defecto FORAGING_NEST_STIMULUS_RADIUS
    y FORAGING_BOX_STIMULUS_RADIUS). Hay
    detección cuando los círculos se intersectan: dist ≤ r_I + r_s.
  - Cámara, radio r_d desde la carrocería (argumento obj_r) y cono frontal
    config.FOV_OBJECT_SENSOR: percibe objetos, que no emiten luz.
  Ambos sensores tienen ruido gaussiano en distancia y ángulo, y no perciben
  nada mientras haya repulsión activa.

Objetivo de influencia según el estado del robot:
  - Sin objeto: el objeto disponible más cercano que ve la cámara; si no ve
    ninguno, el centro de la zona de objetos si detecta su luz; si tampoco,
    exploración RAOI.
  - Con objeto: el nest, si detecta su luz.
  En todos los casos el vector I entra a combined_direction() con el resto
  de las zonas activas.

Peso de influencia difuso (use_fuzzy=True):
  Se usa el mismo sistema Mamdani de la tarea de agregación
  (fuzzy_influence.compute_wi) con las entradas:
    E1 — densidad local: vecinos en R, O y A, saturada en
         fuzzy_influence.DENSITY_SATURATION.
    E2 — distancia percibida al objetivo normalizada por el alcance del
         sensor que lo detecta (r_I + r_s, o el alcance de la cámara).
    E3 — número de objetivos detectados: objetos que ve la cámara;
         1 cuando el objetivo es la zona de objetos o el nest.
  Con use_fuzzy=False, w_I es el valor constante de config.RAOI_WEIGHTS.

Obstáculos estáticos:
  Se integran en la lista de repulsión igual que en agregación
  (environment.detect_obstacles) y se corrige la posición tras la
  integración (environment.resolve_obstacle_collision). Robots y objetos
  se colocan fuera de los obstáculos al inicio.

Referencia:
  Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
  based on repulsion, attraction and influence. Autonomous Robots.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import csv
import datetime
import math
import os
import random
import time
from typing import Callable, Optional

import numpy as np
from tqdm import tqdm

from . import config
from . import metrics as mtr
from .behavior import (
    combined_direction,
    detect_neighbors,
    perceived_distance,
    repulsion_vector,
    select_voltage,
    wrap_angle,
)
from .dynamics import DynamicsConstants, integrate_robot
from .environment import (
    clear_of_obstacles,
    detect_obstacles,
    detect_walls,
    resolve_obstacle_collision,
    resolve_robot_collisions,
)
from .fuzzy_influence import compute_density, compute_distance_norm, compute_wi


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades internas
# ══════════════════════════════════════════════════════════════════════════════

def _sense(
    robot_pos:   np.ndarray,
    robot_theta: float,
    target:      np.ndarray,
    fov:         float,
) -> tuple[float, float, bool]:
    """
    Percepción ruidosa de un objetivo puntual con un sensor del robot.

    La distancia percibida lleva ruido gaussiano proporcional (ver
    behavior.perceived_distance) y el ángulo percibido ruido gaussiano
    config.SENSOR_ANGLE_NOISE_STD. El llamador compara la distancia percibida con
    el alcance del sensor.

    Args:
        robot_pos:   Posición [x, y] del robot (m).
        robot_theta: Orientación del robot (rad).
        target:      Posición [x, y] del objetivo (m).
        fov:         Campo de visión total del sensor, centrado en el rumbo (rad).

    Returns:
        distance : Distancia percibida al objetivo (m).
        angle    : Ángulo percibido hacia el objetivo en [0, 2π].
        visible  : True si el ángulo percibido cae dentro de ±fov/2.
    """
    dx = float(target[0]) - float(robot_pos[0])
    dy = float(target[1]) - float(robot_pos[1])
    distance = perceived_distance(math.sqrt(dx**2 + dy**2))
    angle  = wrap_angle(math.atan2(dy, dx) + np.random.normal(0.0, config.SENSOR_ANGLE_NOISE_STD))
    i_diff = min(wrap_angle(angle - robot_theta), wrap_angle(robot_theta - angle))
    return distance, angle, i_diff < fov / 2


def _spawn_objects(
    n_objects:   int,
    box_center:  float,
    box_limits:  float,
    area_limits: float,
    obstacles:   list,
    rng:         np.random.Generator,
) -> np.ndarray:
    """
    Genera posiciones aleatorias de objetos dentro del objectbox, fuera de obstáculos.

    Args:
        n_objects:   Número de objetos.
        box_center:  Centro normalizado de la caja (fracción de area_limits).
        box_limits:  Lado normalizado de la caja.
        area_limits: Lado del área cuadrada (m).
        obstacles:   Lista de obstáculos {'x', 'y', 'r'}.
        rng:         Generador NumPy para reproducibilidad.

    Returns:
        Posiciones de objetos, shape (n_objects, 2).
    """
    lo = (box_center - box_limits / 2) * area_limits
    hi = (box_center + box_limits / 2) * area_limits
    pos = np.zeros((n_objects, 2))
    margin = config.FORAGING_PICK_RADIUS
    for o in range(n_objects):
        for _ in range(config.SPAWN_MAX_ATTEMPTS):
            p = rng.uniform(lo, hi, size=2)
            if clear_of_obstacles(p[0], p[1], obstacles, margin):
                pos[o] = p
                break
        else:
            raise ValueError(
                f"No se pudo colocar el objeto {o} fuera de los obstáculos dentro del objectbox."
            )
    return pos


def max_iterations(n_objects: int, individuals: int) -> int:
    """
    Límite de iteraciones de una corrida de foraging.

    Args:
        n_objects:   Número de objetos.
        individuals: Número de robots.

    Returns:
        max(FORAGING_MIN_ITER, ⌈n_objects / individuals⌉ · FORAGING_ITERS_PER_TRIP).
    """
    trips = math.ceil(n_objects / max(individuals, 1))
    return max(config.FORAGING_MIN_ITER, trips * config.FORAGING_ITERS_PER_TRIP)


# ══════════════════════════════════════════════════════════════════════════════
# Simulación
# ══════════════════════════════════════════════════════════════════════════════

def run(
    n_objects:         int,
    individuals:       int,
    r_r:               float,
    o_r:               float,
    a_r:               float,
    i_r:               Optional[float] = None,
    obj_r:             Optional[float] = None,
    nest_r_s:          Optional[float] = None,
    box_r_s:           Optional[float] = None,
    obstacles:         Optional[list] = None,
    use_fuzzy:         bool = True,
    rule_set:          Optional[str] = None,
    animation:         bool = False,
    seed:              Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la simulación de foraging.

    Args:
        n_objects:   Número de objetos a recolectar.
        individuals: Número de robots.
        r_r:         Radio adicional de repulsión (m), sumado a ROBOT_BODY_RADIUS.
        o_r:         Radio adicional de orientación (m).
        a_r:         Radio adicional de atracción (m).
        i_r:         Radio r_I del sensor de luz (m).
                     None → config.FORAGING_DEFAULT_INFLUENCE_RADIUS.
        obj_r:       Radio r_d de la cámara de objetos, desde la carrocería (m).
                     None → config.FORAGING_OBJECT_SENSOR_RADIUS.
        nest_r_s:    Radio r_s de la fuente de luz del nest (m).
                     None → config.FORAGING_NEST_STIMULUS_RADIUS.
        box_r_s:     Radio r_s de la fuente de luz de la zona de objetos (m).
                     None → config.FORAGING_BOX_STIMULUS_RADIUS.
        obstacles:   Lista de dicts {'x', 'y', 'r'}. None → sin obstáculos.
        use_fuzzy:   True: w_I difuso por robot. False: w_I constante.
        rule_set:    "stimulus_count" o "task_adapted" (ver config.FUZZY_RULE_SET).
                     Con "task_adapted",
                     el regreso al nest con objeto usa la base 'carrying'.
                     None → config.FUZZY_RULE_SET.
        animation:   Si True, reproduce la animación Pygame al terminar.
        seed:        Semilla aleatoria. None → config.SEED.
        progress_callback: Función f(t, max_iter, entregados) por iteración.

    Returns:
        report         : Estado del enjambre, shape (T, N, 8).
                         Columnas: x, y, z, θ(rad), θ(grados), v, ω, estado RAOI.
        objects_report : Posiciones de objetos, shape (T, O, 2).
        metrics        : Dict de métricas (ver metrics.foraging_metrics).
    """
    _seed = seed if seed is not None else config.SEED
    random.seed(_seed)
    np.random.seed(_seed)
    rng = np.random.default_rng(_seed)

    # ── Parámetros del escenario ──────────────────────────────────────────────
    area_limits  = config.AREA_LIMITS
    weights_base = config.RAOI_WEIGHTS.copy()
    fov          = config.RAOI_FOV
    voltages     = config.VOLTAGE
    obstacles    = obstacles if obstacles is not None else []
    r_influence  = i_r if i_r is not None else config.FORAGING_DEFAULT_INFLUENCE_RADIUS
    r_camera     = obj_r if obj_r is not None else config.FORAGING_OBJECT_SENSOR_RADIUS
    rule_set     = rule_set if rule_set is not None else config.FUZZY_RULE_SET
    if rule_set not in ("stimulus_count", "task_adapted"):
        raise ValueError(f"rule_set debe ser 'stimulus_count' o 'task_adapted', no {rule_set!r}.")

    r_repulsion   = config.ROBOT_BODY_RADIUS + r_r
    r_orientation = config.ROBOT_BODY_RADIUS + o_r
    r_attraction  = config.ROBOT_BODY_RADIUS + a_r

    max_iter       = max_iterations(n_objects, individuals)
    nest_pos       = np.array(config.FORAGING_NEST_POSITION, dtype=float)
    nest_area      = config.FORAGING_NEST_AREA_SIDE
    box_center     = config.FORAGING_BOX_CENTER
    box_limits     = config.FORAGING_BOX_LIMITS
    pick_radius    = config.FORAGING_PICK_RADIUS
    deposit_radius = config.FORAGING_DEPOSIT_RADIUS
    nest_r_s       = nest_r_s if nest_r_s is not None else config.FORAGING_NEST_STIMULUS_RADIUS
    box_r_s        = box_r_s if box_r_s is not None else config.FORAGING_BOX_STIMULUS_RADIUS
    nest_range     = r_influence + nest_r_s
    box_range      = r_influence + box_r_s
    camera_range   = config.ROBOT_BODY_RADIUS + r_camera
    fov_light      = config.FOV_STIMULUS_SENSOR
    fov_camera     = config.FOV_OBJECT_SENSOR
    # Margen para descartar objetos lejanos antes de muestrear el ruido.
    camera_gate    = camera_range * (1.0 + 4.0 * config.SENSOR_DISTANCE_NOISE_FRACTION)

    dyn = DynamicsConstants()

    # ── Arrays de estado ──────────────────────────────────────────────────────
    C                   = np.zeros((individuals, 6))
    report_buf          = np.zeros((max_iter, individuals, 8))
    obj_report_buf      = np.zeros((max_iter, n_objects, 2))
    carrying_report_buf = np.full((max_iter, individuals), -1, dtype=int)
    wi_buf              = np.full((max_iter, individuals), np.nan)
    carrying_mask_buf   = np.zeros((max_iter, individuals), dtype=bool)
    delivered_buf       = np.zeros(max_iter, dtype=int)
    state_detected      = np.zeros(individuals)
    free_iters          = np.zeros(individuals, dtype=int)
    state_prev          = np.full(individuals, -1, dtype=int)

    # ── Estado de objetos ─────────────────────────────────────────────────────
    # available[o]: objeto en la caja, sin recoger.
    # carrying[i]:  índice del objeto que lleva el robot i (-1 si ninguno).
    objects_pos = _spawn_objects(n_objects, box_center, box_limits, area_limits, obstacles, rng)
    available   = np.ones(n_objects, dtype=bool)
    delivered   = np.zeros(n_objects, dtype=bool)
    carrying    = np.full(individuals, -1, dtype=int)

    _nest_lo = nest_pos - nest_area / 2 + 0.05
    _nest_hi = nest_pos + nest_area / 2 - 0.05

    # [0] iteraciones cargando, [1] buscando, [2] objetos recogidos, [3] totales
    collected_objects = np.zeros((individuals, 4))

    objectbox_center = np.array([box_center * area_limits, box_center * area_limits])

    # ── Posicionamiento inicial (cuadrado del nest, esquina suroeste) ─────────
    spawn_separation = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_repulsion)
    spawn_side = max(nest_area, math.sqrt(individuals * spawn_separation**2 / 0.5))
    spawn_side = min(spawn_side, area_limits - r_repulsion)
    spawn_min  = r_repulsion

    for i in range(individuals):
        placed = False
        for _ in range(config.SPAWN_MAX_ATTEMPTS):
            cx = random.uniform(spawn_min, spawn_side)
            cy = random.uniform(spawn_min, spawn_side)
            if (all(math.hypot(cx - C[j, 0], cy - C[j, 1]) > spawn_separation for j in range(i))
                    and clear_of_obstacles(cx, cy, obstacles, r_repulsion)):
                C[i, 0], C[i, 1] = cx, cy
                placed = True
                break
        if not placed:
            raise ValueError(
                f"No se pudo ubicar el robot {i} con separación mínima de "
                f"{spawn_separation:.3f} m en {config.SPAWN_MAX_ATTEMPTS} intentos."
            )
        C[i, 3] = wrap_angle(random.uniform(0.0, 2 * math.pi))

    dir_explore = C[:, 3].copy()

    # ── Loop principal ────────────────────────────────────────────────────────
    remaining       = n_objects
    last_delivery_t = max_iter
    t = 0

    while remaining > 0 and t < max_iter:
        desired_voltages = np.zeros((individuals, 2))
        carrying_mask_buf[t] = carrying >= 0

        for i in range(individuals):
            noise        = abs(np.random.normal(0.0, 0.005))
            theta_before = C[i, 3]
            pos_i        = C[i, :2]

            # ── Sensado: paredes, obstáculos y vecinos ────────────────────────
            walls     = detect_walls(pos_i, r_repulsion, area_limits)
            obs_pts   = detect_obstacles(pos_i, obstacles, r_repulsion)
            n_blocked = len(walls) + len(obs_pts)
            neighbors = detect_neighbors(
                i, C, r_repulsion, r_orientation, r_attraction, fov, n_blocked
            )
            can_sense = neighbors["n_rep"] == 0 and n_blocked == 0

            # ── Selección del objetivo de influencia ──────────────────────────
            inf_detected = False
            inf_dist     = 0.0
            inf_angle    = 0.0
            n_targets    = 0
            target_range = camera_range

            if can_sense:
                if carrying[i] >= 0:
                    # Sensor de luz: el nest es una fuente de luz de radio r_s.
                    d, ang, vis = _sense(pos_i, C[i, 3], nest_pos, fov_light)
                    if vis and d <= nest_range:
                        inf_detected, inf_dist, inf_angle = True, d, ang
                        n_targets, target_range = 1, nest_range
                else:
                    # Cámara: objetos disponibles en el cono frontal.
                    avail = np.flatnonzero(available)
                    if avail.size:
                        near = avail[np.linalg.norm(objects_pos[avail] - pos_i, axis=1) <= camera_gate]
                        best_d, best_ang = math.inf, 0.0
                        for o in near:
                            d, ang, vis = _sense(pos_i, C[i, 3], objects_pos[o], fov_camera)
                            if vis and d <= camera_range:
                                n_targets += 1
                                if d < best_d:
                                    best_d, best_ang = d, ang
                        if n_targets > 0:
                            inf_detected, inf_dist, inf_angle = True, best_d, best_ang
                            target_range = camera_range
                    # Sensor de luz: la zona de objetos es una fuente de luz de radio r_s.
                    if not inf_detected:
                        d, ang, vis = _sense(pos_i, C[i, 3], objectbox_center, fov_light)
                        if vis and d <= box_range:
                            inf_detected, inf_dist, inf_angle = True, d, ang
                            n_targets, target_range = 1, box_range

            # ── w_I: difuso por robot o constante ─────────────────────────────
            if use_fuzzy and inf_detected:
                n_nbrs  = neighbors["n_rep"] + neighbors["n_ori"] + neighbors["n_att"]
                density = compute_density(n_nbrs)
                d_norm  = compute_distance_norm(inf_dist, target_range, 0.0)
                rb      = "carrying" if (rule_set == "task_adapted" and carrying[i] >= 0) else None
                wi      = compute_wi(density, d_norm, n_targets, rule_base=rb)
            else:
                wi = weights_base["w_I"]
            if inf_detected:
                wi_buf[t, i] = wi
            weights_i = {**weights_base, "w_I": wi}

            # ── Vectores RAOI activos ─────────────────────────────────────────
            active = {}
            all_repulsion = neighbors["rep_neighbors"] + walls + obs_pts
            if all_repulsion:
                rvx, rvy = repulsion_vector(pos_i, all_repulsion)
                r_norm   = max(math.sqrt(rvx**2 + rvy**2), 1e-9)
                active["R"] = (rvx / r_norm, rvy / r_norm)
            if neighbors["n_ori"] > 0:
                ovx, ovy = sum(neighbors["ox"]), sum(neighbors["oy"])
                o_n = max(math.sqrt(ovx**2 + ovy**2), 1e-9)
                active["O"] = (ovx / o_n, ovy / o_n)
            if neighbors["n_att"] > 0:
                avx, avy = sum(neighbors["ax"]), sum(neighbors["ay"])
                a_n = max(math.sqrt(avx**2 + avy**2), 1e-9)
                active["A"] = (avx / a_n, avy / a_n)
            if inf_detected:
                active["I"] = (math.cos(inf_angle), math.sin(inf_angle))

            # ── Estado dominante para visualización ───────────────────────────
            state_now = (1 if "R" in active else
                         4 if "I" in active else
                         3 if "O" in active else
                         2 if "A" in active else 0)
            state_detected[i] = state_now

            # ── Dirección resultante RAOI o exploración libre ─────────────────
            if active:
                desired_theta = combined_direction(C[i, 3], active, weights_i)
            elif free_iters[i] < config.EXPLORE_FREE_ITERS:
                free_iters[i] += 1
                desired_theta  = C[i, 3]
            else:
                dir_explore[i] = wrap_angle(
                    dir_explore[i] + np.random.normal(0.0, config.EXPLORE_TURN_NOISE)
                )
                desired_theta = dir_explore[i]

            if active and state_prev[i] == 0:
                free_iters[i]  = 0
                dir_explore[i] = wrap_angle(
                    C[i, 3] + np.random.normal(0.0, config.DIREXP_RESET_NOISE)
                )

            heading = desired_theta if active else dir_explore[i]
            xT = 0.5 * math.cos(C[i, 3]) + 0.5 * math.cos(heading)
            yT = 0.5 * math.sin(C[i, 3]) + 0.5 * math.sin(heading)
            C[i, 3] = wrap_angle(math.atan2(yT, xT))
            if not active:
                desired_theta = dir_explore[i]

            state_prev[i] = state_now

            desired_voltages[i] = select_voltage(
                active, desired_theta, theta_before,
                inf_dist, target_range, noise, voltages,
            )

        # ── Integración dinámica y corrección por obstáculos ─────────────────
        for i in range(individuals):
            c_prev = C[i].copy()
            C[i], bounced = integrate_robot(
                C[i], desired_voltages[i], dyn, r_repulsion, area_limits,
            )
            if obstacles:
                C[i] = resolve_obstacle_collision(C[i], c_prev, obstacles, area_limits)
            if bounced:
                dir_explore[i] = C[i, 3]
        if config.ROBOT_COLLISIONS:
            resolve_robot_collisions(C, config.ROBOT_BODY_RADIUS, area_limits,
                                     obstacles=obstacles)

        # ── Recolección y depósito (post-integración) ─────────────────────────
        for i in range(individuals):
            if carrying[i] >= 0:
                objects_pos[carrying[i]] = C[i, :2].copy()
                if float(np.linalg.norm(C[i, :2] - nest_pos)) <= deposit_radius:
                    o = carrying[i]
                    objects_pos[o]  = rng.uniform(_nest_lo, _nest_hi)
                    delivered[o]    = True
                    carrying[i]     = -1
                    remaining      -= 1
                    last_delivery_t = t
                    # El paso de entrega ya se contó como transporte en la
                    # iteración anterior; no se suma aquí para no duplicarlo.
                    continue
            else:
                for o in np.flatnonzero(available):
                    if float(np.linalg.norm(C[i, :2] - objects_pos[o])) <= pick_radius:
                        available[o] = False
                        carrying[i]  = o
                        collected_objects[i, 2] += 1
                        break

            if carrying[i] >= 0:
                collected_objects[i, 0] += 1

        # ── Registro ──────────────────────────────────────────────────────────
        report_buf[t, :, 0] = C[:, 0]
        report_buf[t, :, 1] = C[:, 1]
        report_buf[t, :, 2] = C[:, 2]
        report_buf[t, :, 3] = C[:, 3]
        report_buf[t, :, 4] = np.degrees(C[:, 3])
        report_buf[t, :, 5] = C[:, 4]
        report_buf[t, :, 6] = C[:, 5]
        report_buf[t, :, 7] = state_detected
        obj_report_buf[t]      = objects_pos
        carrying_report_buf[t] = carrying
        delivered_buf[t]       = n_objects - remaining

        if progress_callback is not None:
            progress_callback(t + 1, max_iter, int(np.sum(delivered)))
        t += 1

    report          = report_buf[:t]
    objects_report  = obj_report_buf[:t]
    carrying_report = carrying_report_buf[:t]
    wi_report       = wi_buf[:t]

    collected_objects[:, 1] = t - collected_objects[:, 0]
    collected_objects[:, 3] = t

    result = mtr.foraging_metrics(
        report            = report,
        collected_objects = collected_objects,
        n_objects         = n_objects,
        individuals       = individuals,
        iterations        = t,
        last_delivery_t   = last_delivery_t,
        delivered         = delivered,
        wi_report         = wi_report,
        carrying_mask     = carrying_mask_buf[:t],
        delivered_series  = delivered_buf[:t],
        obstacles         = obstacles,
        r_rep             = r_repulsion,
    )

    if animation:
        env = {
            "area_limits":        area_limits,
            "influence_radius":   box_range,
            "box_radius":         box_range,
            "nest_position":      list(nest_pos),
            "nest_radius":        nest_range,
            "nest_area_side":     nest_area,
            "box_center":         box_center,
            "box_limits":         box_limits,
            "objectbox_center":   list(objectbox_center),
            "obstacles":          obstacles,
        }
        from . import visualization as viz  # pygame/OpenCV solo si se anima
        viz.animate_foraging(
            report          = report,
            objects_report  = objects_report,
            carrying_report = carrying_report,
            env             = env,
            interval        = config.ANIMATION_INTERVAL,
            show_zones      = config.SHOW_ZONES,
            show_trail      = config.SHOW_TRAIL,
            trail_length    = config.TRAIL_LENGTH,
            save_path       = "foraging.mp4",
            screen_size     = config.SCREEN_SIZE,
        )

    return report, objects_report, result


# ══════════════════════════════════════════════════════════════════════════════
# Exportación y consola
# ══════════════════════════════════════════════════════════════════════════════

METRIC_KEYS: list = [
    "completion_time", "success_fraction", "delivered", "objects_undelivered",
    "mean_search_time", "mean_delivery_time", "mean_transport_fraction",
    "idle_fraction", "load_balance_std", "cohesion_mean", "swarm_area_mean",
    "mean_speed", "distance_traveled_mean", "collision_rate",
    "influence_weight_mean", "influence_weight_std", "influence_active_fraction",
    "influence_weight_mean_searching", "influence_weight_mean_carrying",
    "obstacle_interaction_rate",
]
"""Orden de columnas de métricas en los CSV de foraging."""


def _print_results(metrics: dict, elapsed: float, iterations: int) -> None:
    """
    Imprime la tabla de métricas de una corrida.

    Args:
        metrics:    Dict de métricas de foraging.
        elapsed:    Tiempo de ejecución (s).
        iterations: Iteraciones ejecutadas.
    """
    sep = "━" * 56
    print(f"\n{sep}\n  RAOI — Foraging · Resultados\n{sep}")
    for k in METRIC_KEYS:
        v = metrics[k]
        print(f"  {k:<34}: {v:>12.4f}" if isinstance(v, float) else f"  {k:<34}: {v:>12}")
    print(f"{sep}\n  Iteraciones: {iterations}   Tiempo: {elapsed:.2f} s\n{sep}\n")


def save_csv(rows: list, path: str) -> str:
    """
    Guarda una lista de dicts como CSV (una fila por corrida).

    Args:
        rows: Lista de dicts con las mismas claves.
        path: Ruta del archivo de salida.

    Returns:
        Ruta escrita.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def _ask(prompt: str, default, cast):
    """Pregunta por consola con valor por defecto (Enter lo acepta)."""
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            print("  ✗ Valor inválido.")


def _ask_yn(prompt: str, default: bool) -> bool:
    """Pregunta sí/no por consola."""
    d = "s" if default else "n"
    while True:
        raw = input(f"  {prompt} (s/n) [{d}]: ").strip().lower()
        if raw == "":
            return default
        if raw in ("s", "si", "sí", "y", "yes"):
            return True
        if raw in ("n", "no"):
            return False


def _ask_scenario() -> dict:
    """Pregunta interactivamente los parámetros comunes de foraging."""
    r = config.RAOI_RADII
    print("\n  ── Foraging ──────────────────────────────────────────────")
    p = {
        "n_objects":   _ask("Objetos", config.FORAGING_DEFAULT_OBJECTS, int),
        "individuals": _ask("Robots", config.DEFAULT_INDIVIDUALS, int),
        "r_r":         _ask("r_r (m)", r["r_repulsion"], float),
        "o_r":         _ask("r_o (m)", r["r_orientation"], float),
        "a_r":         _ask("r_a (m)", r["r_attraction"], float),
        "i_r":         _ask("r_I sensor de luz (m)", config.FORAGING_DEFAULT_INFLUENCE_RADIUS, float),
        "obj_r":       _ask("r_d cámara de objetos (m)", config.FORAGING_OBJECT_SENSOR_RADIUS, float),
        "nest_r_s":    _ask("r_s luz del nest (m)", config.FORAGING_NEST_STIMULUS_RADIUS, float),
        "box_r_s":     _ask("r_s luz de la zona de objetos (m)", config.FORAGING_BOX_STIMULUS_RADIUS, float),
    }
    obs_key = _ask("Obstáculos (none/low/medium/high)", "none", str)
    p["obstacles"] = config.OBSTACLES_SCENARIOS.get(obs_key, [])
    p["use_fuzzy"] = _ask_yn("¿Activar w_I difuso?", True)
    if p["use_fuzzy"]:
        p["rule_set"] = _ask("Bases de reglas (stimulus_count/task_adapted)", config.FUZZY_RULE_SET, str)
    return p


def single_run(params: Optional[dict] = None, animation: Optional[bool] = None) -> tuple:
    """
    Corrida individual con barra de progreso, tabla de métricas y guardado.

    Args:
        params:    Dict con argumentos de run() (sin animation/seed).
                   None → se preguntan por consola.
        animation: True para animar al terminar. None → se pregunta.

    Returns:
        (report, objects_report, metrics) — ídem run().
    """
    params = params if params is not None else _ask_scenario()
    if animation is None:
        animation = _ask_yn("¿Mostrar animación?", False)

    max_iter = max_iterations(params["n_objects"], params["individuals"])
    bar = tqdm(total=max_iter, desc="Foraging", unit="iter", ncols=72)
    last = [0]

    def _cb(t: int, total: int, delivered: int) -> None:
        bar.update(t - last[0])
        bar.set_postfix(obj=f"{delivered}/{params['n_objects']}")
        last[0] = t

    t0 = time.time()
    report, objects_report, metrics = run(**params, animation=animation, progress_callback=_cb)
    bar.close()
    _print_results(metrics, time.time() - t0, report.shape[0])
    return report, objects_report, metrics


def statistical_run(
    replicas: int,
    params:   Optional[dict] = None,
    output_dir: str = "results/foraging",
) -> list:
    """
    Ejecuta réplicas independientes y guarda las métricas en CSV.

    Cada réplica usa la semilla config.SEED + índice de réplica.

    Args:
        replicas:   Número de réplicas.
        params:     Dict con argumentos de run(). None → se preguntan.
        output_dir: Carpeta de salida del CSV.

    Returns:
        Lista de dicts, una fila por réplica (parámetros + métricas).
    """
    params = params if params is not None else _ask_scenario()
    rows = []
    for r in tqdm(range(replicas), desc="Réplicas", unit="rep", ncols=72):
        _, _, m = run(**params, animation=False, seed=config.SEED + r)
        rows.append(_row(params, r, m))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = save_csv(rows, os.path.join(output_dir, f"foraging_{stamp}.csv"))
    _print_summary(rows)
    print(f"  CSV: {path}")
    try:
        from .export import save_xlsx_for_csv
        save_xlsx_for_csv(rows, path, "foraging",
                          meta={"replicas": replicas, "params": params},
                          metric_keys=METRIC_KEYS)
    except ImportError:
        print("  (Excel omitido: pip install pandas openpyxl)")
    return rows


def _row(params: dict, replica: int, metrics: dict) -> dict:
    """Arma una fila de CSV con parámetros de la corrida y métricas."""
    row = {
        "task": "foraging", "replica": replica, "seed": config.SEED + replica,
        "n_objects": params["n_objects"], "individuals": params["individuals"],
        "r_r": params["r_r"], "o_r": params["o_r"], "a_r": params["a_r"],
        "i_r": params.get("i_r") or config.FORAGING_DEFAULT_INFLUENCE_RADIUS,
        "obj_r": params.get("obj_r") or config.FORAGING_OBJECT_SENSOR_RADIUS,
        "nest_r_s": (params.get("nest_r_s") if params.get("nest_r_s") is not None
                     else config.FORAGING_NEST_STIMULUS_RADIUS),
        "box_r_s": (params.get("box_r_s") if params.get("box_r_s") is not None
                    else config.FORAGING_BOX_STIMULUS_RADIUS),
        "n_obstacles": len(params.get("obstacles") or []),
        "use_fuzzy": int(bool(params.get("use_fuzzy", True))),
        "rule_set": params.get("rule_set") or config.FUZZY_RULE_SET,
    }
    row.update({k: metrics[k] for k in METRIC_KEYS})
    return row


def _print_summary(rows: list) -> None:
    """Imprime media ± desviación estándar de cada métrica sobre las réplicas."""
    sep = "━" * 56
    print(f"\n{sep}\n  Foraging · {len(rows)} réplicas (media ± SD)\n{sep}")
    for k in METRIC_KEYS:
        vals = np.array([r[k] for r in rows], dtype=float)
        print(f"  {k:<34}: {np.nanmean(vals):>10.4f} ± {np.nanstd(vals):.4f}")
    print(sep)
