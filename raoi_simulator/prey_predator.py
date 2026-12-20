# -*- coding: utf-8 -*-
"""
Tarea de prey-predator con peso de influencia difuso para los predadores.

El enjambre se divide en dos roles:
  - Predadores: RAOI completo entre ellos (R, O, A). La influencia (I) apunta
    a la presa viva más cercana detectada, tratada como estímulo móvil con
    el modelo r_I + r_s (la presa ilumina en todas direcciones y el predador
    la percibe con su sensor de luz frontal).
  - Presas: solo repulsión (huyen de predadores, paredes, obstáculos y otras
    presas). Sin repulsión activa exploran libremente. Su comportamiento no
    usa lógica difusa.

Peso de influencia difuso de los predadores (use_fuzzy=True):
  Se usa el sistema Mamdani de la tarea de agregación
  (fuzzy_influence.compute_wi) con las entradas:
    E1 — densidad local: predadores vecinos en R, O y A, saturada en
         fuzzy_influence.DENSITY_SATURATION.
    E2 — distancia a la presa seleccionada normalizada por i_r + r_s.
    E3 — número de presas vivas detectadas.
  Con use_fuzzy=False, w_I es el valor constante de config.RAOI_WEIGHTS.

Condición de captura (sectores de escape):
  Alrededor de cada presa viva se acumulan arcos angulares bloqueados por
  predadores dentro del radio de cooperación, por paredes cercanas y, si
  config.OBSTACLES_BLOCK_ESCAPE es True, por obstáculos cercanos. Si el
  hueco libre máximo es menor a ENCIRCLEMENT_GAP_THRESHOLD y cooperan al
  menos MIN_PREDATORS_FOR_CAPTURE predadores, la presa queda capturada,
  se congela y actúa como obstáculo de repulsión.

Referencia:
  Ordaz-Rivas et al. (2021). Flock of Robots with Self-Cooperation for
  Prey-Predator Task. Journal of Intelligent & Robotic Systems.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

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
    detect_influence,
    detect_neighbors,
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
from .foraging import _ask, _ask_yn, save_csv
from .fuzzy_influence import compute_density, compute_distance_norm, compute_wi


# ══════════════════════════════════════════════════════════════════════════════
# Geometría angular del encierro
# ══════════════════════════════════════════════════════════════════════════════

def _wall_block_sectors(pos: np.ndarray, margin: float, area_limits: float) -> list:
    """
    Sectores de escape bloqueados por paredes cercanas a la presa.

    Args:
        pos:         Posición [x, y] de la presa (m).
        margin:      Distancia a la pared para considerarla cercana (m).
        area_limits: Lado del área cuadrada (m).

    Returns:
        Lista de (ángulo_centro, semiancho) en radianes, uno por pared cercana.
    """
    x, y = float(pos[0]), float(pos[1])
    half = config.WALL_BLOCK_ANGLE / 2.0
    sectors = []
    if y < margin:
        sectors.append((-math.pi / 2, half))
    if y > area_limits - margin:
        sectors.append((math.pi / 2, half))
    if x < margin:
        sectors.append((math.pi, half))
    if x > area_limits - margin:
        sectors.append((0.0, half))
    return sectors


def _obstacle_block_sectors(pos: np.ndarray, margin: float, obstacles: list) -> list:
    """
    Sectores de escape bloqueados por obstáculos cercanos a la presa.

    Cada obstáculo a menos de margin + r_obs del centro de la presa bloquea
    el arco que subtiende: semiancho = asin(r_obs / distancia).

    Args:
        pos:       Posición [x, y] de la presa (m).
        margin:    Radio de repulsión efectivo de la presa (m).
        obstacles: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Lista de (ángulo_centro, semiancho) en radianes.
    """
    sectors = []
    for obs in obstacles:
        ox, oy, orad = float(obs["x"]), float(obs["y"]), float(obs["r"])
        d = math.hypot(ox - pos[0], oy - pos[1])
        if d < margin + orad:
            ang = wrap_angle(math.atan2(oy - pos[1], ox - pos[0]))
            sectors.append((ang, math.asin(min(1.0, orad / max(d, 1e-9)))))
    return sectors


def _max_free_gap(blocked_sectors: list) -> float:
    """
    Hueco angular libre más grande tras fusionar los arcos bloqueados.

    Args:
        blocked_sectors: Lista de (ángulo_centro, semiancho) en radianes.

    Returns:
        Hueco libre máximo en radianes; 2π si no hay sectores.
    """
    if not blocked_sectors:
        return 2 * math.pi

    intervals = []
    for center, half in blocked_sectors:
        start = wrap_angle(center - half)
        end   = wrap_angle(center + half)
        if half >= math.pi:
            return 0.0
        if start <= end:
            intervals.append((start, end))
        else:
            intervals.append((start, 2 * math.pi))
            intervals.append((0.0, end))
    intervals.sort(key=lambda iv: iv[0])

    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    if len(merged) == 1 and merged[0][0] <= 1e-9 and merged[0][1] >= 2 * math.pi - 1e-9:
        return 0.0

    max_gap = 0.0
    for k in range(len(merged)):
        if k + 1 < len(merged):
            gap = merged[k + 1][0] - merged[k][1]
        else:
            gap = (merged[0][0] + 2 * math.pi) - merged[k][1]
        max_gap = max(max_gap, gap)
    return max_gap


def max_iterations(n_preys: int) -> int:
    """
    Límite de iteraciones de una corrida de prey-predator.

    Args:
        n_preys: Número de presas.

    Returns:
        max(PREY_PREDATOR_MIN_ITER, n_preys · PREY_PREDATOR_ITERS_PER_CAPTURE).
    """
    return max(config.PREY_PREDATOR_MIN_ITER, n_preys * config.PREY_PREDATOR_ITERS_PER_CAPTURE)


def _place(
    C:        np.ndarray,
    idx:      range,
    lo:       float,
    hi:       float,
    sep:      float,
    obstacles: list,
    margin:   float,
    label:    str,
    avoid:    Optional[np.ndarray] = None,
    min_dist: float = 0.0,
    area_limits: Optional[float] = None,
) -> None:
    """
    Coloca robots en un cuadrado [lo, hi]² con separación mínima y fuera de obstáculos.

    Args:
        C:         Matriz de estado (N, 6); se modifica en sitio.
        idx:       Índices de los robots a colocar.
        lo, hi:    Límites del cuadrado de spawn (m).
        sep:       Separación mínima entre robots del grupo (m).
        obstacles: Lista de obstáculos.
        margin:    Distancia libre mínima a los obstáculos (m).
        label:     Nombre del grupo para el mensaje de error.
        avoid:     Posiciones (M, 2) de las que hay que alejarse al menos
                   min_dist (p. ej. los predadores al colocar presas).
        min_dist:  Distancia mínima a cada punto de avoid (m).
        area_limits: Si se da y el cuadrado [lo, hi]² no admite al robot,
                   se reintenta en toda el área [margin, area_limits − margin]².
                   Si tampoco ahí se cumple min_dist (enjambres grandes que
                   ocupan casi toda el área), se elige, entre los puntos libres
                   muestreados, el más alejado de avoid.
    """
    def _free(cx: float, cy: float) -> bool:
        return (all(math.hypot(cx - C[j, 0], cy - C[j, 1]) > sep for j in placed_idx)
                and clear_of_obstacles(cx, cy, obstacles, margin))

    def _clearance(cx: float, cy: float) -> float:
        if avoid is None or not avoid.size:
            return math.inf
        return float(np.min(np.hypot(avoid[:, 0] - cx, avoid[:, 1] - cy)))

    def _ok(cx: float, cy: float) -> bool:
        return _free(cx, cy) and _clearance(cx, cy) >= min_dist

    bounds = [(lo, hi)]
    if area_limits is not None:
        bounds.append((margin, area_limits - margin))

    placed_idx = []
    for i in idx:
        for b_lo, b_hi in bounds:
            for _ in range(config.SPAWN_MAX_ATTEMPTS):
                cx, cy = random.uniform(b_lo, b_hi), random.uniform(b_lo, b_hi)
                if _ok(cx, cy):
                    C[i, 0], C[i, 1] = cx, cy
                    placed_idx.append(i)
                    break
            else:
                continue
            break
        else:
            if area_limits is not None and avoid is not None:
                b_lo, b_hi = margin, area_limits - margin
                best, best_c = None, -1.0
                for _ in range(config.SPAWN_MAX_ATTEMPTS):
                    cx, cy = random.uniform(b_lo, b_hi), random.uniform(b_lo, b_hi)
                    if _free(cx, cy):
                        c = _clearance(cx, cy)
                        if c > best_c:
                            best, best_c = (cx, cy), c
                if best is not None:
                    C[i, 0], C[i, 1] = best
                    placed_idx.append(i)
                    continue
            raise ValueError(
                f"No se pudo ubicar {label} {i} con separación {sep:.3f} m. "
                "Reduce el número de robots o los radios de repulsión."
            )


# ══════════════════════════════════════════════════════════════════════════════
# Simulación
# ══════════════════════════════════════════════════════════════════════════════

def run(
    n_predators:       int,
    n_preys:           int,
    r_r:               float,
    o_r:               float,
    a_r:               float,
    i_r:               float,
    prey_r_r:          float,
    prey_r_s:          Optional[float] = None,
    obstacles:         Optional[list] = None,
    use_fuzzy:         bool = True,
    rule_set:          Optional[str] = None,
    animation:         bool = False,
    gap_threshold_deg: Optional[float] = None,
    seed:              Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la simulación de prey-predator.

    Args:
        n_predators: Número de predadores.
        n_preys:     Número de presas.
        r_r:         Radio adicional de repulsión de los predadores (m).
        o_r:         Radio adicional de orientación de los predadores (m).
        a_r:         Radio adicional de atracción de los predadores (m); también
                     define el radio de cooperación para la captura.
        i_r:         Radio sensorial r_I de los predadores (m). Rango efectivo
                     i_r + prey_r_s.
        prey_r_r:    Radio adicional de repulsión de las presas (m).
        prey_r_s:    Radio r_s de la fuente de luz de cada presa (m).
                     None → config.PREY_STIMULUS_RADIUS.
        obstacles:   Lista de dicts {'x', 'y', 'r'}. None → sin obstáculos.
        use_fuzzy:   True: w_I difuso por predador. False: w_I constante.
        rule_set:    "stimulus_count" o "task_adapted" (ver config.FUZZY_RULE_SET).
                     Con "task_adapted"
                     y ≥2 presas detectadas, E1 es la saturación de la presa
                     objetivo y se usa la base 'pursuit_crowded'.
                     None → config.FUZZY_RULE_SET.
        animation:   Si True, reproduce la animación Pygame al terminar.
        gap_threshold_deg: Hueco de escape máximo (grados) para la captura.
                     None → config.ENCIRCLEMENT_GAP_THRESHOLD.
        seed:        Semilla aleatoria. None → config.SEED.
        progress_callback: Función f(t, max_iter, capturadas) por iteración.

    Returns:
        report       : Estado de todos los robots, shape (T, N, 8); predadores
                       en [0, n_predators), presas en [n_predators, N).
        alive_report : Estado vivo de cada presa, shape (T, n_preys).
        metrics      : Dict de métricas (ver metrics.prey_predator_metrics).
    """
    _seed = seed if seed is not None else config.SEED
    random.seed(_seed)
    np.random.seed(_seed)
    rng = np.random.default_rng(_seed)

    area_limits   = config.AREA_LIMITS
    weights_base  = config.RAOI_WEIGHTS.copy()
    fov           = config.RAOI_FOV
    voltages      = config.VOLTAGE
    voltages_prey = {k: v * config.PREY_SPEED_FACTOR for k, v in config.VOLTAGE.items()}
    obstacles     = obstacles if obstacles is not None else []
    rule_set      = rule_set if rule_set is not None else config.FUZZY_RULE_SET
    if rule_set not in ("stimulus_count", "task_adapted"):
        raise ValueError(f"rule_set debe ser 'stimulus_count' o 'task_adapted', no {rule_set!r}.")

    r_rep_pred    = config.ROBOT_BODY_RADIUS + r_r
    r_orientation = config.ROBOT_BODY_RADIUS + o_r
    r_attraction  = config.ROBOT_BODY_RADIUS + a_r
    r_rep_prey    = config.ROBOT_BODY_RADIUS + prey_r_r
    r_s_prey      = prey_r_s if prey_r_s is not None else config.PREY_STIMULUS_RADIUS

    # Sensor de luz del predador: config.FOV_STIMULUS_SENSOR.
    fov_prey = dict(fov)
    fov_prey["fov_influence"] = config.FOV_STIMULUS_SENSOR

    cooperation_radius = r_attraction
    gap_threshold = (math.radians(gap_threshold_deg) if gap_threshold_deg is not None
                     else config.ENCIRCLEMENT_GAP_THRESHOLD)

    N        = n_predators + n_preys
    max_iter = max_iterations(n_preys)
    dyn      = DynamicsConstants()

    C            = np.zeros((N, 6))
    report_buf   = np.zeros((max_iter, N, 8))
    alive_buf    = np.ones((max_iter, n_preys), dtype=bool)
    targets_buf  = np.full((max_iter, n_predators), -1, dtype=int)
    wi_buf       = np.full((max_iter, n_predators), np.nan)
    detected_buf = np.zeros((max_iter, n_predators), dtype=int)
    coop_buf     = np.full((max_iter, n_preys), np.nan)
    coop_capture = np.full(n_preys, np.nan)
    state_now    = np.zeros(N)
    free_iters   = np.zeros(N, dtype=int)
    state_prev   = np.full(N, -1, dtype=int)
    alive        = np.ones(n_preys, dtype=bool)
    capture_time = np.full(n_preys, max_iter, dtype=int)
    pred_target  = np.full(n_predators, -1, dtype=int)

    # ── Posicionamiento inicial ───────────────────────────────────────────────
    sep_pred  = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_rep_pred)
    side_pred = max(config.PREY_PREDATOR_PRED_SPAWN_SIDE, math.sqrt(n_predators * sep_pred**2 / 0.5))
    side_pred = min(side_pred, area_limits - r_rep_pred)
    _place(C, range(n_predators), r_rep_pred, side_pred, sep_pred,
           obstacles, r_rep_pred, "el predador")

    sep_prey  = max(config.SPAWN_MIN_SEPARATION, 2.0 * r_rep_prey)
    side_prey = max(config.PREY_PREDATOR_PREY_SPAWN_SIDE, math.sqrt(n_preys * sep_prey**2 / 0.5))
    side_prey = min(side_prey, area_limits - r_rep_prey)
    center    = area_limits / 2.0
    _place(C, range(n_predators, N), center - side_prey / 2, center + side_prey / 2,
           sep_prey, obstacles, r_rep_prey, "la presa",
           avoid=C[:n_predators, :2].copy(),
           min_dist=config.PREY_PREDATOR_MIN_START_DISTANCE,
           area_limits=area_limits)

    C[:, 3]     = rng.uniform(0.0, 2 * math.pi, size=N)
    dir_explore = C[:, 3].copy()
    empty_nbrs  = {"rep_neighbors": [], "ox": [], "oy": [], "ax": [], "ay": [],
                   "n_rep": 0, "n_ori": 0, "n_att": 0, "perceived": []}

    # ── Loop principal ────────────────────────────────────────────────────────
    t = 0
    while np.any(alive) and t < max_iter:
        desired_voltages = np.zeros((N, 2))

        for i in range(N):
            is_predator = i < n_predators
            if not is_predator and not alive[i - n_predators]:
                continue  # presa capturada: congelada

            noise        = abs(np.random.normal(0.0, 0.005))
            theta_before = C[i, 3]
            pos_i        = C[i, :2]
            r_rep_i      = r_rep_pred if is_predator else r_rep_prey

            walls   = detect_walls(pos_i, r_rep_i, area_limits)
            obs_pts = detect_obstacles(pos_i, obstacles, r_rep_i)

            if is_predator:
                neighbors = detect_neighbors(
                    i, C[:n_predators], r_rep_pred, r_orientation, r_attraction,
                    fov, len(walls) + len(obs_pts),
                ) if n_predators > 1 else empty_nbrs
                # Presas (vivas o capturadas) dentro de r_r también repelen.
                extra = [[C[n_predators + p, 0], C[n_predators + p, 1]]
                         for p in range(n_preys)
                         if math.hypot(*(pos_i - C[n_predators + p, :2])) < r_rep_pred]
            else:
                p_idx = i - n_predators
                rep_sources = [[C[k, 0], C[k, 1]] for k in range(N)
                               if k != i and k != n_predators + p_idx
                               and math.hypot(*(pos_i - C[k, :2])) < r_rep_prey]
                neighbors = dict(empty_nbrs, rep_neighbors=rep_sources, n_rep=len(rep_sources))
                extra = []

            active = {}
            all_rep = neighbors["rep_neighbors"] + walls + obs_pts + extra
            if all_rep:
                rvx, rvy = repulsion_vector(pos_i, all_rep)
                r_norm   = max(math.sqrt(rvx**2 + rvy**2), 1e-9)
                active["R"] = (rvx / r_norm, rvy / r_norm)

            inf_dist, inf_angle, inf_detected = 0.0, 0.0, 0
            wi = weights_base["w_I"]

            if is_predator:
                if neighbors["n_ori"] > 0:
                    ovx, ovy = sum(neighbors["ox"]), sum(neighbors["oy"])
                    o_n = max(math.sqrt(ovx**2 + ovy**2), 1e-9)
                    active["O"] = (ovx / o_n, ovy / o_n)
                if neighbors["n_att"] > 0:
                    avx, avy = sum(neighbors["ax"]), sum(neighbors["ay"])
                    a_n = max(math.sqrt(avx**2 + avy**2), 1e-9)
                    active["A"] = (avx / a_n, avy / a_n)

                # Presa objetivo: la viva más cercana detectada. La repulsión
                # entre predadores no suprime la detección: cerrar el cerco
                # exige seguir percibiendo a la presa mientras se evitan.
                target_idx, best_dist, n_detected = -1, math.inf, 0
                for p in range(n_preys):
                    if not alive[p]:
                        continue
                    d, ang, det = detect_influence(
                        pos_i, C[i, 3], C[n_predators + p, :2].tolist(), i_r,
                        fov_prey, 0, len(walls), stimulus_radius=r_s_prey,
                    )
                    if det:
                        n_detected += 1
                        if d < best_dist:
                            best_dist, target_idx = d, p
                            inf_dist, inf_angle, inf_detected = d, ang, det
                pred_target[i]     = target_idx
                detected_buf[t, i] = n_detected

                if inf_detected:
                    if use_fuzzy:
                        d_norm = compute_distance_norm(inf_dist, i_r, r_s_prey)
                        if rule_set == "task_adapted" and n_detected >= 2:
                            # Saturación de la presa objetivo, con información
                            # local: predadores que este robot percibe en sus
                            # zonas R, O y A y que están dentro del radio de
                            # cooperación de la posición percibida de la presa.
                            prey_xy = pos_i + inf_dist * np.array(
                                [math.cos(inf_angle), math.sin(inf_angle)]
                            )
                            crowd = sum(
                                1 for k in neighbors["perceived"]
                                if math.hypot(*(C[k, :2] - prey_xy)) < cooperation_radius
                            )
                            saturation = min(crowd / max(config.PREY_CROWDING_SATURATION, 1), 1.0)
                            wi = compute_wi(saturation, d_norm, n_detected,
                                            rule_base="pursuit_crowded")
                        else:
                            n_nbrs  = neighbors["n_rep"] + neighbors["n_ori"] + neighbors["n_att"]
                            density = compute_density(n_nbrs)
                            wi      = compute_wi(density, d_norm, n_detected)
                    wi_buf[t, i] = wi
                    active["I"] = (math.cos(inf_angle), math.sin(inf_angle))

            # En predadores I tiene prioridad sobre R en el color de estado:
            # R e I coexisten por diseño mientras cierran el cerco.
            s = (4 if "I" in active else 1 if "R" in active else
                 3 if "O" in active else 2 if "A" in active else 0)
            state_now[i] = s

            if active:
                desired_theta = combined_direction(C[i, 3], active, {**weights_base, "w_I": wi})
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
            state_prev[i] = s

            desired_voltages[i] = select_voltage(
                active, desired_theta, theta_before,
                inf_dist, i_r if is_predator else 0.0, noise,
                voltages if is_predator else voltages_prey,
                stimulus_radius=r_s_prey if is_predator else 0.0,
                repulsion_voltage=None if is_predator else voltages_prey["attraction"],
            )

        # ── Integración dinámica y corrección por obstáculos ─────────────────
        for i in range(N):
            if i >= n_predators and not alive[i - n_predators]:
                continue
            c_prev = C[i].copy()
            C[i], bounced = integrate_robot(
                C[i], desired_voltages[i], dyn,
                r_rep_pred if i < n_predators else r_rep_prey, area_limits,
            )
            if obstacles:
                C[i] = resolve_obstacle_collision(C[i], c_prev, obstacles, area_limits)
            if bounced:
                dir_explore[i] = C[i, 3]
        if config.ROBOT_COLLISIONS:
            # Las presas capturadas quedan fijas: solo se mueve el otro cuerpo.
            movable = np.concatenate([np.ones(n_predators, dtype=bool), alive])
            resolve_robot_collisions(C, config.ROBOT_BODY_RADIUS, area_limits,
                                     movable=movable, obstacles=obstacles)

        # ── Evaluación de captura ─────────────────────────────────────────────
        for p in range(n_preys):
            if not alive[p]:
                continue
            prey_xy = C[n_predators + p, :2]
            blocked, n_coop = [], 0
            for k in range(n_predators):
                d = math.hypot(*(prey_xy - C[k, :2]))
                if d < cooperation_radius:
                    n_coop += 1
                    ang = wrap_angle(math.atan2(C[k, 1] - prey_xy[1], C[k, 0] - prey_xy[0]))
                    blocked.append((ang, math.asin(min(1.0, r_rep_pred / max(d, 1e-9)))))
            blocked += _wall_block_sectors(prey_xy, r_rep_prey, area_limits)
            if config.OBSTACLES_BLOCK_ESCAPE and obstacles:
                blocked += _obstacle_block_sectors(prey_xy, r_rep_prey, obstacles)
            coop_buf[t, p] = n_coop
            if _max_free_gap(blocked) < gap_threshold and n_coop >= config.MIN_PREDATORS_FOR_CAPTURE:
                alive[p]        = False
                capture_time[p] = t
                coop_capture[p] = n_coop

        # ── Registro ──────────────────────────────────────────────────────────
        report_buf[t, :, 0] = C[:, 0]
        report_buf[t, :, 1] = C[:, 1]
        report_buf[t, :, 2] = C[:, 2]
        report_buf[t, :, 3] = C[:, 3]
        report_buf[t, :, 4] = np.degrees(C[:, 3])
        report_buf[t, :, 5] = C[:, 4]
        report_buf[t, :, 6] = C[:, 5]
        report_buf[t, :, 7] = state_now
        alive_buf[t]   = alive
        targets_buf[t] = pred_target

        if progress_callback is not None:
            progress_callback(t + 1, max_iter, int(np.sum(~alive)))
        t += 1

    report       = report_buf[:t]
    alive_report = alive_buf[:t]

    result = mtr.prey_predator_metrics(
        report         = report,
        alive_report   = alive_report,
        targets_report = targets_buf[:t],
        n_predators    = n_predators,
        n_preys        = n_preys,
        capture_time   = capture_time,
        iterations     = t,
        wi_report      = wi_buf[:t],
        detected_report = detected_buf[:t],
        coop_report    = coop_buf[:t],
        coop_at_capture = coop_capture,
        obstacles      = obstacles,
        r_rep          = r_rep_pred,
    )

    if animation:
        from . import visualization as viz  # pygame/OpenCV solo si se anima
        viz.animate_prey_predator(
            report, alive_report,
            {"area_limits": area_limits, "n_predators": n_predators,
             "n_preys": n_preys, "obstacles": obstacles},
        )

    return report, alive_report, result


# ══════════════════════════════════════════════════════════════════════════════
# Exportación y consola
# ══════════════════════════════════════════════════════════════════════════════

METRIC_KEYS: list = [
    "completion_time", "success_fraction", "n_captured", "first_capture_time",
    "mean_capture_time", "capture_time_std", "predator_engagement_fraction",
    "target_distribution_entropy", "prey_crowding_excess", "predators_at_capture",
    "cohesion_mean", "swarm_area_mean", "dispersion", "mean_speed",
    "distance_traveled_mean", "collision_rate",
    "influence_weight_mean", "influence_weight_std", "influence_active_fraction",
    "influence_weight_mean_single_prey", "influence_weight_mean_multi_prey",
    "obstacle_interaction_rate",
]
"""Orden de columnas de métricas en los CSV de prey-predator."""


def _ask_scenario() -> dict:
    """Pregunta interactivamente los parámetros de prey-predator."""
    r = config.RAOI_RADII
    print("\n  ── Prey-predator ─────────────────────────────────────────")
    p = {
        "n_predators": _ask("Predadores", config.PREY_PREDATOR_DEFAULT_PREDATORS, int),
        "n_preys":     _ask("Presas", config.PREY_PREDATOR_DEFAULT_PREYS, int),
        "r_r":         _ask("r_r predadores (m)", r["r_repulsion"], float),
        "o_r":         _ask("r_o predadores (m)", r["r_orientation"], float),
        "a_r":         _ask("r_a predadores (m)", r["r_attraction"], float),
        "i_r":         _ask("r_I predadores (m)", config.PREY_PREDATOR_DEFAULT_INFLUENCE_RADIUS, float),
        "prey_r_r":    _ask("r_r presas (m)", config.PREY_REPULSION_RADIUS_RECOMMENDED, float),
        "prey_r_s":    _ask("r_s luz de las presas (m)", config.PREY_STIMULUS_RADIUS, float),
    }
    obs_key = _ask("Obstáculos (none/low/medium/high)", "none", str)
    p["obstacles"] = config.OBSTACLES_SCENARIOS.get(obs_key, [])
    p["use_fuzzy"] = _ask_yn("¿Activar w_I difuso en predadores?", True)
    if p["use_fuzzy"]:
        p["rule_set"] = _ask("Bases de reglas (stimulus_count/task_adapted)", config.FUZZY_RULE_SET, str)
    return p


def _row(params: dict, replica: int, metrics: dict) -> dict:
    """Arma una fila de CSV con parámetros de la corrida y métricas."""
    row = {
        "task": "prey_predator", "replica": replica, "seed": config.SEED + replica,
        "n_predators": params["n_predators"], "n_preys": params["n_preys"],
        "r_r": params["r_r"], "o_r": params["o_r"], "a_r": params["a_r"],
        "i_r": params["i_r"], "prey_r_r": params["prey_r_r"],
        "prey_r_s": (params.get("prey_r_s") if params.get("prey_r_s") is not None
                     else config.PREY_STIMULUS_RADIUS),
        "n_obstacles": len(params.get("obstacles") or []),
        "use_fuzzy": int(bool(params.get("use_fuzzy", True))),
        "rule_set": params.get("rule_set") or config.FUZZY_RULE_SET,
    }
    row.update({k: metrics[k] for k in METRIC_KEYS})
    return row


def single_run(params: Optional[dict] = None, animation: Optional[bool] = None) -> tuple:
    """
    Corrida individual con barra de progreso y tabla de métricas.

    Args:
        params:    Dict con argumentos de run() (sin animation/seed).
                   None → se preguntan por consola.
        animation: True para animar al terminar. None → se pregunta.

    Returns:
        (report, alive_report, metrics) — ídem run().
    """
    params = params if params is not None else _ask_scenario()
    if animation is None:
        animation = _ask_yn("¿Mostrar animación?", False)

    bar  = tqdm(total=max_iterations(params["n_preys"]), desc="Prey-predator", unit="iter", ncols=72)
    last = [0]

    def _cb(t: int, total: int, captured: int) -> None:
        bar.update(t - last[0])
        bar.set_postfix(cap=f"{captured}/{params['n_preys']}")
        last[0] = t

    t0 = time.time()
    report, alive_report, metrics = run(**params, animation=animation, progress_callback=_cb)
    bar.close()

    sep = "━" * 56
    print(f"\n{sep}\n  RAOI — Prey-predator · Resultados\n{sep}")
    for k in METRIC_KEYS:
        v = metrics[k]
        print(f"  {k:<30}: {v:>12.4f}" if isinstance(v, float) else f"  {k:<30}: {v:>12}")
    print(f"{sep}\n  Iteraciones: {report.shape[0]}   Tiempo: {time.time() - t0:.2f} s\n{sep}\n")
    return report, alive_report, metrics


def statistical_run(
    replicas:   int,
    params:     Optional[dict] = None,
    output_dir: str = "results/prey_predator",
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
    path = save_csv(rows, os.path.join(output_dir, f"prey_predator_{stamp}.csv"))

    sep = "━" * 56
    print(f"\n{sep}\n  Prey-predator · {replicas} réplicas (media ± SD)\n{sep}")
    for k in METRIC_KEYS:
        vals = np.array([row[k] for row in rows], dtype=float)
        print(f"  {k:<30}: {np.nanmean(vals):>10.4f} ± {np.nanstd(vals):.4f}")
    print(f"{sep}\n  CSV: {path}")
    try:
        from .export import save_xlsx_for_csv
        save_xlsx_for_csv(rows, path, "prey_predator",
                          meta={"replicas": replicas, "params": params},
                          metric_keys=METRIC_KEYS)
    except ImportError:
        print("  (Excel omitido: pip install pandas openpyxl)")
    return rows
