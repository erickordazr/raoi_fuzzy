# -*- coding: utf-8 -*-
"""
Métricas de desempeño del enjambre RAOI para las tres tareas.

Centraliza todos los indicadores de evaluación en un único módulo.
Las funciones son stateless: reciben el reporte completo de la simulación
y devuelven escalares, arrays o diccionarios. No dependen del estado interno
del simulador y pueden usarse desde cualquier script de análisis externo.

Métricas de convergencia:
  convergence_time              — iteración en que el enjambre detecta el estímulo
                                  (rango r_I + r_s). Excluye t=0 (estado inicial).
  convergence_time_per_stimulus — convergence_time calculado por estímulo individual.
  physical_convergence_time     — iteración en que el porcentaje umbral del enjambre
                                  llega físicamente al cuerpo del estímulo (rango r_s).

Métricas de cohesión y fragmentación:
  cohesion_mean             — distancia media al centroide, promediada en el tiempo.
  cohesion_final            — distancia media al centroide en la última iteración.
  fragmentation_index       — fracción de pares de robots separados por encima del
                              umbral de fragmentación, calculada por iteración.
  fragmentation_mean        — promedio temporal del índice de fragmentación.
  fragmentation_final       — índice de fragmentación en la última iteración.

Métricas de distribución entre estímulos:
  distribution_entropy      — entropía de Shannon de la distribución final del
                              enjambre entre estímulos (bits).
  robots_per_stimulus       — conteo de robots en cada estímulo al final.

Métricas de permanencia:
  dwell_count               — iteraciones-robot dentro del radio de cada estímulo.
  stimulus_occupancy        — fracción del tiempo con al menos un robot en cada estímulo.
  first_arrival             — primera iteración en que un robot entró al radio del estímulo.
  mean_robots_at_stimulus   — número medio de robots simultáneamente dentro de cada estímulo.
  transit_fraction          — fracción del tiempo que los robots pasaron fuera de
                              cualquier estímulo (en tránsito o exploración).

Métricas de localización por robot:
  localization_stats        — tiempo medio de localización por robot y tasa de
                              falla (robots que nunca llegan a un estímulo).

Métricas comunes a las tres tareas:
  distance_traveled_mean    — distancia media recorrida por robot.
  collision_rate            — fracción de iteraciones-robot en contacto con otro robot.
  influence_weight_stats    — media, desviación y fracción activa del w_I aplicado.

Métricas de foraging y prey-predator:
  foraging_metrics, prey_predator_metrics, prey_crowding_excess,
  target_distribution_entropy, influence_weight_mean_where (w_I por fase).

Métricas de obstáculos:
  obstacle_interaction_rate — fracción de iteraciones-robot con repulsión activa
                              frente a algún obstáculo.
  detour_ratio              — alargamiento de trayectoria relativo a una línea base
                              sin obstáculos.

Función principal:
  compute_all               — calcula todas las métricas en una sola llamada.

Funciones auxiliares internas (prefijo _):
  _cohesion                 — cohesión de un instante.
  _swarm_area               — área de la elipse de desviaciones estándar.
  _path_length              — longitud de trayectoria por robot.
  snapshot_stats            — estadísticas de un instante para los snapshots canónicos.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León

Referencia:
  Ordaz-Rivas et al. (2018). Collective Tasks for a Flock of Robots
  Using Influence Factor. J. Intelligent & Robotic Systems.
"""

import math
from typing import Optional

import numpy as np

from . import config


# ══════════════════════════════════════════════════════════════════════════════
# Funciones auxiliares internas
# ══════════════════════════════════════════════════════════════════════════════

def _cohesion(positions: np.ndarray) -> float:
    """
    Cohesión instantánea: distancia media de cada robot al centroide del enjambre.

    Args:
        positions: Posiciones de los robots en un instante, shape (N, 2).

    Returns:
        Distancia media al centroide (m). Valor bajo = enjambre compacto.
    """
    centroid  = np.mean(positions, axis=0)
    distances = np.linalg.norm(positions - centroid, axis=1)
    return float(np.mean(distances))


def _swarm_area(positions: np.ndarray) -> float:
    """
    Área estimada del enjambre como elipse de desviaciones estándar.

    Área = π · σ_x · σ_y. Usada internamente para el snapshot_stats.
    Acotada a config.AREA_COVERAGE_MAX_FRACTION del área total del escenario.

    Args:
        positions: Posiciones de los robots en un instante, shape (N, 2).

    Returns:
        Área estimada (m²).
    """
    centroid = np.mean(positions, axis=0)
    std_x    = math.sqrt(float(np.mean((positions[:, 0] - centroid[0])**2)))
    std_y    = math.sqrt(float(np.mean((positions[:, 1] - centroid[1])**2)))
    area     = math.pi * std_x * std_y
    max_area = (config.AREA_LIMITS**2) * config.AREA_COVERAGE_MAX_FRACTION
    return min(area, max_area)


def _path_length(report: np.ndarray) -> np.ndarray:
    """
    Longitud de trayectoria acumulada por cada robot a lo largo de la simulación.

    Args:
        report: Estado del enjambre, shape (T, N, ≥2).

    Returns:
        Array de shape (N,) con la distancia total recorrida por cada robot (m).
    """
    T, N, _ = report.shape
    lengths  = np.zeros(N)
    for t in range(1, T):
        dx = report[t, :, 0] - report[t-1, :, 0]
        dy = report[t, :, 1] - report[t-1, :, 1]
        lengths += np.sqrt(dx**2 + dy**2)
    return lengths


# ══════════════════════════════════════════════════════════════════════════════
# Métricas comunes a las tres tareas
# ══════════════════════════════════════════════════════════════════════════════

def distance_traveled_mean(report: np.ndarray) -> float:
    """
    Distancia media recorrida por robot durante la corrida.

    Es el costo de desplazamiento del enjambre y una aproximación al consumo
    de energía (Ordaz-Rivas et al., 2021a).

    Args:
        report: Estado de los robots evaluados, shape (T, N, ≥2).

    Returns:
        Distancia media por robot (m).
    """
    return float(np.mean(_path_length(report)))


def collision_rate(
    report:      np.ndarray,
    body_radius: float = config.ROBOT_BODY_RADIUS,
) -> float:
    """
    Fracción de iteraciones-robot en contacto físico con otro robot.

    Dos robots están en contacto cuando la distancia entre sus centros es
    menor que 2·body_radius. La repulsión RAOI debería evitarlo; un valor
    distinto de cero indica que otras componentes (por ejemplo una
    influencia con peso alto) se impusieron a la repulsión.

    Args:
        report:      Estado de los robots evaluados, shape (T, N, ≥2).
        body_radius: Radio físico del robot (m).

    Returns:
        Fracción ∈ [0, 1]. 0 = ningún contacto durante la corrida.
    """
    T, N, _ = report.shape
    if N < 2:
        return 0.0
    contact = 2.0 * body_radius
    count   = 0
    for t in range(T):
        pos   = report[t, :, :2]
        dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        count += int(np.sum(np.min(dists, axis=1) < contact))
    return count / max(T * N, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de convergencia
# ══════════════════════════════════════════════════════════════════════════════

def convergence_time(
    report:             np.ndarray,
    influence_position: list,
    influence_radius:   float,
    threshold:          float = config.LOCALIZATION_THRESHOLD,
) -> int:
    """
    Iteración en que la fracción 'threshold' del enjambre alcanzó el estímulo.

    Un robot "alcanza" el estímulo cuando su distancia al centro es menor que
    influence_radius. Si el umbral nunca se alcanza, devuelve el número total
    de iteraciones como peor caso.

    Args:
        report:             Estado del enjambre, shape (T, N, ≥8).
        influence_position: Posición [x, y] del estímulo (m).
        influence_radius:   Radio efectivo de detección r_I + r_s (m).
        threshold:          Fracción mínima del enjambre requerida ∈ (0, 1].

    Returns:
        Iteración de convergencia ∈ [0, T]. T si nunca se alcanzó.
    """
    iterations, n_robots, _ = report.shape
    inf_pos = np.array(influence_position)

    for t in range(1, iterations):   # t=0 excluido: es el estado inicial, no convergencia
        distances = np.linalg.norm(report[t, :, :2] - inf_pos, axis=1)
        if np.sum(distances < influence_radius) / n_robots >= threshold:
            return t

    return iterations


def convergence_time_per_stimulus(
    report:   np.ndarray,
    stimuli:  list,
    i_r:      float,
    threshold: float = config.LOCALIZATION_THRESHOLD,
) -> list:
    """
    convergence_time calculado individualmente para cada estímulo.

    Útil cuando el enjambre se fragmenta: permite comparar la velocidad
    de convergencia a cada fuente por separado.

    Args:
        report:    Estado del enjambre, shape (T, N, ≥2).
        stimuli:   Lista de dicts {'x', 'y', 'r'}.
        i_r:       Radio sensorial del robot r_I (m).
        threshold: Fracción mínima del enjambre requerida.

    Returns:
        Lista de enteros, uno por estímulo. T si el umbral no se alcanzó.
    """
    return [
        convergence_time(
            report,
            [s["x"], s["y"]],
            i_r + float(s.get("r", 1.0)),
            threshold,
        )
        for s in stimuli
    ]



def physical_convergence_time_per_stimulus(
    report:    np.ndarray,
    stimuli:   list,
    threshold: float = config.LOCALIZATION_THRESHOLD,
) -> list:
    """
    Iteración en que una fracción del enjambre llega físicamente a cada estímulo.

    A diferencia de convergence_time (que usa el rango de detección r_I + r_s),
    esta métrica usa únicamente r_s como radio de referencia. Mide cuándo
    el enjambre no solo detecta el estímulo sino que llega a su cuerpo físico.

    Es la versión porcentual de first_arrival: mientras first_arrival registra
    cuándo llega el primer robot (1/N), physical_convergence_time registra
    cuándo llega la fracción 'threshold' del enjambre.

    Ejemplos de interpretación con threshold=0.5:
      - physical_convergence_time[k] = 80 → en la iteración 80 la mitad del
        enjambre estaba dentro del radio r_s del estímulo k.
      - physical_convergence_time[k] = T  → menos de la mitad del enjambre
        llegó físicamente al estímulo durante la simulación.

    Args:
        report:    Estado del enjambre, shape (T, N, ≥2).
        stimuli:   Lista de dicts {'x', 'y', 'r'}.
        threshold: Fracción mínima del enjambre requerida ∈ (0, 1].
                   Default: config.LOCALIZATION_THRESHOLD.

    Returns:
        Lista de enteros, uno por estímulo. T si el umbral no se alcanzó.
    """
    T, N, _ = report.shape
    results  = []

    for stim in stimuli:
        sx  = float(stim["x"])
        sy  = float(stim["y"])
        r_s = float(stim.get("r", 1.0))
        found = T

        for t in range(1, T):   # t=0 excluido: estado inicial, no convergencia
            distances = np.linalg.norm(report[t, :, :2] - np.array([sx, sy]), axis=1)
            if np.sum(distances < r_s) / N >= threshold:
                found = t
                break

        results.append(found)

    return results

def physical_convergence_time(
    report:    np.ndarray,
    stimuli:   list,
    threshold: float = config.LOCALIZATION_THRESHOLD,
) -> int:
    """
    Iteración en que la fracción 'threshold' del enjambre completo logró
    llegar físicamente a *cualquier* estímulo del escenario (unión de estados).

    Args:
        report:    Estado del enjambre, shape (T, N, ≥2).
        stimuli:   Lista de dicts {'x', 'y', 'r'}.
        threshold: Fracción mínima del enjambre requerida.

    Returns:
        Iteración de convergencia global ∈ [0, T]. T si nunca se alcanzó.
    """
    T, N, _ = report.shape

    for t in range(1, T):   # t=0 excluido
        robots_at_any_stim = 0
        for i in range(N):
            px = float(report[t, i, 0])
            py = float(report[t, i, 1])
            in_any = any(
                math.sqrt((px - float(s["x"]))**2 + (py - float(s["y"]))**2)
                < float(s.get("r", 1.0))
                for s in stimuli
            )
            if in_any:
                robots_at_any_stim += 1

        if robots_at_any_stim / N >= threshold:
            return t

    return T


def localization_stats(report: np.ndarray, stimuli: list) -> dict:
    """
    Tiempo de localización por robot y tasa de falla (Ordaz-Rivas y
    Torres-Treviño, 2024, funciones f1 y f3).

    El tiempo de localización de un robot es la primera iteración (t ≥ 1) en
    que entra al radio r_s de cualquier estímulo. Un robot que nunca llega
    cuenta con el tiempo máximo T, de modo que las fallas penalizan la media.

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Dict con:
          mean_localization_time — media por robot del tiempo de localización (iter).
          failure_rate           — fracción de robots que nunca llegaron a un estímulo.
    """
    T, N, _ = report.shape
    times = np.full(N, T, dtype=float)
    if T > 1 and stimuli:
        inside = np.zeros((T - 1, N), dtype=bool)
        for s in stimuli:
            d = np.linalg.norm(report[1:, :, :2] - np.array([s["x"], s["y"]], dtype=float), axis=-1)
            inside |= d < float(s.get("r", 1.0))
        reached = np.any(inside, axis=0)
        times[reached] = np.argmax(inside[:, reached], axis=0) + 1
    return {
        "mean_localization_time": float(np.mean(times)),
        "failure_rate":           float(np.mean(times >= T)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de cohesión y fragmentación
# ══════════════════════════════════════════════════════════════════════════════

def cohesion_mean(report: np.ndarray) -> float:
    """
    Distancia media de cada robot al centroide del enjambre, promediada en el tiempo.

    Mide qué tan unidos viajaron los robots durante toda la simulación.
    Un valor bajo indica enjambre compacto; alto indica dispersión crónica.

    Args:
        report: Estado del enjambre, shape (T, N, ≥2).

    Returns:
        Cohesión media (m).
    """
    cohs = np.array([_cohesion(report[t, :, :2]) for t in range(report.shape[0])])
    return float(np.mean(cohs))


def cohesion_final(report: np.ndarray) -> float:
    """
    Distancia media de cada robot al centroide en la última iteración.

    Complementa cohesion_mean: un enjambre puede estar disperso durante
    el viaje pero compacto al llegar. cohesion_final captura el estado final.

    Args:
        report: Estado del enjambre, shape (T, N, ≥2).

    Returns:
        Cohesión en t=T-1 (m).
    """
    return _cohesion(report[-1, :, :2])


def fragmentation_index(
    report: np.ndarray,
    d_min:  float = config.FRAGMENTATION_DISTANCE,
) -> np.ndarray:
    """
    Índice de fragmentación del enjambre en cada iteración.

    Definido como la fracción de pares de robots cuya distancia mutua supera
    d_min. Un enjambre cohesionado tiene índice ≈ 0; uno completamente
    fragmentado tiene índice ≈ 1.

    La distancia d_min se interpreta como la separación mínima a partir de
    la cual dos robots ya no pueden atraerse mutuamente con los radios RAOI
    configurados.

    Args:
        report: Estado del enjambre, shape (T, N, ≥2).
        d_min:  Umbral de separación (m). Por defecto config.FRAGMENTATION_DISTANCE.

    Returns:
        Array de shape (T,) con el índice en cada iteración ∈ [0, 1].
    """
    T, N, _ = report.shape
    indices  = np.zeros(T)

    for t in range(T):
        pos   = report[t, :, :2]
        diff  = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff**2, axis=-1))
        upper = dists[np.triu_indices(N, k=1)]
        if len(upper) > 0:
            indices[t] = float(np.mean(upper > d_min))

    return indices


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de distribución entre estímulos
# ══════════════════════════════════════════════════════════════════════════════

def distribution_entropy(
    report:    np.ndarray,
    stimuli:   list,
    threshold: float = config.STIMULUS_ASSIGNMENT_THRESHOLD,
) -> tuple:
    """
    Distribución final del enjambre entre estímulos y su entropía de Shannon.

    Evalúa la última iteración. Cada robot se asigna al estímulo más cercano
    si su distancia es menor que threshold; de lo contrario queda sin asignar.

    La entropía mide el equilibrio de la distribución:
      - Alta entropía: los robots se distribuyeron equitativamente entre fuentes.
      - Baja entropía: la mayoría convergió a un mismo estímulo.

    Args:
        report:    Estado del enjambre, shape (T, N, ≥2).
        stimuli:   Lista de dicts {'x', 'y', 'r'}.
        threshold: Radio de asignación (m).

    Returns:
        Tupla (robots_per_stimulus, entropy):
          robots_per_stimulus: lista de enteros, conteo por estímulo.
          entropy:             entropía de Shannon en bits.
    """
    final_pos   = report[-1, :, :2]
    n_robots    = final_pos.shape[0]
    counts      = np.zeros(len(stimuli), dtype=int)
    no_assigned = 0

    for i in range(n_robots):
        dists   = [math.sqrt((final_pos[i, 0] - s["x"])**2 + (final_pos[i, 1] - s["y"])**2)
                   for s in stimuli]
        min_idx = int(np.argmin(dists))
        if dists[min_idx] <= threshold:
            counts[min_idx] += 1
        else:
            no_assigned += 1

    fractions = counts / max(n_robots, 1)
    probs     = fractions[fractions > 0]
    entropy   = float(-np.sum(probs * np.log2(probs))) if len(probs) > 0 else 0.0

    return counts.tolist(), entropy


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de permanencia en estímulos
# ══════════════════════════════════════════════════════════════════════════════

def dwell_count(
    report:  np.ndarray,
    stimuli: list,
) -> list:
    """
    Total de iteraciones-robot dentro del radio r_s de cada estímulo.

    Si 3 robots pasan 10 iteraciones dentro del estímulo 1, el valor es 30.
    Mide cuánto fue usado cada estímulo a lo largo de la simulación.

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Lista de enteros, uno por estímulo.
    """
    T, N, _ = report.shape
    counts   = [0] * len(stimuli)

    for t in range(T):
        for k, stim in enumerate(stimuli):
            dx = report[t, :, 0] - float(stim["x"])
            dy = report[t, :, 1] - float(stim["y"])
            r_s = float(stim.get("r", 1.0))
            counts[k] += int(np.sum(np.sqrt(dx**2 + dy**2) < r_s))

    return counts


def stimulus_occupancy(
    report:  np.ndarray,
    stimuli: list,
) -> list:
    """
    Fracción del tiempo en que cada estímulo tuvo al menos un robot dentro de r_s.

    Un valor de 0.92 significa que el 92% de las iteraciones el estímulo estuvo
    "ocupado" por al menos un robot.

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Lista de floats ∈ [0, 1], uno por estímulo.
    """
    T, N, _ = report.shape
    occupied = [0] * len(stimuli)

    for t in range(T):
        for k, stim in enumerate(stimuli):
            dx  = report[t, :, 0] - float(stim["x"])
            dy  = report[t, :, 1] - float(stim["y"])
            r_s = float(stim.get("r", 1.0))
            if np.any(np.sqrt(dx**2 + dy**2) < r_s):
                occupied[k] += 1

    return [o / max(T, 1) for o in occupied]


def first_arrival(
    report:  np.ndarray,
    stimuli: list,
) -> list:
    """
    Primera iteración en que un robot entró al radio r_s de cada estímulo.

    Diferente de convergence_time: convergence_time mide cuándo el porcentaje
    umbral del enjambre detecta el estímulo (entra a r_I + r_s). first_arrival
    mide cuándo el primer robot pisa físicamente el cuerpo del estímulo (entra a r_s).
    El estado inicial t=0 se excluye — se considera que el robot llegó al estímulo
    solo si se movió hacia él durante la simulación.

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Lista de enteros, uno por estímulo. T si no se alcanzó ninguno.
    """
    T, N, _ = report.shape
    arrivals = [T] * len(stimuli)

    for t in range(1, T):   # t=0 excluido: estado inicial, no movimiento
        for k, stim in enumerate(stimuli):
            if arrivals[k] < T:
                continue
            dx  = report[t, :, 0] - float(stim["x"])
            dy  = report[t, :, 1] - float(stim["y"])
            r_s = float(stim.get("r", 1.0))
            if np.any(np.sqrt(dx**2 + dy**2) < r_s):
                arrivals[k] = t

    return arrivals


def mean_robots_at_stimulus(
    report:  np.ndarray,
    stimuli: list,
) -> list:
    """
    Número medio de robots simultáneamente dentro del radio r_s de cada estímulo.

    Promediado a lo largo de toda la simulación. Responde a: ¿cuántos robots
    "vivieron" en cada estímulo en promedio?

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Lista de floats, uno por estímulo.
    """
    T, N, _ = report.shape
    means    = []

    for stim in stimuli:
        sx  = float(stim["x"])
        sy  = float(stim["y"])
        r_s = float(stim.get("r", 1.0))
        counts = np.zeros(T)
        for t in range(T):
            dx = report[t, :, 0] - sx
            dy = report[t, :, 1] - sy
            counts[t] = float(np.sum(np.sqrt(dx**2 + dy**2) < r_s))
        means.append(float(np.mean(counts)))

    return means


def transit_fraction(
    report:  np.ndarray,
    stimuli: list,
) -> float:
    """
    Fracción del tiempo en que los robots estuvieron fuera de todos los estímulos.

    Mide qué proporción de iteraciones-robot transcurrió sin que el robot estuviera
    dentro del radio r_s de ningún estímulo. Un valor alto indica que el enjambre
    pasó mucho tiempo en tránsito o exploración; uno bajo indica que los robots
    llegaron a los estímulos y permanecieron allí.

    Args:
        report:  Estado del enjambre, shape (T, N, ≥2).
        stimuli: Lista de dicts {'x', 'y', 'r'}.

    Returns:
        Fracción ∈ [0, 1].
    """
    T, N, _ = report.shape
    outside  = 0

    for t in range(T):
        for i in range(N):
            px = float(report[t, i, 0])
            py = float(report[t, i, 1])
            in_any = any(
                math.sqrt((px - float(s["x"]))**2 + (py - float(s["y"]))**2)
                < float(s.get("r", 1.0))
                for s in stimuli
            )
            if not in_any:
                outside += 1

    return outside / max(T * N, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de obstáculos
# ══════════════════════════════════════════════════════════════════════════════

def obstacle_interaction_rate(
    report:    np.ndarray,
    obstacles: list,
    r_rep:     float,
) -> float:
    """
    Fracción de iteraciones-robot con repulsión activa frente a algún obstáculo.

    Un robot "interactúa" con un obstáculo cuando entra en su zona de repulsión,
    es decir, cuando dist(robot, obstáculo) < r_rep + r_obstáculo. Mide qué tan
    perturbadores fueron los obstáculos para el comportamiento RAOI del enjambre.

    Args:
        report:    Estado del enjambre, shape (T, N, ≥2).
        obstacles: Lista de dicts {'x', 'y', 'r'} (m).
        r_rep:     Radio de repulsión efectivo del robot r_r + r_cuerpo (m).

    Returns:
        Fracción ∈ [0, 1]. 0 = ningún robot entró en zona de repulsión de obstáculos.
    """
    T, N, _ = report.shape
    count    = 0

    for t in range(T):
        for i in range(N):
            px, py = float(report[t, i, 0]), float(report[t, i, 1])
            for obs in obstacles:
                dist = math.sqrt((px - float(obs["x"]))**2 + (py - float(obs["y"]))**2)
                if dist < r_rep + float(obs["r"]):
                    count += 1
                    break

    return count / max(T * N, 1)


def detour_ratio(
    report_with_obstacles: np.ndarray,
    report_baseline:       np.ndarray,
) -> float:
    """
    Alargamiento de trayectoria causado por los obstáculos.

    Compara la longitud media de trayectoria entre una corrida con obstáculos
    y una de referencia sin obstáculos (misma semilla y configuración RAOI).
    Un ratio de 1.15 indica un 15% de recorrido adicional.

    Args:
        report_with_obstacles: Reporte con obstáculos, shape (T, N, ≥2).
        report_baseline:       Reporte sin obstáculos (misma semilla), shape (T, N, ≥2).

    Returns:
        Ratio ≥ 1.0. 1.0 = los obstáculos no alargaron el recorrido.
    """
    len_obs  = float(np.mean(_path_length(report_with_obstacles)))
    len_base = float(np.mean(_path_length(report_baseline)))
    if len_base < 1e-9:
        return 1.0
    return len_obs / len_base


# ══════════════════════════════════════════════════════════════════════════════
# Comparación entre configuraciones
# ══════════════════════════════════════════════════════════════════════════════

def adaptation_gain(ct_a: float, ct_b: float) -> float:
    """
    Ganancia relativa en convergence_time entre dos configuraciones.

    Positivo: la configuración A converge antes que B.
    Negativo: B converge antes que A.
    Útil para comparar w_I difuso vs. constante.

    Args:
        ct_a: convergence_time de la configuración A.
        ct_b: convergence_time de la configuración B (referencia).

    Returns:
        Ganancia relativa ∈ (-∞, 1].
    """
    if ct_b < 1e-9:
        return 0.0
    return float((ct_b - ct_a) / ct_b)


# ══════════════════════════════════════════════════════════════════════════════
# Función principal — calcula todo en una sola pasada
# ══════════════════════════════════════════════════════════════════════════════

def compute_all(
    report:                np.ndarray,
    stimuli:               list,
    i_r:                   float,
    obstacles:             Optional[list]       = None,
    report_baseline:       Optional[np.ndarray] = None,
    r_rep:                 float                = config.ROBOT_BODY_RADIUS,
) -> dict:
    """
    Calcula todas las métricas disponibles en una sola llamada.

    Las métricas de obstáculos solo se calculan si obstacles no es None.
    detour_ratio solo se calcula si además report_baseline no es None.

    Args:
        report:          Estado del enjambre, shape (T, N, ≥2).
        stimuli:         Lista de dicts {'x', 'y', 'r'} con los estímulos.
        i_r:             Radio sensorial del robot r_I (m).
        obstacles:       Lista de dicts {'x', 'y', 'r'} con obstáculos. None = sin obstáculos.
        report_baseline: Reporte de referencia sin obstáculos para detour_ratio.
        r_rep:           Radio de repulsión efectivo r_r + r_cuerpo (m).

    Returns:
        Dict con las siguientes claves:

        Convergencia:
          'convergence_time'               : int — iteración de detección global (rango r_I+r_s).
          'convergence_time_per_stimulus'  : list[int] — detección por estímulo.
          "physical_convergence_time"                   : int — iteración de detección global (rango r_s), 
          'physical_convergence_time_per_stimulus'      : list[int] — llegada física al cuerpo del estímulo (rango r_s).

        Cohesión y fragmentación:
          'cohesion_mean'                  : float (m).
          'cohesion_final'                 : float (m).
          'fragmentation_mean'             : float ∈ [0, 1].
          'fragmentation_final'            : float ∈ [0, 1].

        Distribución:
          'robots_per_stimulus'            : list[int].
          'distribution_entropy'           : float (bits).

        Permanencia:
          'dwell_count'                    : list[int] (iter-robot).
          'stimulus_occupancy'             : list[float] ∈ [0, 1].
          'first_arrival'                  : list[int] (iteración).
          'mean_robots_at_stimulus'        : list[float].
          'transit_fraction'               : float ∈ [0, 1].

        Localización por robot:
          'mean_localization_time'         : float (iter).
          'failure_rate'                   : float ∈ [0, 1].

        Costo y seguridad:
          'distance_traveled_mean'         : float (m).
          'collision_rate'                 : float ∈ [0, 1].

        Obstáculos (solo si obstacles no es None):
          'obstacle_interaction_rate'      : float ∈ [0, 1].
          'detour_ratio'                   : float ≥ 1.0 (solo si report_baseline no es None).
    """
    T, N, _ = report.shape

    # ── Convergencia ─────────────────────────────────────────────────────────
    # El radio efectivo de detección es r_I + r_s de cada estímulo.
    # Para la métrica global se usa el centroide de los estímulos con r_s promedio.
    r_s_mean = float(np.mean([float(s.get("r", 1.0)) for s in stimuli]))
    cx  = sum(s["x"] for s in stimuli) / len(stimuli)
    cy  = sum(s["y"] for s in stimuli) / len(stimuli)

    ct = convergence_time(report, [cx, cy], i_r + r_s_mean)

    # ── Cohesión y fragmentación ──────────────────────────────────────────────
    cohs = np.array([_cohesion(report[t, :, :2]) for t in range(T)])
    frag = fragmentation_index(report)

    # ── Distribución ─────────────────────────────────────────────────────────
    rps, entropy = distribution_entropy(report, stimuli)

    # ── Permanencia ──────────────────────────────────────────────────────────
    dc  = dwell_count(report, stimuli)
    occ = stimulus_occupancy(report, stimuli)
    fa  = first_arrival(report, stimuli)
    mra = mean_robots_at_stimulus(report, stimuli)
    tf  = transit_fraction(report, stimuli)

    loc = localization_stats(report, stimuli)

    out = {
        # Convergencia
        "convergence_time":              ct,
        "convergence_time_per_stimulus": convergence_time_per_stimulus(report, stimuli, i_r),
        "physical_convergence_time":     physical_convergence_time(report, stimuli),
        "physical_convergence_time_per_stimulus": physical_convergence_time_per_stimulus(report, stimuli),
        # Cohesión y fragmentación
        "cohesion_mean":                 float(np.mean(cohs)),
        "cohesion_final":                float(cohs[-1]),
        "fragmentation_mean":            float(np.mean(frag)),
        "fragmentation_final":           float(frag[-1]),
        # Distribución
        "robots_per_stimulus":           rps,
        "distribution_entropy":          entropy,
        # Permanencia
        "dwell_count":                   dc,
        "stimulus_occupancy":            occ,
        "first_arrival":                 fa,
        "mean_robots_at_stimulus":       mra,
        "transit_fraction":              tf,
        # Localización por robot
        "mean_localization_time":        loc["mean_localization_time"],
        "failure_rate":                  loc["failure_rate"],
        # Costo y seguridad
        "distance_traveled_mean":        distance_traveled_mean(report),
        "collision_rate":                collision_rate(report),
    }

    # ── Obstáculos ────────────────────────────────────────────────────────────
    if obstacles:
        out["obstacle_interaction_rate"] = obstacle_interaction_rate(
            report, obstacles, r_rep
        )
        if report_baseline is not None:
            out["detour_ratio"] = detour_ratio(report, report_baseline)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades para la simulación
# ══════════════════════════════════════════════════════════════════════════════

def snapshot_stats(positions: np.ndarray) -> dict:
    """
    Estadísticas de posición para un instante de tiempo único.

    Usada por el loop de simulación para los tres snapshots canónicos
    (t=0, t_medio, t_final).

    Args:
        positions: Posiciones de los robots, shape (N, 2).

    Returns:
        Dict con 'mean_x', 'mean_y', 'std_x', 'std_y', 'area'.
    """
    mean_x = float(np.mean(positions[:, 0]))
    mean_y = float(np.mean(positions[:, 1]))
    std_x  = math.sqrt(float(np.mean((positions[:, 0] - mean_x)**2)))
    std_y  = math.sqrt(float(np.mean((positions[:, 1] - mean_y)**2)))
    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "std_x":  std_x,
        "std_y":  std_y,
        "area":   math.pi * std_x * std_y,
    }

# ══════════════════════════════════════════════════════════════════════════════
# Métricas del peso difuso w_I (comunes a foraging y prey-predator)
# ══════════════════════════════════════════════════════════════════════════════

def influence_weight_stats(wi_report: np.ndarray) -> dict:
    """
    Resume el peso de influencia efectivamente aplicado durante la corrida.

    Solo cuentan las iteraciones-robot con influencia detectada; el resto del
    arreglo vale NaN. Con w_I fijo, la media coincide con RAOI_WEIGHTS['w_I']
    y la desviación es 0, lo que sirve como control de la condición OFF.

    Args:
        wi_report: Peso w_I aplicado por iteración y robot, shape (T, N).
                   NaN donde el robot no detectó ningún objetivo.

    Returns:
        Dict con:
          influence_weight_mean     — media de w_I sobre iteraciones-robot con influencia.
          influence_weight_std      — desviación estándar de w_I.
          influence_active_fraction — fracción de iteraciones-robot con influencia detectada.
    """
    valid = ~np.isnan(wi_report)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "influence_weight_mean":     float("nan"),
            "influence_weight_std":      float("nan"),
            "influence_active_fraction": 0.0,
        }
    values = wi_report[valid]
    return {
        "influence_weight_mean":     float(np.mean(values)),
        "influence_weight_std":      float(np.std(values)),
        "influence_active_fraction": n_valid / max(wi_report.size, 1),
    }


def influence_weight_mean_where(wi_report: np.ndarray, mask: np.ndarray) -> float:
    """
    Media de w_I aplicado en las iteraciones-robot que cumplen una condición.

    Sirve para comparar el peso entre fases de la tarea (por ejemplo, buscando
    contra cargando en foraging).

    Args:
        wi_report: Peso w_I aplicado, shape (T, N). NaN sin influencia.
        mask:      Condición booleana, shape (T, N).

    Returns:
        Media de w_I donde mask es True y hubo influencia. NaN si no hay datos.
    """
    values = wi_report[mask & ~np.isnan(wi_report)]
    return float(np.mean(values)) if values.size else float("nan")


def influence_weight_series(wi_report: np.ndarray) -> np.ndarray:
    """
    Media de w_I sobre los robots con influencia, iteración por iteración.

    Args:
        wi_report: Peso w_I aplicado, shape (T, N). NaN sin influencia.

    Returns:
        Array (T,) con la media por iteración; NaN donde ningún robot tuvo influencia.
    """
    valid  = ~np.isnan(wi_report)
    counts = np.sum(valid, axis=1)
    sums   = np.sum(np.where(valid, wi_report, 0.0), axis=1)
    out    = np.full(wi_report.shape[0], np.nan)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de FORAGING
# ══════════════════════════════════════════════════════════════════════════════

def foraging_metrics(
    report:            np.ndarray,
    collected_objects: np.ndarray,
    n_objects:         int,
    individuals:       int,
    iterations:        int,
    last_delivery_t:   int,
    delivered:         np.ndarray,
    wi_report:         np.ndarray,
    carrying_mask:     np.ndarray,
    delivered_series:  np.ndarray,
    obstacles:         Optional[list] = None,
    r_rep:             float = 0.0,
) -> dict:
    """
    Calcula las métricas de desempeño de la tarea de foraging.

    Núcleo común:
      completion_time         — iteración de la última entrega si se entregaron
                                todos los objetos; `iterations` si no.
      success_fraction        — fracción de objetos entregados.
      cohesion_mean           — distancia media al centroide durante la corrida (m).
      swarm_area_mean         — área elíptica media del enjambre (m²).
      mean_speed              — velocidad lineal media de todos los robots (m/s).

    Específicas de foraging:
      mean_transport_fraction — fracción de iteraciones-robot cargando un objeto.
      idle_fraction           — fracción de iteraciones sin ningún robot en
                                estado de influencia.
      load_balance_std        — desviación estándar de objetos recolectados por robot.
      objects_undelivered     — objetos no entregados al terminar.
      mean_search_time        — iteraciones medias de búsqueda por objeto recolectado.
      mean_delivery_time      — iteraciones medias de transporte por objeto recolectado.
      delivered               — número de objetos entregados.
      distance_traveled_mean  — distancia media recorrida por robot (m).
      collision_rate          — ver collision_rate().

    Peso difuso y obstáculos:
      influence_weight_mean, influence_weight_std, influence_active_fraction
                              — ver influence_weight_stats().
      influence_weight_mean_searching — w_I medio buscando objetos (sin carga).
      influence_weight_mean_carrying  — w_I medio regresando al nest con objeto.
      obstacle_interaction_rate — ver obstacle_interaction_rate(); 0 sin obstáculos.

    Series temporales (clave 'series', no van al CSV):
      delivered        — objetos entregados acumulados por iteración, shape (T,).
      total            — número total de objetos.
      influence_weight — w_I medio por iteración, shape (T,).

    Args:
        report:            Estado del enjambre, shape (T, N, 8).
        collected_objects: Array (N, 4): [iteraciones cargando, iteraciones
                           buscando, objetos recolectados, iteraciones totales].
        n_objects:         Número total de objetos.
        individuals:       Número de robots.
        iterations:        Iteraciones reales ejecutadas.
        last_delivery_t:   Iteración de la última entrega.
        delivered:         Array booleano (O,): True si el objeto fue entregado.
        wi_report:         Peso w_I aplicado, shape (T, N), NaN sin influencia.
        carrying_mask:     True si el robot decidía cargando un objeto, shape (T, N).
        delivered_series:  Objetos entregados acumulados, shape (T,).
        obstacles:         Lista de obstáculos {'x', 'y', 'r'} o None.
        r_rep:             Radio de repulsión efectivo del robot (m).

    Returns:
        Dict con las métricas descritas arriba.
    """
    n_delivered      = int(np.sum(delivered))
    completion_time  = int(last_delivery_t) if n_delivered == n_objects else int(iterations)
    success_fraction = n_delivered / max(n_objects, 1)

    cohs  = np.array([_cohesion(report[t, :, :2]) for t in range(iterations)])
    areas = np.array([_swarm_area(report[t, :, :2]) for t in range(iterations)])

    transport_fraction = float(np.sum(collected_objects[:, 0])) / max(iterations * individuals, 1)
    active_iters  = int(np.sum(np.any(report[:, :, 7] == 4, axis=1)))
    idle_fraction = 1.0 - active_iters / max(iterations, 1)

    robots_active = collected_objects[:, 2] > 0
    if np.any(robots_active):
        mean_search_time = float(np.mean(
            collected_objects[robots_active, 1] / collected_objects[robots_active, 2]))
        mean_delivery_time = float(np.mean(
            collected_objects[robots_active, 0] / collected_objects[robots_active, 2]))
    else:
        mean_search_time   = float(iterations)
        mean_delivery_time = float(iterations)

    result = {
        "completion_time":         completion_time,
        "success_fraction":        float(success_fraction),
        "cohesion_mean":           float(np.mean(cohs)),
        "swarm_area_mean":         float(np.mean(areas)),
        "mean_speed":              float(np.mean(report[:, :, 5])),
        "mean_transport_fraction": transport_fraction,
        "idle_fraction":           float(idle_fraction),
        "load_balance_std":        float(np.std(collected_objects[:, 2])),
        "objects_undelivered":     int(n_objects - n_delivered),
        "mean_search_time":        mean_search_time,
        "mean_delivery_time":      mean_delivery_time,
        "delivered":               n_delivered,
        "distance_traveled_mean":  distance_traveled_mean(report),
        "collision_rate":          collision_rate(report),
    }
    result.update(influence_weight_stats(wi_report))
    result["influence_weight_mean_searching"] = influence_weight_mean_where(wi_report, ~carrying_mask)
    result["influence_weight_mean_carrying"]  = influence_weight_mean_where(wi_report, carrying_mask)
    result["obstacle_interaction_rate"] = (
        obstacle_interaction_rate(report, obstacles, r_rep) if obstacles else 0.0
    )
    result["series"] = {
        "delivered":        np.asarray(delivered_series, dtype=int),
        "total":            int(n_objects),
        "influence_weight": influence_weight_series(wi_report),
    }
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Métricas de la tarea de PREY-PREDATOR
# ══════════════════════════════════════════════════════════════════════════════

def target_distribution_entropy(
    targets_report: np.ndarray,
    alive_report:   np.ndarray,
) -> float:
    """
    Entropía normalizada media del reparto de predadores entre presas vivas.

    En cada iteración con al menos dos presas vivas y al menos un predador
    persiguiendo, p_k es la fracción de predadores con objetivo que persiguen
    a la presa k. La entropía H = −Σ p_k log2 p_k se normaliza por
    log2(presas vivas), de modo que 1 indica reparto uniforme y 0 indica que
    todos los predadores persiguen a la misma presa. Es el análogo de
    distribution_entropy en la tarea de agregación.

    Args:
        targets_report: Índice de presa perseguida por cada predador,
                        shape (T, n_predators). -1 si no persigue.
        alive_report:   Estado vivo de cada presa, shape (T, n_preys).

    Returns:
        Entropía normalizada media ∈ [0, 1]. NaN si nunca hubo dos presas
        vivas con predadores persiguiendo (p. ej. con una sola presa).
    """
    values = []
    for t in range(targets_report.shape[0]):
        n_alive = int(np.sum(alive_report[t]))
        if n_alive < 2:
            continue
        tgt = targets_report[t][targets_report[t] >= 0]
        if tgt.size == 0:
            continue
        counts = np.bincount(tgt, minlength=alive_report.shape[1]).astype(float)
        p = counts[counts > 0] / tgt.size
        h = float(-np.sum(p * np.log2(p)))
        values.append(h / math.log2(n_alive))
    return float(np.mean(values)) if values else float("nan")


def prey_crowding_excess(
    targets_report: np.ndarray,
    coop_report:    np.ndarray,
    min_predators:  int = config.MIN_PREDATORS_FOR_CAPTURE,
) -> float:
    """
    Exceso medio de predadores alrededor de las presas perseguidas.

    En cada iteración, para cada presa viva perseguida por al menos un
    predador, se cuenta cuántos predadores hay en su radio de cooperación por
    encima de los min_predators que exige la captura. Ese exceso se promedia
    sobre todos los pares (iteración, presa perseguida). Mide predadores
    redundantes: robots que ya no aportan al cerco de esa presa y podrían
    perseguir otra.

    Args:
        targets_report: Presa perseguida por cada predador, shape (T, n_predators).
        coop_report:    Predadores en el radio de cooperación de cada presa
                        viva, shape (T, n_preys); NaN para presas capturadas.
        min_predators:  Predadores mínimos para capturar.

    Returns:
        Exceso medio (predadores) ≥ 0. NaN si ninguna presa fue perseguida.
    """
    values = []
    for t in range(targets_report.shape[0]):
        for p in np.unique(targets_report[t][targets_report[t] >= 0]):
            n = coop_report[t, p]
            if not np.isnan(n):
                values.append(max(0.0, float(n) - min_predators))
    return float(np.mean(values)) if values else float("nan")


def prey_predator_metrics(
    report:         np.ndarray,
    alive_report:   np.ndarray,
    targets_report: np.ndarray,
    n_predators:    int,
    n_preys:        int,
    capture_time:   np.ndarray,
    iterations:     int,
    wi_report:      np.ndarray,
    detected_report: np.ndarray,
    coop_report:    np.ndarray,
    coop_at_capture: np.ndarray,
    obstacles:      Optional[list] = None,
    r_rep:          float = 0.0,
) -> dict:
    """
    Calcula las métricas de desempeño de la tarea de prey-predator.

    Núcleo común (sobre los predadores):
      completion_time  — iteración de la última captura si se capturaron todas;
                         `iterations` si no.
      success_fraction — fracción de presas capturadas.
      cohesion_mean    — distancia media al centroide de los predadores (m).
      swarm_area_mean  — área elíptica media de los predadores (m²).
      mean_speed       — velocidad lineal media de todos los robots (m/s).

    Específicas de prey-predator:
      n_captured                   — presas capturadas.
      first_capture_time           — iteración de la primera captura
                                     (`iterations` si no hubo ninguna).
      mean_capture_time            — media de los tiempos de captura de las
                                     presas capturadas (`iterations` si ninguna).
      capture_time_std             — desviación estándar de los tiempos de captura.
      predator_engagement_fraction — fracción de iteraciones-predador en estado I.
      dispersion                   — √(σx² + σy²) de las posiciones de predadores.
      target_distribution_entropy  — ver target_distribution_entropy().
      prey_crowding_excess         — ver prey_crowding_excess().
      predators_at_capture         — predadores en el radio de cooperación
                                     en el momento de cada captura, promedio
                                     sobre las capturas (NaN sin capturas).
      distance_traveled_mean       — distancia media recorrida por predador (m).
      collision_rate               — contactos entre predadores, ver collision_rate().

    Peso difuso y obstáculos:
      influence_weight_mean, influence_weight_std, influence_active_fraction
                                   — sobre los predadores, ver influence_weight_stats().
      influence_weight_mean_single_prey — w_I medio con una sola presa detectada.
      influence_weight_mean_multi_prey  — w_I medio con dos o más presas detectadas.
      obstacle_interaction_rate    — sobre los predadores; 0 sin obstáculos.

    Series temporales (clave 'series', no van al CSV):
      captured         — presas capturadas acumuladas por iteración, shape (T,).
      total            — número total de presas.
      influence_weight — w_I medio de los predadores por iteración, shape (T,).

    Args:
        report:         Estado de todos los robots, shape (T, N, 8). Predadores
                        en [0, n_predators), presas en [n_predators, N).
        alive_report:   Estado vivo de cada presa, shape (T, n_preys).
        targets_report: Presa perseguida por cada predador, shape (T, n_predators).
        n_predators:    Número de predadores.
        n_preys:        Número de presas.
        capture_time:   Iteración de captura de cada presa, shape (n_preys,).
        iterations:     Iteraciones reales ejecutadas.
        wi_report:      Peso w_I de los predadores, shape (T, n_predators).
        detected_report: Presas vivas detectadas por cada predador, shape (T, n_predators).
        coop_report:    Predadores en el radio de cooperación de cada presa viva,
                        shape (T, n_preys); NaN para presas ya capturadas.
        coop_at_capture: Predadores en el radio de cooperación al capturar cada
                        presa, shape (n_preys,); NaN si no fue capturada.
        obstacles:      Lista de obstáculos {'x', 'y', 'r'} o None.
        r_rep:          Radio de repulsión efectivo de los predadores (m).

    Returns:
        Dict con las métricas descritas arriba.
    """
    pred_rep = report[:, :n_predators, :]
    pred_pos = pred_rep[:, :, :2]

    cohs  = np.array([_cohesion(pred_pos[t]) for t in range(iterations)])
    areas = np.array([_swarm_area(pred_pos[t]) for t in range(iterations)])

    n_captured = int(np.sum(~alive_report[-1])) if n_preys > 0 else 0
    completion_time = int(np.max(capture_time)) if n_captured == n_preys else int(iterations)
    captured_times  = capture_time[capture_time < iterations]

    engagement = float(np.sum(pred_rep[:, :, 7] == 4)) / max(iterations * n_predators, 1)
    dispersion = math.sqrt(float(np.var(pred_pos[:, :, 0])) + float(np.var(pred_pos[:, :, 1])))

    result = {
        "completion_time":              completion_time,
        "success_fraction":             n_captured / max(n_preys, 1),
        "cohesion_mean":                float(np.mean(cohs)),
        "swarm_area_mean":              float(np.mean(areas)),
        "mean_speed":                   float(np.mean(report[:, :, 5])),
        "n_captured":                   n_captured,
        "first_capture_time":           int(np.min(captured_times)) if captured_times.size else int(iterations),
        "mean_capture_time":            float(np.mean(captured_times)) if captured_times.size else float(iterations),
        "capture_time_std":             float(np.std(captured_times)) if captured_times.size > 1 else 0.0,
        "predator_engagement_fraction": engagement,
        "dispersion":                   dispersion,
        "target_distribution_entropy":  target_distribution_entropy(targets_report, alive_report),
        "prey_crowding_excess":         prey_crowding_excess(targets_report, coop_report),
        "predators_at_capture":         (float(np.nanmean(coop_at_capture))
                                         if np.any(~np.isnan(coop_at_capture)) else float("nan")),
        "distance_traveled_mean":       distance_traveled_mean(pred_rep),
        "collision_rate":               collision_rate(pred_rep),
    }
    result.update(influence_weight_stats(wi_report))
    result["influence_weight_mean_single_prey"] = influence_weight_mean_where(wi_report, detected_report == 1)
    result["influence_weight_mean_multi_prey"]  = influence_weight_mean_where(wi_report, detected_report >= 2)
    result["obstacle_interaction_rate"] = (
        obstacle_interaction_rate(pred_rep, obstacles, r_rep) if obstacles else 0.0
    )
    result["series"] = {
        "captured":         np.sum(~alive_report, axis=1).astype(int),
        "total":            int(n_preys),
        "influence_weight": influence_weight_series(wi_report),
    }
    return result
