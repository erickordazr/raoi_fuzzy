# -*- coding: utf-8 -*-
"""
Sistema difuso para el peso de influencia w_I.

Calcula w_I por robot y por iteración a partir de tres variables locales:

  E1 — density   : vecinos detectados en las zonas R, O y A divididos entre
                   DENSITY_SATURATION y saturados en 1 (densidad local).
  E2 — distance  : distancia al estímulo más cercano normalizada por el
                   rango efectivo de detección (r_I + r_s del estímulo).
  E3 — n_stimuli : número de estímulos detectados dentro del rango efectivo.
                   Cuando E3 = 0 el sistema difuso no se activa.

La salida w_I ∈ [W_I_MIN, W_I_MAX] pondera la componente de influencia I
en combined_direction(). Los centroides de salida están en 0, 0.5 y 1, así
que los dos límites se alcanzan exactamente: W_I_MIN cuando solo se activan
reglas 'bajo' y W_I_MAX cuando solo se activan reglas 'alto'.

Lógica central:
  - Pocos vecinos + estímulo único cercano  → w_I alto  (señal clara, sin grupo).
  - Muchos vecinos + estímulo detectado     → w_I bajo  (el grupo orienta al robot).
  - Varios estímulos + pocos vecinos        → w_I alto  (decisión reactiva al más cercano).
  - Varios estímulos + muchos vecinos       → w_I bajo  (grupo absorbe la ambigüedad).

Implementa inferencia Mamdani con α-corte mínimo y defuzzificación por
centroide ponderado. Sin dependencias externas.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

from typing import Optional

import numpy as np

# ── Rango de salida ───────────────────────────────────────────────────────────

W_I_MIN: float = 0.10
"""
Límite inferior de w_I. Frente a w_o + w_a = 0.8 (config.RAOI_WEIGHTS), la
influencia aporta 0.1 / (0.1 + 0.8) ≈ 11 % del rumbo: con mucho grupo y la
fuente lejos, la cohesión decide, pero la influencia no desaparece y el
robot no pierde la fuente de luz que ya detectó.
"""

W_I_MAX: float = 1.20
"""
Límite superior de w_I. Es 1.5 veces w_o + w_a = 0.8, así que la influencia
aporta 1.2 / (1.2 + 0.8) = 60 % del rumbo: con activación alta decide la
dirección aunque el grupo esté alineado en otra. La repulsión no compite con
w_I porque, por la prioridad de zonas, se aplica sola.
"""

DENSITY_SATURATION: int = 20
"""
Número de vecinos (zonas R, O y A sumadas) a partir del cual E1 = 1.
E1 = min(vecinos / DENSITY_SATURATION, 1) cuenta vecinos reales alrededor
del robot, con un denominador que no depende del tamaño N del enjambre. Con
el enjambre base (N = 20) coincide con N − 1, el máximo posible de vecinos;
con N = 50 un robot rodeado de 20 o más vecinos satura E1 en lugar de que
su densidad se diluya entre 49. Vecinos medidos (percentil 50 / 90): 9–12 /
16–18 con N = 20 y 12–17 / 28–35 con N = 50 en las dos tareas.
"""


# ── Funciones de membresía ────────────────────────────────────────────────────

def _trimf(x: float, a: float, b: float, c: float) -> float:
    """
    Función de membresía triangular.

    Vale 1.0 en el vértice b y 0.0 fuera del soporte [a, c].

    Args:
        x: Valor de entrada.
        a: Pie izquierdo.
        b: Vértice (membresía máxima).
        c: Pie derecho.

    Returns:
        Grado de membresía en [0, 1].
    """
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / max(b - a, 1e-9)
    return (c - x) / max(c - b, 1e-9)


def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """
    Función de membresía trapezoidal.

    Vale 1.0 en el núcleo [b, c] y 0.0 fuera del soporte [a, d].

    Args:
        x: Valor de entrada.
        a, b, c, d: Parámetros del trapecio (a ≤ b ≤ c ≤ d).

    Returns:
        Grado de membresía en [0, 1].
    """
    # Con a == b (hombro izquierdo) o c == d (hombro derecho) el núcleo llega
    # hasta el borde: x = a o x = d valen 1, no 0.
    if x < b:
        return 0.0 if x <= a else (x - a) / (b - a)
    if x <= c:
        return 1.0
    return 0.0 if x >= d else (d - x) / (d - c)


# ── Fuzzificación ─────────────────────────────────────────────────────────────

def _fuzzify_density(density: float) -> dict:
    """
    Fuzzifica la densidad local de vecinos en tres conjuntos lingüísticos.

    Los umbrales son fijos sobre [0, 1]. compute_density() satura en
    DENSITY_SATURATION vecinos, así que la escala no depende del tamaño del enjambre.

    Partición de Ruspini con quiebres en 0.25, 0.50 y 0.75: en cada punto los
    grados suman 1 y a lo más dos conjuntos están activos. Con
    DENSITY_SATURATION = 20, 'pocos' es pleno hasta 5 vecinos, 'normal' es
    pleno en 10 y 'muchos' es pleno desde 15.

    Conjuntos:
      'pocos'  — robot con poca cohesión grupal, explorador o aislado.
      'normal' — densidad típica dentro del enjambre.
      'muchos' — robot completamente integrado en el grupo.

    Args:
        density: Densidad normalizada ∈ [0, 1].

    Returns:
        Dict con grados de membresía para 'pocos', 'normal' y 'muchos'.
    """
    return {
        "pocos":  _trapmf(density, 0.0,  0.0,  0.25, 0.50),
        "normal": _trimf(density,  0.25, 0.50, 0.75),
        "muchos": _trapmf(density, 0.50, 0.75, 1.0,  1.0),
    }


def _fuzzify_distance(distance: float) -> dict:
    """
    Fuzzifica la distancia normalizada al estímulo en tres conjuntos.

    La distancia se normaliza respecto al rango efectivo de detección
    r_I + r_s, donde r_s es el radio del estímulo más cercano.
    Así, distance = 0 significa que el robot está sobre el estímulo y
    distance = 1 significa que acaba de detectarlo en el límite del rango.
    Misma partición de Ruspini que la densidad (quiebres en 0.25, 0.50 y
    0.75): 'cerca' es el primer cuarto del alcance y 'lejos' el último.

    Conjuntos:
      'cerca' — señal intensa, robot próximo al estímulo.
      'medio' — señal moderada, distancia intermedia.
      'lejos' — señal débil, robot en el límite de detección.

    Args:
        distance: Distancia normalizada ∈ [0, 1].

    Returns:
        Dict con grados de membresía para 'cerca', 'medio' y 'lejos'.
    """
    return {
        "cerca": _trapmf(distance, 0.0,  0.0,  0.25, 0.50),
        "medio": _trimf(distance,  0.25, 0.50, 0.75),
        "lejos": _trapmf(distance, 0.50, 0.75, 1.0,  1.0),
    }


# ── Bases de reglas ───────────────────────────────────────────────────────────
#
# E3 = uno (un solo estímulo detectado) — 9 reglas
#
#                density → pocos   normal   muchos
# distance ↓
#   cerca              alto     alto    medio
#   medio              alto    medio     bajo
#   lejos             medio     bajo     bajo
#
# Lectura: con un estímulo claro, la distancia domina sobre la densidad.
# Cerca siempre da w_I alto salvo enjambre muy denso (el grupo ya lo lleva).
# Lejos siempre da w_I bajo salvo robot aislado (necesita cualquier guía).

_RULES_ONE: list[tuple[str, str, str]] = [
    ("pocos",  "cerca", "alto"),
    ("normal", "cerca", "alto"),
    ("muchos", "cerca", "medio"),
    ("pocos",  "medio", "alto"),
    ("normal", "medio", "medio"),
    ("muchos", "medio", "bajo"),
    ("pocos",  "lejos", "medio"),
    ("normal", "lejos", "bajo"),
    ("muchos", "lejos", "bajo"),
]

#
# E3 = varios (≥2 estímulos detectados) — 9 reglas
#
#                density → pocos   normal   muchos
# distance ↓
#   cerca              alto    medio     bajo
#   medio             medio   medio      bajo
#   lejos             medio    bajo      bajo
#
# Lectura: la ambigüedad reduce la confianza en la señal.
# Robot aislado + varios estímulos → decisión reactiva al más cercano (w_I alto).
# Robot con vecinos + ambigüedad → el grupo absorbe la incertidumbre (w_I bajo).

_RULES_SEVERAL: list[tuple[str, str, str]] = [
    ("pocos",  "cerca", "alto"),
    ("normal", "cerca", "medio"),
    ("muchos", "cerca", "bajo"),
    ("pocos",  "medio", "medio"),
    ("normal", "medio", "medio"),
    ("muchos", "medio", "bajo"),
    ("pocos",  "lejos", "medio"),
    ("normal", "lejos", "bajo"),
    ("muchos", "lejos", "bajo"),
]

#
# Bases específicas por tarea (rule_set="task_adapted")
#
# Foraging, regreso al nest con objeto — 9 reglas
#
#                density → pocos   normal   muchos
# distance ↓
#   cerca              alto     alto     alto
#   medio              alto     alto    medio
#   lejos              alto    medio    medio
#
# Lectura: con carga, el objetivo es único y conocido; la densidad no debe
# frenar al robot. w_I solo baja a medio lejos del nest o en grupos densos.

_RULES_CARRYING: list[tuple[str, str, str]] = [
    ("pocos",  "cerca", "alto"),
    ("normal", "cerca", "alto"),
    ("muchos", "cerca", "alto"),
    ("pocos",  "medio", "alto"),
    ("normal", "medio", "alto"),
    ("muchos", "medio", "medio"),
    ("pocos",  "lejos", "alto"),
    ("normal", "lejos", "medio"),
    ("muchos", "lejos", "medio"),
]

#
# Prey-predator, varias presas detectadas — 9 reglas
# Aquí E1 no es la densidad general sino la saturación de la presa objetivo:
# predadores que el robot percibe y que ya están en el radio de cooperación
# de la posición percibida de esa presa (ver prey_predator.run).
#
#             saturación → pocos   normal   muchos
# distance ↓
#   cerca              alto     alto     bajo
#   medio              alto    medio     bajo
#   lejos             medio     bajo     bajo
#
# Lectura: una presa poco atendida atrae con fuerza; una presa ya rodeada
# baja w_I y deja que la cohesión y la orientación lleven al robot.

_RULES_PURSUIT_CROWDED: list[tuple[str, str, str]] = [
    ("pocos",  "cerca", "alto"),
    ("normal", "cerca", "alto"),
    ("muchos", "cerca", "bajo"),
    ("pocos",  "medio", "alto"),
    ("normal", "medio", "medio"),
    ("muchos", "medio", "bajo"),
    ("pocos",  "lejos", "medio"),
    ("normal", "lejos", "bajo"),
    ("muchos", "lejos", "bajo"),
]

RULE_BASES: dict = {
    "one":             _RULES_ONE,
    "several":         _RULES_SEVERAL,
    "carrying":        _RULES_CARRYING,
    "pursuit_crowded": _RULES_PURSUIT_CROWDED,
}
"""
Bases de reglas disponibles por nombre.

'one' y 'several' son las de agregación (selección por E3). 'carrying' y
'pursuit_crowded' son las específicas de foraging y prey-predator.
"""

# Centroides de los conjuntos de salida para defuzzificación por centroide ponderado.
# Los valores están normalizados en [0, 1]; se desnormalizan al rango [W_I_MIN, W_I_MAX].
_OUTPUT_CENTROIDS: dict = {
    "bajo":  0.0,
    "medio": 0.5,
    "alto":  1.0,
}


# ── Inferencia y defuzzificación ──────────────────────────────────────────────

def _infer(
    mu_den:  dict,
    mu_dis:  dict,
    rules:   list,
) -> float:
    """
    Aplica inferencia Mamdani y defuzzifica por centroide ponderado.

    Args:
        mu_den: Grados de membresía de densidad.
        mu_dis: Grados de membresía de distancia.
        rules:  Lista de tuplas (density_set, distance_set, output_set).

    Returns:
        Valor desnormalizado de w_I en [W_I_MIN, W_I_MAX].
    """
    weights: dict = {"bajo": 0.0, "medio": 0.0, "alto": 0.0}

    for den_set, dis_set, out_set in rules:
        alpha = min(mu_den[den_set], mu_dis[dis_set])
        if alpha > 1e-9:
            weights[out_set] += alpha

    numerator   = sum(weights[s] * _OUTPUT_CENTROIDS[s] for s in weights)
    denominator = sum(weights[s] for s in weights)

    wi_norm = 0.0 if denominator < 1e-9 else numerator / denominator
    return float(W_I_MIN + wi_norm * (W_I_MAX - W_I_MIN))


def compute_wi(
    density:   float,
    distance:  float,
    n_stimuli: int,
    rule_base: Optional[str] = None,
) -> float:
    """
    Calcula el peso de influencia w_I dado el contexto local del robot.

    Selecciona la base de reglas según el número de estímulos detectados
    y aplica inferencia Mamdani con defuzzificación por centroide ponderado.
    Si n_stimuli == 0 el sistema difuso no debe activarse — el caller
    es responsable de no llamar esta función en ese caso.

    Args:
        density:   Densidad local de vecinos ∈ [0, 1].
                   Calculada como min(n_vecinos / DENSITY_SATURATION, 1)
                   — ver compute_density().
        distance:  Distancia normalizada al estímulo más cercano ∈ [0, 1].
                   Calculada como dist / (r_I + r_s) — ver compute_distance_norm().
        n_stimuli: Número de estímulos detectados dentro del rango efectivo.
                   1 → base de reglas para estímulo único.
                   ≥2 → base de reglas para ambigüedad múltiple.
        rule_base: Nombre de una base de RULE_BASES. None → se elige por
                   n_stimuli ('one' si es 1, 'several' si es ≥2).

    Returns:
        w_I en [W_I_MIN, W_I_MAX].
    """
    density  = float(np.clip(density,  0.0, 1.0))
    distance = float(np.clip(distance, 0.0, 1.0))

    mu_den = _fuzzify_density(density)
    mu_dis = _fuzzify_distance(distance)

    if rule_base is not None:
        rules = RULE_BASES[rule_base]
    else:
        rules = _RULES_ONE if n_stimuli == 1 else _RULES_SEVERAL
    return _infer(mu_den, mu_dis, rules)


# ── Utilidades de normalización ───────────────────────────────────────────────

def compute_density(n_neighbors: int, saturation: int = DENSITY_SATURATION) -> float:
    """
    Normaliza el número de vecinos detectados como densidad local.

    Divide entre un número fijo de vecinos (saturation) y satura en 1. Como
    las zonas R, O y A tienen radio fijo, el número de vecinos que caben en
    ellas no crece con N; normalizar por N − 1 haría que el mismo entorno
    local diera E1 menor en enjambres grandes.

    Args:
        n_neighbors: Vecinos detectados en las zonas R, O y A sumadas.
        saturation:  Vecinos a partir de los cuales E1 = 1.

    Returns:
        Densidad local normalizada en [0, 1].
    """
    return float(np.clip(n_neighbors / max(saturation, 1), 0.0, 1.0))


def compute_distance_norm(dist_real: float, r_I: float, r_s: float) -> float:
    """
    Normaliza la distancia al estímulo respecto al rango efectivo de detección.

    El rango efectivo es r_I + r_s: el robot detecta el estímulo cuando
    su zona sensorial r_I intersecta el radio del estímulo r_s. A esa
    distancia la señal es mínima (distance_norm = 1.0). Conforme el robot
    se acerca, la señal se intensifica (distance_norm → 0.0).

    Args:
        dist_real: Distancia euclidiana al centro del estímulo (m).
        r_I:       Radio de detección del robot (m).
        r_s:       Radio del estímulo — indica su intensidad (m).

    Returns:
        Distancia normalizada en [0, 1].
    """
    effective_range = max(r_I + r_s, 1e-9)
    return float(np.clip(dist_real / effective_range, 0.0, 1.0))
