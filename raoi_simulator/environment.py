# -*- coding: utf-8 -*-
"""
Entorno de simulación: detección de paredes y obstáculos y gestión del escenario.

Las paredes se tratan como fuentes de repulsión virtual — sus puntos más
cercanos se añaden a la misma lista que los vecinos repulsivos del robot,
lo que garantiza consistencia con el modelo RAOI sin lógica especial.

Para añadir elementos al entorno (obstáculos estáticos, zonas objetivo,
fuentes de influencia múltiples): agregar funciones aquí. La simulación
principal solo necesita llamar estas funciones y pasar los resultados
al módulo behavior.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import math
import random
from typing import Optional

import numpy as np

from . import config
from .behavior import wrap_angle


def detect_walls(
    pos: np.ndarray,
    repulsion_radius: float,
    area_limits: float,
) -> list:
    """
    Detecta las paredes del área dentro del radio de repulsión.

    Devuelve los puntos más cercanos de cada pared detectada como posiciones
    virtuales, idénticas en formato a las posiciones de robots vecinos. Esto
    permite que behavior.repulsion_vector() trate paredes y robots de la misma
    forma, sin código de caso especial.

    Paredes consideradas: sur (y=0), norte (y=L), oeste (x=0), este (x=L).
    En una esquina pueden detectarse hasta 2 paredes simultáneamente.

    Args:
        pos:              Posición [x, y] del robot (m).
        repulsion_radius: Radio de repulsión efectivo (m).
        area_limits:      Lado del área cuadrada (m).

    Returns:
        Lista de posiciones virtuales [[x, y], ...] de paredes detectadas.
        Vacía si ninguna pared está dentro del radio.
    """
    wall_points = []
    x, y = float(pos[0]), float(pos[1])

    if y < repulsion_radius:                    # pared sur
        wall_points.append([x, 0.0])
    if y > area_limits - repulsion_radius:      # pared norte
        wall_points.append([x, area_limits])
    if x < repulsion_radius:                    # pared oeste
        wall_points.append([0.0, y])
    if x > area_limits - repulsion_radius:      # pared este
        wall_points.append([area_limits, y])

    return wall_points


def resolve_obstacle_collision(
    c_i:        np.ndarray,
    c_prev:     np.ndarray,
    obstacles:  list,
    area_limits: float,
) -> np.ndarray:
    """
    Corrige la posición de un robot que penetró un obstáculo circular.

    Se llama después de cada paso de integración. Si la nueva posición
    queda dentro del cuerpo de algún obstáculo, empuja al robot hasta
    el borde del obstáculo en la dirección radial de escape y refleja
    su orientación para que no vuelva a avanzar hacia el interior.

    Args:
        c_i:         Estado propuesto por integrate_robot, shape (6,).
        c_prev:      Estado anterior al paso de integración, shape (6,).
        obstacles:   Lista de dicts {'x', 'y', 'r'} en metros.
        area_limits: Lado del área cuadrada (m).

    Returns:
        Estado corregido, shape (6,). Igual a c_i si no hubo penetración.
    """
    c_out  = c_i.copy()
    rx, ry = float(c_out[0]), float(c_out[1])

    for obs in obstacles:
        ox, oy, orad = float(obs["x"]), float(obs["y"]), float(obs["r"])
        body     = float(config.ROBOT_BODY_RADIUS)
        dx, dy   = rx - ox, ry - oy
        dist     = math.sqrt(dx**2 + dy**2)
        min_dist = orad + body

        if dist >= min_dist:
            continue

        # Dirección de escape: radial hacia fuera del obstáculo
        if dist < 1e-9:
            angle  = random.uniform(0.0, 2 * math.pi)
            nx, ny = math.cos(angle), math.sin(angle)
        else:
            nx, ny = dx / dist, dy / dist

        # Sacar el robot al borde del obstáculo
        c_out[0] = ox + (min_dist + 0.005) * nx
        c_out[1] = oy + (min_dist + 0.005) * ny

        # Reflejar orientación si apunta hacia el interior del obstáculo
        vx = math.cos(c_out[3])
        vy = math.sin(c_out[3])
        if vx * nx + vy * ny < 0:
            vx -= 2 * (vx * nx + vy * ny) * nx
            vy -= 2 * (vx * nx + vy * ny) * ny
            norm     = max(math.sqrt(vx**2 + vy**2), 1e-9)
            c_out[3] = wrap_angle(
                math.atan2(vy / norm, vx / norm)
                + np.random.normal(0.0, 0.15)
            )

        rx, ry = float(c_out[0]), float(c_out[1])

    return c_out


def resolve_robot_collisions(
    C:           np.ndarray,
    body_radius: float,
    area_limits: float,
    movable:     Optional[np.ndarray] = None,
    obstacles:   Optional[list] = None,
    passes:      Optional[int] = None,
) -> int:
    """
    Separa los cuerpos de robots que se traslapan (choque físico).

    Para cada par con distancia entre centros menor que 2·body_radius, los
    robots se alejan a lo largo de la línea que une sus centros hasta quedar
    en contacto. Si ambos pueden moverse, cada uno recorre la mitad; si solo
    uno puede (por ejemplo, una presa capturada está fija), ese recorre todo.
    No cambia orientación ni velocidad: la dirección la sigue decidiendo RAOI.
    Después de cada pasada los robots se mantienen dentro del área y fuera
    de los obstáculos.

    Modifica C en sitio.

    Args:
        C:           Estado de todos los robots, shape (N, ≥2); usa x, y.
        body_radius: Radio físico del robot (m).
        area_limits: Lado del área cuadrada (m).
        movable:     Máscara booleana (N,) de robots que pueden moverse.
                     None → todos.
        obstacles:   Lista de dicts {'x', 'y', 'r'} o None.
        passes:      Pasadas máximas de separación. None → config.ROBOT_COLLISION_PASSES.

    Returns:
        Número de traslapes encontrados en la primera pasada.
    """
    n = C.shape[0]
    if n < 2:
        return 0
    movable  = np.ones(n, dtype=bool) if movable is None else movable
    passes   = config.ROBOT_COLLISION_PASSES if passes is None else passes
    contact  = 2.0 * body_radius
    first    = 0
    for k in range(passes):
        pos   = C[:, :2]
        diff  = pos[:, None, :] - pos[None, :, :]
        dist  = np.linalg.norm(diff, axis=-1)
        ii, jj = np.nonzero(np.triu(dist < contact, k=1))
        if k == 0:
            first = int(ii.size)
        if ii.size == 0:
            break
        for i, j in zip(ii, jj):
            if not (movable[i] or movable[j]):
                continue
            dx, dy = C[i, 0] - C[j, 0], C[i, 1] - C[j, 1]
            d = math.hypot(dx, dy)
            if d < 1e-9:
                # Centros coincidentes: dirección determinista según el par.
                ang = (i * 2.399963 + j) % (2 * math.pi)
                nx, ny = math.cos(ang), math.sin(ang)
            else:
                nx, ny = dx / d, dy / d
            push = contact - d + 1e-4
            if push <= 0:
                continue
            if movable[i] and movable[j]:
                si = sj = 0.5 * push
            elif movable[i]:
                si, sj = push, 0.0
            else:
                si, sj = 0.0, push
            C[i, 0] += si * nx
            C[i, 1] += si * ny
            C[j, 0] -= sj * nx
            C[j, 1] -= sj * ny
        # Mantener dentro del área y fuera de obstáculos.
        C[movable, 0] = np.clip(C[movable, 0], body_radius, area_limits - body_radius)
        C[movable, 1] = np.clip(C[movable, 1], body_radius, area_limits - body_radius)
        for obs in obstacles or []:
            ox, oy = float(obs["x"]), float(obs["y"])
            r_min  = float(obs["r"]) + body_radius
            for i in np.flatnonzero(movable):
                dx, dy = C[i, 0] - ox, C[i, 1] - oy
                d = math.hypot(dx, dy)
                if d < r_min:
                    nx, ny = (dx / d, dy / d) if d > 1e-9 else (1.0, 0.0)
                    C[i, 0] = ox + (r_min + 0.005) * nx
                    C[i, 1] = oy + (r_min + 0.005) * ny
    return first


def detect_obstacles(
    pos:              np.ndarray,
    obstacles:        list,
    repulsion_radius: float,
) -> list:
    """
    Devuelve los puntos de superficie de los obstáculos dentro del radio
    de repulsión del robot.

    El punto devuelto por cada obstáculo es el punto más cercano sobre
    su borde. El formato es idéntico al de detect_walls(), de modo que
    behavior.repulsion_vector() los trata sin distinción.

    Args:
        pos:              Posición [x, y] del robot (m).
        obstacles:        Lista de dicts {'x', 'y', 'r'} (m).
        repulsion_radius: Radio de repulsión del robot (m).

    Returns:
        Lista de posiciones virtuales [[x, y], ...].
    """
    points = []
    rx, ry = float(pos[0]), float(pos[1])

    for obs in obstacles:
        ox, oy, orad = float(obs["x"]), float(obs["y"]), float(obs["r"])
        dx, dy = rx - ox, ry - oy
        dist   = math.sqrt(dx**2 + dy**2)

        if dist >= repulsion_radius + orad:
            continue

        if dist < 1e-9:
            angle = random.uniform(0.0, 2 * math.pi)
            points.append([ox + orad * math.cos(angle), oy + orad * math.sin(angle)])
        else:
            points.append([ox + orad * dx / dist, oy + orad * dy / dist])

    return points


def clear_of_obstacles(
    x:         float,
    y:         float,
    obstacles: list,
    margin:    float,
) -> bool:
    """
    Indica si un punto queda fuera de todos los obstáculos con un margen dado.

    Se usa para colocar robots, presas y objetos al inicio de la corrida sin
    que queden dentro (o pegados) a un obstáculo.

    Args:
        x, y:      Coordenadas del punto (m).
        obstacles: Lista de dicts {'x', 'y', 'r'} (m).
        margin:    Distancia libre mínima al borde del obstáculo (m).

    Returns:
        True si dist(punto, centro) ≥ r_obs + margin para todo obstáculo.
    """
    for obs in obstacles:
        if math.hypot(x - float(obs["x"]), y - float(obs["y"])) < float(obs["r"]) + margin:
            return False
    return True
