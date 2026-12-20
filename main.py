# -*- coding: utf-8 -*-
"""
Simulador de enjambre de robots con modelo RAOI y peso de influencia difuso.

Ejecutar con:
    python main.py

Tareas disponibles: agregación multi-estímulo, foraging y prey-predator.
Las tres comparten el sistema difuso de w_I (fuzzy_influence.py) y los
obstáculos estáticos.

Autores:
    Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
    FIME — Universidad Autónoma de Nuevo León

    Dominik Alejandro Galvan Vazquez <dominik.galvanv@uanl.edu.mx>
    FIME — Universidad Autónoma de Nuevo León
"""

from raoi_simulator import aggregation, foraging, prey_predator


def _ask_int(prompt: str) -> int:
    """Pide un entero por consola hasta que sea válido."""
    while True:
        try:
            return int(input(prompt))
        except ValueError:
            print("Ingresa un número entero.")


def main() -> None:
    """Menú interactivo del simulador RAOI."""
    print("""
    ╔══════════════════════════════════════════════════╗
    ║         RAOI Swarm Simulator — w_I difuso        ║
    ╠══════════════════════════════════════════════════╣
    ║   Tarea:                                         ║
    ║   1. Agregación multi-estímulo                   ║
    ║   2. Foraging                                    ║
    ║   3. Prey-predator                               ║
    ║   4. Salir                                       ║
    ╚══════════════════════════════════════════════════╝
    """)
    tasks = {1: aggregation, 2: foraging, 3: prey_predator}
    task = _ask_int("Tarea: ")
    if task not in tasks:
        return
    module = tasks[task]

    print("\n    1. Simulación individual\n    2. Corrida estadística (réplicas)")
    mode = _ask_int("Modo: ")
    if mode == 1:
        module.single_run()
    elif mode == 2:
        module.statistical_run(_ask_int("Número de réplicas: "))


if __name__ == "__main__":
    main()
