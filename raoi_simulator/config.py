# -*- coding: utf-8 -*-
"""
Configuración global del simulador RAOI.

Todos los parámetros del modelo, del escenario y de la visualización
residen aquí. Ningún módulo debe contener valores literales —
siempre importar desde este archivo.

Autores: Erick Ordaz-Rivas <erick.ordazrv@uanl.edu.mx>
         FIME — Universidad Autónoma de Nuevo León
"""

import math

# ── Lógica difusa de w_I ──────────────────────────────────────────────────────

FUZZY_RULE_SET: str = "stimulus_count"
"""
Bases de reglas por defecto en foraging y prey-predator.

  "stimulus_count" — las dos bases de agregación, elegidas por el número
                     de estímulos detectados E3 (1 o ≥2).
  "task_adapted"   — foraging usa 'carrying' al regresar con objeto; prey-predator
            usa 'pursuit_crowded' con E1 = saturación de la presa objetivo
            cuando detecta ≥2 presas. En el resto de los casos se usan
            las bases de agregación.
Se puede sobrescribir por corrida con el argumento rule_set de run().
"""

# ── Reproducibilidad ──────────────────────────────────────────────────────────

SEED: int = 42
"""Semilla global. Cada réplica usa SEED + replica_index para independencia estadística."""

EXPERIMENT_REPLICAS: int = 60
"""Réplicas por condición en los diseños factoriales y las curvas de avance."""

# ── Simulación ────────────────────────────────────────────────────────────────

DT: float = 1.0
"""
Paso de tiempo en segundos.

Los voltajes del modelo dinámico están calibrados para DT=1.0 s.
Reducir DT sin recalibrar los voltajes produce desplazamientos
imperceptibles. Si se requiere un paso más fino, escalar los voltajes
proporcionalmente o recalibrar el modelo.
"""

RK4_SUBSTEPS: int = 10
"""
Subdivisiones internas del integrador RK4.

10 subdivisiones dan una integración precisa del modelo dinámico.
Reducir a 4–5 para mayor velocidad con menor precisión numérica.
"""

# ── Parámetros RAOI ───────────────────────────────────────────────────────────

RAOI_WEIGHTS: dict = {
    "w_r": 0.8,   # Peso de repulsión  (dominante)
    "w_o": 0.5,   # Peso de orientación
    "w_a": 0.3,   # Peso de atracción
    "w_I": 0.2,   # Peso de influencia fijo (sistema difuso apagado)
}
"""
Pesos de cada zona de percepción.

w_I = 0.2 es el peso de influencia fijo que se usa con el sistema difuso
apagado. Es el valor del modelo RAOI de referencia y sigue la escala de los
demás pesos (0.8 > 0.5 > 0.3 > 0.2): con el difuso apagado la influencia es
la componente más débil y la cohesión domina. Queda dentro del rango difuso
[0.10, 1.20]. La media medida del w_I difuso es de 0.48 a 0.74 según la
tarea y N, así que el difuso también aplica más influencia en promedio.

Con w_r=1.0 y el resto en 0 se reproduce la prioridad absoluta del paper 2018.
Con pesos intermedios se obtiene comportamiento combinado con inercia adaptativa:
la inercia del robot escala como (1 - max_weight), de modo que el robot con
w_r=0.8 gira más suavemente que con w_r=1.0.
"""

ROBOT_BODY_RADIUS: float = 0.075
"""Radio físico del robot (m)."""

ROBOT_COLLISIONS: bool = True
"""
Choque físico entre robots. Con True, después de integrar cada iteración se
separan los cuerpos que se traslapan (distancia entre centros menor que
2·ROBOT_BODY_RADIUS) moviéndolos a lo largo de la línea que une sus
centros, sin cambiar su orientación ni su velocidad. La repulsión RAOI sigue
siendo la que evita los choques; esta corrección solo impide que dos cuerpos
ocupen el mismo espacio. Con False los cuerpos pueden traslaparse.
"""

ROBOT_COLLISION_PASSES: int = 20
"""
Pasadas máximas de separación por iteración. Separar un par puede crear un
traslape con un tercer robot; varias pasadas resuelven los grupos compactos
(por ejemplo, un cerco de predadores alrededor de una presa). Se detiene en
cuanto no quedan traslapes, así que el costo extra es bajo.
"""

RAOI_RADII: dict = {
    "r_repulsion":   0.3,
    "r_orientation": 1.0,
    "r_attraction":  2.0,
}
"""
Radios de zona RAOI en metros, medidos desde el borde de la carrocería: en
tiempo de ejecución se suman a ROBOT_BODY_RADIUS. r_r = 0.3 m es cuatro
radios de cuerpo y supera los 0.15 m que avanza por iteración un robot en
repulsión. r_o y r_a guardan la proporción 1 : 2: cada robot se alinea con
sus vecinos cercanos y se acerca a los lejanos.
"""

# ── Sensores de luz (estímulos) y de objetos (cámara) ────────────────────────
#
# Modelo de percepción por intersección: cada robot tiene un sensor de luz de
# radio r_I (argumento i_r de run()) y cada estímulo es una fuente de luz que
# ilumina hasta un radio r_s. El robot percibe la fuente cuando ambos
# círculos se intersectan:
#     dist(robot, estímulo) ≤ r_I + r_s

FOV_STIMULUS_SENSOR: float = math.pi
"""
Campo de visión (rad) del sensor de luz: 180° frontal (±90° alrededor del
rumbo). Es un arreglo de fotosensores al frente del robot, el mismo campo
que las zonas de repulsión y atracción: el robot solo percibe una fuente de
luz que tiene delante. Aplica a los estímulos de agregación, al nest y a la
zona de objetos en foraging y a las presas.
"""

FOV_OBJECT_SENSOR: float = math.radians(120)
"""
Campo de visión (rad) del sensor de objetos (cámara frontal) en foraging.
Los objetos no emiten luz: se detectan solo dentro de este cono.
"""

SENSOR_ANGLE_NOISE_STD: float = 0.05
"""
Desviación estándar (rad, ≈2.9°) del ruido gaussiano en el ángulo percibido
hacia una fuente de luz u objeto. Equivale a la resolución angular de un
arreglo de fotosensores separados unos 10° entre sí.
"""

SENSOR_DISTANCE_NOISE_FRACTION: float = 0.03
"""
Ruido gaussiano de la distancia percibida, como fracción de la distancia
real: desviación estándar = 0.03 · d (3 cm a 1 m, 12 cm a 4 m). El sensor
de luz estima la distancia por la intensidad recibida, así que el error
crece con la distancia. La detección y la entrada E2 del sistema difuso usan
la distancia percibida, de modo que el borde de detección es difuso. Con
0.0 la distancia es exacta.
"""

RAOI_FOV: dict = {
    "fov_repulsion":   math.pi,        # ±90°  — frontal
    "fov_orientation": 2 * math.pi,    # 360°  — omnidireccional
    "fov_attraction":  math.pi,        # ±90°  — frontal
    "fov_influence":   FOV_STIMULUS_SENSOR,  # sensor de luz
}
"""
Campos de visión por zona (radianes).

math.pi  → 180° (semicírculo frontal).
2*math.pi → 360° (omnidireccional).
'fov_influence' es el campo del sensor de estímulos y se define en
FOV_STIMULUS_SENSOR.
"""

# ── Modelo dinámico — robot diferencial ──────────────────────────────────────

ROBOT_MASS: float       = 0.38      # Masa total (kg)
ROBOT_INERTIA: float    = 0.005     # Momento de inercia (kg·m²)
ROBOT_D: float          = 0.02      # Distancia centroide → eje de ruedas (m)
ROBOT_WHEEL_R: float    = 0.03      # Radio de rueda (m)
ROBOT_WHEEL_SEP: float  = 0.05      # Semiseparación entre ruedas (m)

MOTOR_Ts: float = 0.434             # Constante de tiempo del motor (s)
MOTOR_Ks: float = 2.745             # Ganancia de velocidad (rad / s·N·m)
MOTOR_Kl: float = 1460.2705         # Ganancia de corriente (rad / s·V)

VOLTAGE: dict = {
    "repulsion":   2.0,   # ~15 cm/s
    "orientation": 2.7,   # ~20 cm/s
    "attraction":  3.7,   # ~30 cm/s
}
"""
Voltajes de referencia por estado RAOI (V).

La influencia usa interpolación lineal entre V_repulsion y V_attraction
en función de la distancia normalizada a la fuente.
"""

# ── Límites físicos del robot ─────────────────────────────────────────────────

OMEGA_MAX: float    = 10.0   # Velocidad angular máxima (rad/s)
V_MAX_LINEAR: float = 0.5    # Velocidad lineal máxima (m/s)

# ── Controlador de giro proporcional ─────────────────────────────────────────

KP_TURN: float = 0.8
"""
Ganancia del controlador de voltaje diferencial.

v_diff = KP_TURN * theta_error  →  voltajes = [v_base + v_diff, v_base - v_diff]

KP_TURN = 0.0 → voltajes simétricos (sin giro activo)
KP_TURN = 0.5 → giro suave
KP_TURN = 2.0 → giro agresivo
"""

# ── Escenario ─────────────────────────────────────────────────────────────────

AREA_LIMITS: float = 10.0
"""
Lado del área cuadrada de simulación (m).
"""

# ── Zona de spawn ─────────────────────────────────────────────────────────────

SPAWN_FRACTION: float     = 0.22
"""Fraccion del area usada como zona de spawn para aggregation (lado del cuadrado SW)."""

AGGREGATION_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION
"""
Lado del cuadrado de spawn para aggregation (m).
Coincide exactamente con el cuadrado gris que se dibuja en la animacion.
Con AREA_LIMITS=10 y SPAWN_FRACTION=0.22: 2.2 m de lado.
"""
"""Fracción del lado del área usada como zona de spawn inicial."""

SPAWN_MIN_SEPARATION: float = 0.3
"""
Separación mínima entre robots en el spawn (m).

En tiempo de ejecución se eleva automáticamente a 2*r_repulsion si
este valor resulta menor, para evitar que los robots arranquen en
zona de repulsión mutua.
"""

SPAWN_MAX_ATTEMPTS: int = 10_000
"""Intentos máximos para ubicar un robot con la separación requerida."""

# ── Exploración libre ─────────────────────────────────────────────────────────

EXPLORE_FREE_ITERS: int   = 10
"""
Iteraciones consecutivas en estado libre antes de activar el random walk.

Durante las primeras EXPLORE_FREE_ITERS iteraciones sin vecinos el robot
mantiene su última dirección activa. Después de ese umbral, la dirección
acumula un giro gaussiano por iteración (EXPLORE_TURN_NOISE).
"""

EXPLORE_TURN_NOISE: float = 0.15
"""
Amplitud del giro gaussiano por iteración en estado de exploración activa (rad).

0.15 rad ≈ ±8.6° — exploración en arco suave.
Aumentar para cobertura más agresiva del área.
"""

DIREXP_RESET_NOISE: float = 0.1
"""
Perturbación gaussiana aplicada a dirExp al entrar en estado libre (rad).

Rompe la inercia de la última dirección activa sin redirigir bruscamente.
"""

# ── Métricas ──────────────────────────────────────────────────────────────────

LOCALIZATION_THRESHOLD: float = 0.4
"""
Fracción mínima del enjambre que debe estar dentro del radio de influencia
para considerar la tarea de localización completada.
"""

AREA_COVERAGE_MAX_FRACTION: float = 0.8
"""Cota superior del área ocupada como fracción del área total."""

# ── Visualización ─────────────────────────────────────────────────────────────

ROBOT_VISUAL_SCALE: float = 1.5
"""
Multiplicador del radio visual del robot en la animación Pygame.

1.5 es apropiado para 20 robots en un área de 10×10 m con pantalla de 800 px.
Aumentar para pocos robots, reducir para enjambres grandes.
"""

SHOW_ROBOT_IDS: bool  = True
"""Mostrar número de ID sobre cada robot en la animación."""

SHOW_ZONES: bool      = False
"""Mostrar radios de percepción RAOI alrededor de cada robot."""

SHOW_TRAIL: bool      = False
"""Mostrar rastro de trayectoria de los últimos TRAIL_LENGTH pasos."""

TRAIL_LENGTH: int     = 15
"""Número de pasos mostrados en el rastro de trayectoria."""

ANIMATION_INTERVAL: int = 100
"""
Milisegundos entre frames en la animación (FuncAnimation / Pygame).

100 ms = 10 fps (reproducción acelerada).
1000 ms = 1 fps = tiempo real (1 iteración ≡ 1 segundo físico simulado).
"""

SCREEN_SIZE: int       = 800
"""Tamaño de la ventana Pygame en píxeles (cuadrada)."""

VIDEO_SAVE_PATH: str   = "simulation.mp4"
"""
Ruta del archivo de video grabado con OpenCV.

Cambiar a None para desactivar la grabación.
Requiere ffmpeg instalado para el codec mp4v.
"""

FIGURE_SIZE: tuple     = (10, 10)
"""Tamaño de la figura Matplotlib para snapshots estáticos (pulgadas)."""

STATE_COLORS: dict = {
    0: "gray",    # Sin vecinos — exploración libre
    1: "red",     # Repulsión activa
    2: "blue",    # Atracción activa
    3: "green",   # Orientación activa
    4: "orange",  # Influencia activa
}
"""Colores Matplotlib por estado RAOI, usados en snapshots estáticos."""


# ══════════════════════════════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de FORAGING
# ══════════════════════════════════════════════════════════════════════════════
# Referencia:
#   Ordaz-Rivas et al. (2021). Autonomous foraging with a pack of robots
#   based on repulsion, attraction and influence. Autonomous Robots.

FORAGING_DEFAULT_INFLUENCE_RADIUS: float = 2.5
"""
Radio r_I (m) por defecto del sensor de luz en foraging, un cuarto del lado
del área. Es un solo sensor por robot: percibe el nest dentro de
r_I + FORAGING_NEST_STIMULUS_RADIUS y la zona de objetos dentro de
r_I + FORAGING_BOX_STIMULUS_RADIUS. Es el valor de i_r que run() usa
cuando no se especifica.
"""


FORAGING_DEFAULT_OBJECTS: int = 20
"""Número de objetos por defecto en la tarea de foraging."""

FORAGING_ITERS_PER_TRIP: int = 400
"""
Iteraciones estimadas por viaje completo de un robot (búsqueda + traslado + retorno).

Con área 10×10 m, velocidad ~0.3 m/s y DT=1.0 s, un viaje en condiciones
ideales toma ~150 iters. El valor 400 incluye un factor de seguridad ×2.5
para absorber tiempo de búsqueda y congestión entre robots.

El límite real se calcula en run() como:
  max_iter = max(FORAGING_MIN_ITER, ⌈n_objects / individuals⌉ × ITERS_PER_TRIP)
"""

FORAGING_MIN_ITER: int = 4000
"""
Piso mínimo de iteraciones para foraging, independientemente del cálculo dinámico.

Con 20 objetos y obstáculos 'medium', el enjambre tardó de 376 a más de
3000 iteraciones con w_I fijo y de 490 a 2071 con w_I difuso (N = 20 y
N = 50). 4000 deja margen para que completion_time no se sature en el
límite y la métrica conserve información.
"""

# ── Nest ──────────────────────────────────────────────────────────────────────

FORAGING_NEST_AREA_SIDE: float = 0.2 * AREA_LIMITS
"""
Lado del área cuadrada del nest (m).

Los robots depositan objetos en posiciones aleatorias dentro de este cuadrado,
evitando superposición en el punto exacto del nest.
"""

FORAGING_NEST_POSITION: list = [
    FORAGING_NEST_AREA_SIDE / 2,
    FORAGING_NEST_AREA_SIDE / 2,
]
"""Posición [x, y] del centro del nest (m). Esquina suroeste del área."""

FORAGING_NEST_STIMULUS_RADIUS: float = 1.5
"""
Radio r_s (m) de la fuente de luz del nest. Con el r_I por defecto el nest se
percibe a r_I + r_s = 4.0 m, menos de la mitad de los 9.2 m que lo separan
de la zona de objetos: un robot cargado que sale de la zona no ve el nest y
tiene que explorar antes de detectarlo. Con w_I difuso, la entrada E2 del
regreso se normaliza con ese mismo alcance.
"""

FORAGING_DEPOSIT_RADIUS: float = 0.4
"""
Radio de depósito efectivo (m).

Un robot deposita el objeto cuando su distancia al nest es ≤ este valor.
Debe ser mayor que el desplazamiento por iteración (~0.3 m/iter con DT=1.0).
"""

# ── Objectbox ─────────────────────────────────────────────────────────────────

FORAGING_BOX_CENTER: float = 0.75
"""
Centro normalizado del objectbox (fracción de AREA_LIMITS).

Con AREA_LIMITS=10: centro en (7.5, 7.5).
"""

FORAGING_BOX_LIMITS: float = 0.2
"""
Mitad del lado normalizado del objectbox.

Con BOX_CENTER=0.75 y BOX_LIMITS=0.2:
  objetos distribuidos en x ∈ [6.5, 8.5], y ∈ [6.5, 8.5].
"""

FORAGING_BOX_STIMULUS_RADIUS: float = 0.5
"""
Radio r_s (m) de la fuente de luz de la zona de objetos, la mitad del
semilado de la zona (1 m) y un tercio del r_s del nest: es una señal débil.
Con el r_I por defecto la zona se percibe a r_I + r_s = 3.0 m de su centro.
Un robot sin carga que la percibe se dirige a ella; dentro de ese alcance
busca objetos con la cámara.
"""

FORAGING_OBJECT_SENSOR_RADIUS: float = 1.0
"""
Radio r_d (m) del sensor de objetos (cámara), medido desde el borde de la
carrocería: un objeto se detecta a menos de ROBOT_BODY_RADIUS + r_d del
centro del robot, dentro del cono FOV_OBJECT_SENSOR. Los objetos no emiten
luz. Cuando la cámara ve varios objetos, su número es la entrada E3 del
sistema difuso.
"""

FORAGING_PICK_RADIUS: float = 0.4
"""
Radio de recolección efectivo (m).

Un robot recoge un objeto disponible cuando su distancia al objeto es ≤ este valor.
Debe ser mayor que el desplazamiento por iteración (~0.3 m/iter con DT=1.0)
para garantizar que el robot no pase por encima del objeto sin detectarlo.
"""

# ══════════════════════════════════════════════════════════════════════════════
# Parámetros exclusivos de la tarea de PREY-PREDATOR (paper 2021b)
# ══════════════════════════════════════════════════════════════════════════════
# Predadores: RAOI completo (R, O, A entre ellos; I apunta a la presa más
# cercana detectada, tratada como estímulo móvil con el modelo ri+rs).
# Presas: solo repulsión (huyen de predadores, paredes y otras presas);
# sin orientación, atracción ni influencia. Sin repulsión activa, exploran
# libremente con el mismo mecanismo de random-walk que el resto del simulador.
#
# Condición de captura — "sectores de escape": cada predador dentro del
# radio de cooperación bloquea un arco angular alrededor de la presa; cada
# pared cercana bloquea el arco que apunta hacia afuera del área. Si el hueco
# libre máximo entre los arcos bloqueados es menor al umbral, y hay al menos
# MIN_PREDATORS_FOR_CAPTURE predadores cooperando, la presa queda atrapada
# (cubre tanto "rodeada en el centro" como "arrinconada en una pared" con la
# misma fórmula).

PREY_STIMULUS_RADIUS: float = 0.5
"""
Radio r_s (m) de la fuente de luz que lleva cada presa, igual al de la zona
de objetos de foraging. La presa ilumina en todas direcciones y los predadores la
detectan cuando su sensor de luz (i_r, parámetro de run()) toca este radio:
    dist(predador, presa) ≤ i_r + PREY_STIMULUS_RADIUS
Con el r_I por defecto (3.0 m) el alcance es 3.5 m.
"""

PREY_REPULSION_RADIUS_RECOMMENDED: float = 0.6
"""
Valor recomendado (no forzado) para el radio adicional de repulsión de la
presa (prey_r_r en run()), mostrado como sugerencia en el prompt de consola.

Se recomienda que sea mayor que el r_r típico de los predadores para que la
presa empiece a huir desde más lejos que la distancia de colisión física
entre predadores. El valor final lo decide el usuario en cada corrida.
"""

COOPERATION_RADIUS_USES_ATTRACTION: bool = True
"""
Si True, el radio de cooperación para la detección de encierro (cuántos
predadores "cuentan" para bloquear un sector angular) reutiliza r_attraction
(a_r + ROBOT_BODY_RADIUS) — el mismo radio donde los predadores ya se
consideran agrupados. Evita introducir un parámetro arbitrario adicional.
"""

ENCIRCLEMENT_BLOCK_MODEL: str = "geometric"
"""
Modelo usado para el ancho angular que bloquea cada predador alrededor de
la presa. "geometric" calcula el ancho dinámicamente según la distancia
real: half_width = asin(r_repulsion_predator / distancia), igual que el
ángulo subtendido por un obstáculo circular. Un predador que toca a la
presa bloquea hasta 180°; uno lejano bloquea un arco angosto: el bloqueo
angular de un robot depende de cuán cerca está de la presa.
"""

WALL_BLOCK_ANGLE: float = math.radians(180)
"""
Ancho angular (rad) que bloquea una pared detectada cerca de la presa.
Centrado en la dirección que apunta hacia afuera del área (perpendicular
a la pared). Una pared bloquea efectivamente medio círculo de escape.
"""

ENCIRCLEMENT_GAP_THRESHOLD: float = math.radians(20)
"""
Hueco angular libre máximo (rad) por debajo del cual la presa se considera
sin ruta de escape. Si el espacio libre más grande entre todos los arcos
bloqueados (predadores + paredes) es menor a este umbral, la presa es
capturada en esa iteración. 20° exige un cerco cerrado: a 1.5 m de la
presa equivale a un hueco libre de ~0.5 m.
"""

MIN_PREDATORS_FOR_CAPTURE: int = 3
"""
Número mínimo de predadores dentro del radio de cooperación requerido para
que la captura sea válida. Evita que una presa arrinconada sin suficientes
predadores cerca se marque como capturada solo por geometría de pared.
La captura es un esfuerzo colectivo de varios robots, no de un par.
"""

PREY_SPEED_FACTOR: float = 1.15
"""
Factor multiplicativo aplicado a config.VOLTAGE para las presas. Además, la
presa huye (zona R activa) con su voltaje de atracción y no con el de
repulsión: 3.7 · 1.15 ≈ 4.3 V. Así es 15 % más rápida que el predador más
rápido (3.7 V, ≈30 cm/s) justo cuando escapa, y la captura exige un cerco
cooperativo, no una persecución. El resultado queda por debajo de
V_MAX_LINEAR (0.5 m/s).
"""


PREY_PREDATOR_ITERS_PER_CAPTURE: int = 600
"""
Iteraciones estimadas para que el enjambre de predadores capture una presa,
usado en el cálculo dinámico de max_iter:
    max_iter = max(PREY_PREDATOR_MIN_ITER, n_preys * ITERS_PER_CAPTURE)
"""

PREY_PREDATOR_MIN_ITER: int = 1500
"""Piso mínimo de iteraciones para prey-predator."""

PREY_PREDATOR_PRED_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION
"""
Lado (m) del cuadrado de spawn de los predadores, en la esquina suroeste
del área — mismo criterio que AGGREGATION_SPAWN_SIDE, igual que el resto
de las tareas del simulador.
"""

PREY_PREDATOR_PREY_SPAWN_SIDE: float = AREA_LIMITS * SPAWN_FRACTION * 0.6
"""
Lado (m) del cuadrado de spawn de las presas, centrado en el área
(área_limits/2, área_limits/2). Más pequeño que el de los predadores ya
que normalmente hay menos presas que predadores.
"""

PREY_PREDATOR_DEFAULT_PREDATORS: int = 20
"""Número de predadores por defecto."""

PREY_PREDATOR_DEFAULT_PREYS: int = 3
"""Número de presas por defecto."""

PREY_PREDATOR_DEFAULT_INFLUENCE_RADIUS: float = 3.0
"""Radio sensorial r_I de los predadores hacia las presas (m) por defecto."""

PREY_CROWDING_SATURATION: int = 6
"""
Número de predadores en el radio de cooperación de una presa a partir del
cual se considera saturada (E1 = 1) con rule_set="task_adapted". Equivale al doble
de MIN_PREDATORS_FOR_CAPTURE. E1 = min(conteo / saturación, 1).
"""

PREY_PREDATOR_MIN_START_DISTANCE: float = 4.0
"""
Distancia mínima (m) entre cada presa y todos los predadores al inicio. Es
mayor que el alcance de detección r_I + r_s = 3.5 m, así que ningún
predador detecta una presa en t = 0 y toda captura empieza con búsqueda. Si
el cuadrado central de las presas no admite esa distancia, la presa se
coloca en cualquier punto libre del área que la cumpla.
"""

OBSTACLES_BLOCK_ESCAPE: bool = True
"""
Si True, un obstáculo estático cercano a una presa bloquea un arco de
escape en la condición de captura, igual que una pared o un predador.
El ancho del arco es el ángulo subtendido por el obstáculo:
half_width = asin(r_obs / distancia). Solo se consideran obstáculos a menos
de r_repulsión_presa + r_obs del centro de la presa.
"""


# ══════════════════════════════════════════════════════════════════════════════
# Parámetros de la tarea de AGREGACIÓN multi-estímulo
# ══════════════════════════════════════════════════════════════════════════════

# ── Valores por defecto de simulación ────────────────────────────────────────

DEFAULT_ITERATIONS: int = 300
"""Número de pasos de tiempo por defecto."""

DEFAULT_INDIVIDUALS: int = 20
"""Número de robots por defecto."""

DEFAULT_INFLUENCE_RADIUS: float = 3.0
"""Radio r_I (m) por defecto del sensor de luz del robot."""

DEFAULT_STIMULUS_RADIUS: float = 1.0
"""
Radio r_s (m) por defecto de una fuente de luz. Una fuente con r_s grande se
percibe desde más lejos: el robot la detecta cuando su sensor de luz de
radio r_I intersecta el radio de la fuente, dist(robot, estímulo) ≤ r_I + r_s.
"""

# ── Escenarios de estímulos ───────────────────────────────────────────────────

STIMULI: list = [
    {"x": 7.5, "y": 7.5, "r": 1.25},
]
"""Estímulo por defecto: una fuente en el cuadrante superior derecho del área."""

STIMULI_SCENARIOS: dict = {
    1: [
        {"x": 7.5, "y": 7.5, "r": 1.25},
    ],
    2: [
        {"x": 3.0, "y": 7.5, "r": 1.25},
        {"x": 7.5, "y": 3.0, "r": 1.25},
    ],
    3: [
        {"x": 2.5, "y": 7.5, "r": 1.25},
        {"x": 7.5, "y": 7.5, "r": 1.25},
        {"x": 7.5, "y": 2.5, "r": 1.25},
    ],
    4: [
        {"x": 2.5, "y": 7.5, "r": 1.25},
        {"x": 7.5, "y": 7.5, "r": 1.25},
        {"x": 2.5, "y": 2.5, "r": 1.25},
        {"x": 7.5, "y": 2.5, "r": 1.25},
    ],
}
"""
Escenarios predefinidos de estímulos, indexados por número de fuentes (1–4).

Cada estímulo se define por su posición (x, y) y su radio de intensidad (r).
Las posiciones están distribuidas para maximizar la separación entre fuentes
dentro del área de 10×10 m.
"""

# ── Escenarios de obstáculos ──────────────────────────────────────────────────

OBSTACLES_SCENARIOS: dict = {
    "none": [],
    "low": [
        {"x": 5.0, "y": 5.0, "r": 0.4},
        {"x": 3.0, "y": 7.0, "r": 0.3},
    ],
    "medium": [
        {"x": 5.0, "y": 5.0, "r": 0.4},
        {"x": 3.0, "y": 7.0, "r": 0.3},
        {"x": 7.0, "y": 3.0, "r": 0.4},
        {"x": 4.0, "y": 3.5, "r": 0.3},
    ],
    "high": [
        {"x": 5.0, "y": 5.0, "r": 0.4},
        {"x": 3.0, "y": 7.0, "r": 0.3},
        {"x": 7.0, "y": 3.0, "r": 0.4},
        {"x": 4.0, "y": 3.5, "r": 0.3},
        {"x": 6.5, "y": 6.5, "r": 0.35},
        {"x": 2.5, "y": 4.5, "r": 0.3},
    ],
}
"""
Escenarios predefinidos de obstáculos, indexados por densidad.

  'none'   — sin obstáculos.
  'low'    — 2 obstáculos.
  'medium' — 4 obstáculos.
  'high'   — 6 obstáculos.

Cada obstáculo se define por su centro (x, y) y radio físico (r) en metros.
"""

# ── Umbrales de métricas ──────────────────────────────────────────────────────

FRAGMENTATION_DISTANCE: float = 3.0
"""
Distancia mínima entre dos robots para considerarlos en subgrupos separados (m).

Equivale aproximadamente a 1.5 veces el radio de atracción por defecto,
garantizando que dos robots a esta distancia no pueden atraerse mutuamente.
"""

STIMULUS_ASSIGNMENT_THRESHOLD: float = 1.5
"""
Radio de asignación: un robot se considera convergido a un estímulo
si su distancia final al mismo es menor que este valor (m).
"""