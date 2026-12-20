# RAOI Swarm Simulator

Simulador de enjambre de robots basado en el modelo **RAOI** (Repulsión, Atracción, Orientación, Influencia). Implementa tres tareas: **agregación multi-estímulo**, **foraging** y **prey-predator** (ver [Foraging y prey-predator](#foraging-y-prey-predator)). La agregación tiene tres capacidades configurables de forma independiente, que las otras dos tareas reutilizan:

- **Múltiples estímulos de influencia.** El enjambre puede responder a N fuentes simultáneas. Cada robot detecta un estímulo cuando su sensor de luz de radio `r_I` intersecta el radio `r_s` de la fuente de luz — `dist(robot, estímulo) ≤ r_I + r_s` — y selecciona localmente la fuente más cercana sin comunicación con el resto del grupo.
- **Peso de influencia adaptativo (w_I difuso).** Cada robot calcula su propio `w_I` en cada iteración usando un sistema difuso Mamdani con tres entradas locales: densidad de vecinos, distancia normalizada al estímulo más cercano, y número de estímulos detectados.
- **Obstáculos estáticos.** Cilindros bloqueantes integrados en la cadena de repulsión RAOI como fuentes de fuerza virtual, con corrección de posición post-integración.

---

## Estructura del proyecto

```
raoi_simulator/
├── config.py           Parámetros base del modelo RAOI y escenarios de agregación
├── behavior.py         Reglas RAOI y composición vectorial
├── dynamics.py         Modelo cinemático diferencial + integrador RK4 vectorizado
├── environment.py      Detección de paredes y obstáculos
├── fuzzy_influence.py  Sistema difuso Mamdani para w_I adaptativo
├── metrics.py          Métricas de desempeño de las tres tareas
├── plots.py            Figuras de análisis estadístico (8 figuras)
├── aggregation.py      Tarea de agregación multi-estímulo
├── foraging.py         Tarea de foraging con w_I difuso y obstáculos
├── prey_predator.py    Tarea de prey-predator con w_I difuso en predadores
├── experiments.py      Diseños factoriales (CSV + Excel por corrida, en paralelo) y curvas de avance
├── export.py           Exportación a Excel (.xlsx): runs, summary, medians y meta
├── analysis.py         Análisis pareado OFF/ON y entre bases de reglas (Wilcoxon, r)
├── visualization.py    Renderizado Pygame y video OpenCV
└── __init__.py

main.py                 Punto de entrada interactivo (elige tarea y modo)
tests/                  Pruebas de humo e invariantes (pytest)
docs/METRICAS.md        Glosario de métricas e interpretación
requirements.txt
```

---

## Instalación

```bash
pip install -r requirements.txt
```

O como paquete (permite `import raoi_simulator` desde cualquier carpeta; `[dev]` agrega pytest):

```bash
pip install -e ".[dev]"
```

`pygame` y OpenCV solo se cargan cuando se anima una simulación, así que las corridas sin animación (experimentos, servidores sin pantalla) no los necesitan en ejecución.

---

## Uso rápido

### Modo interactivo

```bash
python main.py
```

Guía al usuario paso a paso: parámetros RAOI → estímulos → fuzzy → obstáculos → animación → guardado.

### Desde código — corrida individual

```python
from raoi_simulator.aggregation import run

report, data, metrics = run(
    iterations=300, individuals=20,
    r_r=0.3, o_r=1.0, a_r=2.0, i_r=3.0,
    stimuli=[{"x": 3.0, "y": 7.5, "r": 1.0},
             {"x": 7.5, "y": 3.0, "r": 1.5}],
    obstacles=[{"x": 5.0, "y": 5.0, "r": 0.4}],
    use_fuzzy=True,
    seed=42,
)
```

### Desde código — corrida estadística

```python
from raoi_simulator.aggregation import statistical_run

results = statistical_run(replicas=30)
# Las 8 gráficas, el CSV, el .npy y el .xlsx se guardan en results/<n>/ (figuras en results/<n>/figures/)
```

### Regenerar gráficas desde un .npy guardado

```python
# Con reportes completos (figuras 2, 3, 8 incluidas)
from raoi_simulator.plots import generate_all
generate_all(results, all_reports, output_dir="figures")

# Sin reportes (solo métricas escalares — figuras 1, 4, 5, 6, 7)
import numpy as np
results = np.load("results/<n>/stat_YYYYMMDD_HHMMSS.npy", allow_pickle=True).item()
generate_all(results, reports=[], output_dir="figures")

# O desde línea de comandos
python -m raoi_simulator.plots results/<n>/stat_YYYYMMDD_HHMMSS.npy figures/
```

---

## Foraging y prey-predator

Ambas tareas usan el mismo sistema difuso de la agregación (`fuzzy_influence.compute_wi`, mismas funciones de membresía y las dos bases de reglas de 9 reglas). Solo cambia de dónde salen las tres entradas. Con `use_fuzzy=False`, w_I es constante: `config.RAOI_WEIGHTS["w_I"]` = 0.6. Queda entre w_r = 0.8 y w_o = 0.5 (0.8 > 0.6 > 0.5 > 0.3) y aporta 0.6 / (0.6 + 0.8) ≈ 43 % del rumbo, dentro del rango difuso [0.10, 1.20]. Para ver cuánta influencia aplica el difuso en promedio frente a este control, compara `influence_weight_mean` entre OFF y ON.

| Entrada | Foraging | Prey-predator (solo predadores) |
|---|---|---|
| E1 densidad | min(vecinos en R, O y A / `DENSITY_SATURATION`, 1) | min(predadores vecinos en R, O y A / `DENSITY_SATURATION`, 1) |
| E2 distancia | distancia percibida / alcance del sensor que detecta (r_I + r_s, o cámara) | distancia percibida / (i_r + `PREY_STIMULUS_RADIUS`) |
| E3 conteo | objetos que ve la cámara; 1 si el objetivo es la zona de objetos o el nest | presas vivas detectadas |

**Bases de reglas (`rule_set`).** Con `rule_set="stimulus_count"` (valor de `config.FUZZY_RULE_SET`) se usan las dos bases de agregación, elegidas por E3. Con `rule_set="task_adapted"` se activan dos bases específicas (`fuzzy_influence.RULE_BASES`):

- Foraging, regreso al nest con objeto: base `carrying`. w_I es alto aunque haya densidad y solo baja a medio lejos del nest o en grupos densos. La búsqueda sigue con las bases de agregación.
- Prey-predator con ≥ 2 presas detectadas: base `pursuit_crowded`. E1 pasa a ser la saturación de la presa objetivo, es decir, los predadores que el robot percibe en sus zonas R, O y A y que están dentro del radio de cooperación de la posición percibida de esa presa, divididos entre `PREY_CROWDING_SATURATION`. Una presa ya rodeada baja w_I y una poco atendida lo sube.

El diseño factorial por defecto ya compara las dos bases.

**Objetivo de influencia en foraging.** El robot tiene un solo sensor de luz de radio `i_r` y una cámara frontal de radio `obj_r` (r_d, desde la carrocería). Sin objeto sigue al objeto disponible más cercano que ve la cámara; si no ve ninguno y detecta la luz de la zona de objetos (`i_r + FORAGING_BOX_STIMULUS_RADIUS`), va a su centro; si tampoco, explora con RAOI. Con objeto va al nest si detecta su luz (`i_r + FORAGING_NEST_STIMULUS_RADIUS`). La percepción es local: un robot no conoce objetos fuera de su cámara.

**Prey-predator.** Las presas solo usan repulsión y no tienen lógica difusa. Huyen con su voltaje de atracción escalado por `PREY_SPEED_FACTOR` (≈4.3 V), así que al escapar son 15 % más rápidas que el predador más rápido y la captura exige un cerco cooperativo. La captura se evalúa con sectores de escape (predadores en el radio de cooperación, paredes y, con `OBSTACLES_BLOCK_ESCAPE`, obstáculos). Las presas inician al menos `PREY_PREDATOR_MIN_START_DISTANCE` lejos de todos los predadores para evitar capturas inmediatas cuando N crece.

**Choque físico entre robots.** Con `config.ROBOT_COLLISIONS = True` (por defecto), al final de cada iteración se separan los cuerpos que se traslapan, moviéndolos a lo largo de la línea entre sus centros sin tocar su orientación ni su velocidad. La repulsión RAOI sigue decidiendo el movimiento; la corrección solo impide que dos robots ocupen el mismo espacio. Aplica en las tres tareas; en presa-depredador las presas capturadas quedan fijas.

**Obstáculos.** En las dos tareas los obstáculos entran a la lista de repulsión y se corrige la posición tras la integración, igual que en agregación (`environment.detect_obstacles`, `environment.resolve_obstacle_collision`). Robots, presas y objetos se colocan fuera de ellos.

### Uso desde código

```python
from raoi_simulator import config, foraging, prey_predator

report, objects_report, m = foraging.run(
    n_objects=20, individuals=20, r_r=0.3, o_r=1.0, a_r=2.0, i_r=2.5,
    nest_r_s=1.5, box_r_s=0.5,
    obstacles=config.OBSTACLES_SCENARIOS["medium"], use_fuzzy=True, seed=42,
)

report, alive_report, m = prey_predator.run(
    n_predators=20, n_preys=3, r_r=0.3, o_r=1.0, a_r=2.0, i_r=3.0, prey_r_r=0.6,
    prey_r_s=0.5, obstacles=[], use_fuzzy=True, seed=42,
)
```

`report` conserva la forma `(T, N, 8)` con la columna 7 = estado RAOI. En prey-predator los predadores ocupan los índices `[0, n_predators)`.

### Diseño factorial

```bash
python -m raoi_simulator.experiments foraging 60 --jobs 4
python -m raoi_simulator.experiments prey_predator 60 --jobs 4
```

Por defecto se corre el diseño del paper (`experiments.DEFAULT_FACTORS`), con tres modos de w_I: fijo 0.6, difuso `stimulus_count` y difuso `task_adapted`.

- Foraging: modo de w_I × `individuals` {20, 50} × obstáculos {none, medium} = 12 condiciones.
- Prey-predator: modo de w_I × `n_predators` {20, 50} × obstáculos {none, medium} × `n_preys` {1, 3} = 24 condiciones.

Con `--rules stimulus_count` (o `task_adapted`) se usa una sola base y quedan 2 modos.

Se guarda un CSV con una fila por corrida (condición, réplica, semilla, parámetros y métricas) en `results/experiments/`, y junto a él un Excel con el mismo nombre (ver [Exportación a Excel](#exportación-a-excel)). Cada corrida se guarda en `<nombre>.partial.csv` apenas termina, así que una interrupción no pierde el avance. Para continuar sin repetir lo hecho, repite el mismo comando con `--resume`:

```bash
python -m raoi_simulator.experiments foraging 60 --jobs 4 \
    --resume results/experiments/foraging_factorial_<fecha>.partial.csv
```

Debe ser el mismo diseño (mismos factores, réplicas y `--rules`); si no, avisa y no mezcla resultados. Al terminar se escriben el CSV y el Excel finales y se borra el parcial. Los factores y parámetros fijos se cambian con `run_factorial(task, replicas, factors=..., base=...)`. Las condiciones con w_I fijo se corren una sola vez, porque ahí la base de reglas no interviene.

### Flujo de experimentos

```bash
# 1. Diseño factorial (w_I fijo vs difuso, y bases de reglas)
python -m raoi_simulator.experiments foraging 60 --jobs 4

# 2. Análisis pareado: tablas con mediana [IQR], Wilcoxon-Holm y r, y diagramas de caja
python -m raoi_simulator.analysis results/experiments/foraging_factorial_<fecha>.csv

# 3. Curvas de avance de la tarea y de w_I en el tiempo (configuración base)
python -m raoi_simulator.experiments foraging 60 --jobs 4 --progress
```

Una corrida de foraging con 50 robots tarda unos 40 s y una de presa-depredador unos 2 s, así que conviene usar `--jobs` con todos los núcleos.

### Métricas

El glosario completo de métricas de las tres tareas y del peso difuso, con definición, rango e interpretación, está en [docs/METRICAS.md](docs/METRICAS.md).

### Pruebas

```bash
python -m pytest tests -q
```

Hay un workflow de GitHub Actions (`.github/workflows/tests.yml`) que corre las pruebas en Python 3.10, 3.11 y 3.12.

---

## Parámetros de simulación

| Parámetro | Tipo | Descripción |
|---|---|---|
| `iterations` | int | Número de pasos de tiempo |
| `individuals` | int | Número de robots |
| `r_r` | float (m) | Radio de repulsión (se suma al radio del cuerpo del robot) |
| `o_r` | float (m) | Radio de orientación |
| `a_r` | float (m) | Radio de atracción |
| `i_r` | float (m) | Radio r_I del sensor de luz del robot |
| `stimuli` | list | Lista de `{"x", "y", "r"}` — posición y radio r_s de la fuente de luz |
| `obstacles` | list | Lista de `{"x", "y", "r"}` — posición y radio físico |
| `use_fuzzy` | bool | Activar w_I adaptativo (True) o usar w_I constante (False) |
| `seed` | int | Semilla aleatoria para reproducibilidad |

---

## Detección de estímulos

El modelo es el mismo en las tres tareas. Cada robot tiene un sensor de luz de radio `r_I` (argumento `i_r`) y cada estímulo es una fuente de luz de radio `r_s`. El robot percibe el estímulo cuando ambos círculos se intersectan:

```
dist(robot, estímulo) ≤ r_I + r_s
```

Los dos radios los elige el usuario, en el menú de `main.py` o como argumentos de `run()` (y en `experiments.BASE_PARAMS` para los diseños factoriales). Si no se indican, se usan los valores de `config.py`:

| Tarea | r_I, sensor de luz del robot | r_s, fuente de luz |
|---|---|---|
| Agregación | `i_r` (por defecto `DEFAULT_INFLUENCE_RADIUS` = 3.0 m) | clave `"r"` de cada estímulo (1.25 m en los escenarios predefinidos; en el menú se pregunta) |
| Foraging | `i_r` (por defecto `FORAGING_DEFAULT_INFLUENCE_RADIUS` = 2.5 m) | `nest_r_s` (1.5 m) y `box_r_s` (0.5 m), nest y zona de objetos |
| Presa-depredador | `i_r` de los predadores (por defecto 3.0 m) | `prey_r_s` (por defecto `PREY_STIMULUS_RADIUS` = 0.5 m) |

| Parámetro de config | Valor | Qué controla |
|---|---|---|
| `FOV_STIMULUS_SENSOR` | π (180°) | Campo frontal del sensor de luz: el robot solo percibe fuentes que tiene delante |
| `SENSOR_DISTANCE_NOISE_FRACTION` | 0.03 | Ruido en la distancia percibida, desviación estándar 3 % de la distancia: el borde de detección es difuso |
| `SENSOR_ANGLE_NOISE_STD` | 0.05 rad | Ruido en el ángulo percibido |
| `FOV_OBJECT_SENSOR` | 120° | Cono de la cámara de objetos (foraging); los objetos no emiten luz |
| `FORAGING_OBJECT_SENSOR_RADIUS` | 1.0 m | Alcance r_d de la cámara, desde la carrocería |

La señal percibida es proporcional a la proximidad: mínima en el límite del rango (`dist = r_I + r_s`), máxima cuando el robot está sobre el centro del estímulo (`dist = 0`). La distancia percibida normalizada `dist / (r_I + r_s)` es la entrada E2 del sistema difuso. Mientras haya repulsión activa el robot no percibe estímulos (excepto los predadores, que siguen percibiendo a la presa para cerrar el cerco).

---

## Sistema difuso

`fuzzy_influence.compute_wi(density, distance, n_stimuli)` → `w_I ∈ [W_I_MIN, W_I_MAX] = [0.10, 1.20]`

### Entradas

| Variable | Símbolo | Definición | Rango | Conjuntos lingüísticos |
|---|---|---|---|---|
| Densidad local de vecinos | E1 | min((n_r + n_o + n_a) / `DENSITY_SATURATION`, 1), con `DENSITY_SATURATION` = 20 vecinos (= N − 1 del enjambre base); no depende del tamaño del enjambre | [0, 1] | pocos · normal · muchos |
| Distancia al estímulo (norm.) | E2 | distancia percibida / (r_I + r_s) | [0, 1] | cerca · medio · lejos |
| Número de estímulos detectados | E3 | estímulos dentro de r_I + r_s | entero | selecciona base de reglas |

### Salida

`w_I ∈ [0.10, 1.20]` — pesa la componente de influencia en la composición vectorial RAOI. Los conjuntos de salida bajo, medio y alto tienen centroides 0, 0.5 y 1 en la escala normalizada, y w_I = W_I_MIN + w_norm · (W_I_MAX − W_I_MIN). Por eso los dos límites se alcanzan exactamente: 0.10 cuando solo se activan reglas "bajo" y 1.20 cuando solo se activan reglas "alto". La salida no necesita recorte.

- `W_I_MIN` = 0.10: frente a `w_o + w_a` = 0.5 + 0.3 = 0.8, la influencia aporta 0.1 / 0.9 ≈ 11 % del rumbo. Con mucho grupo y la fuente lejos decide la cohesión, pero la influencia no desaparece y el robot no pierde la fuente que ya detectó.
- `W_I_MAX` = 1.20 = 1.5 · (`w_o + w_a`): la influencia aporta 1.2 / 2.0 = 60 % del rumbo y decide la dirección aunque el grupo esté alineado en otra. La repulsión no compite con w_I porque se aplica sola.

### Base de reglas — E3 = 1 (un solo estímulo)

| density \ distance | cerca | medio | lejos |
|---|---|---|---|
| pocos | **alto** | **alto** | medio |
| normal | **alto** | medio | bajo |
| muchos | medio | bajo | bajo |

### Base de reglas — E3 ≥ 2 (varios estímulos)

| density \ distance | cerca | medio | lejos |
|---|---|---|---|
| pocos | **alto** | medio | medio |
| normal | medio | medio | bajo |
| muchos | bajo | bajo | bajo |

Con señal ambigua (varios estímulos), la densidad domina: muchos vecinos siempre producen `w_I` bajo porque el grupo absorbe la incertidumbre.

---

## Métricas

`metrics.compute_all(report, stimuli, i_r, obstacles, r_rep)` devuelve las métricas de agregación. Sus definiciones e interpretación están en [docs/METRICAS.md](docs/METRICAS.md).

---

## Exportación a Excel

Las corridas estadísticas y los diseños factoriales guardan, junto al CSV, un `.xlsx` con el mismo nombre (`raoi_simulator/export.py`):

| Origen | Ruta del Excel |
|---|---|
| Agregación, `statistical_run()` | `results/<n>/stat_<fecha>.xlsx` (`<n>` es la carpeta numerada del experimento) |
| Foraging, `statistical_run()` | `results/foraging/foraging_<fecha>.xlsx` |
| Prey-predator, `statistical_run()` | `results/prey_predator/prey_predator_<fecha>.xlsx` |
| Diseño factorial | `results/experiments/<tarea>_factorial_<fecha>.xlsx` |

Hojas del archivo:

| Hoja | Contenido |
|---|---|
| `runs` | Una fila por corrida: condición, réplica, semilla, parámetros y métricas. Incluye la columna `w_I_mode` (`fixed` / `fuzzy`). |
| `summary` | Formato largo, una fila por condición × métrica: `n_valid`, `n_runs`, mediana, Q1, Q3, media y desviación estándar. |
| `medians` | Formato ancho: una fila por condición y una columna por métrica, con la mediana. |
| `meta` | Reproducibilidad: fecha, número de corridas, semilla base, `w_I_fijo`, `W_I_MIN`, `W_I_MAX`, `DENSITY_SATURATION`, `FUZZY_RULE_SET`, commit de git, versiones de Python, NumPy y pandas, y los parámetros del experimento. |

En agregación, las métricas por estímulo se abren en columnas `<métrica>_s1`, `<métrica>_s2`, etc.

El Excel necesita `pandas` y `openpyxl` (ya están en `requirements.txt`). Si faltan, se omite el Excel y el CSV queda intacto. `analysis.py` sigue leyendo el CSV, no el Excel.

También se pueden exportar filas propias:

```python
from raoi_simulator.export import save_xlsx

save_xlsx(rows, "results/mi_experimento.xlsx", meta={"nota": "prueba piloto"})
```

---

## Gráficas estadísticas

Las 8 figuras se generan automáticamente en `results/<n>/figures/` al ejecutar `statistical_run()`. Las figuras 2, 3 y 8 requieren los reportes completos de posición y estado; las demás solo necesitan las métricas escalares.

### Figura 1 — `1_convergence_distribution.png`

**Qué muestra:** Distribución completa del tiempo de convergencia mediante violines con caja superpuesta. Cada estímulo tiene su propio panel. Se muestran dos violines por panel: detección sensorial (`convergence_time`) y llegada física (`physical_convergence_time`).

**Cómo leer:** La anchura del violín en cada altura indica la densidad de réplicas con ese valor. La caja interior muestra Q1–Q3 y la mediana como punto blanco. Un violin estrecho y alto indica consistencia; uno ancho y bajo indica alta variabilidad entre réplicas. La brecha horizontal entre el violín sensorial y el físico cuantifica cuánto tiempo transcurre entre que los robots *detectan* un estímulo y cuando *llegan físicamente*.

### Figura 2 — `2_cohesion_evolution.png`

**Qué muestra:** Panel izquierdo: curva temporal de cohesión media ± std calculada directamente desde las posiciones de todos los reportes. Panel derecho: boxplot de `cohesion_final` sobre todas las réplicas.

**Cómo leer:** El patrón típico es: cohesión baja inicial (robots juntos en el spawn) → sube durante la navegación y fragmentación → baja cuando el enjambre converge a los estímulos. Si la curva nunca baja, el enjambre no convergió. Si la curva sube y se mantiene alta, hay fragmentación permanente (esperado con múltiples estímulos separados). El panel derecho muestra si la cohesión final es consistente entre réplicas o si hay runs atípicos.

### Figura 3 — `3_fragmentation_evolution.png`

**Qué muestra:** Fracción de pares de robots separados por más de `r_a` en cada iteración, media ± std sobre todas las réplicas. Las líneas verticales punteadas indican la mediana de `first_arrival` por estímulo.

**Cómo leer:** Para un estímulo único: la fragmentación debe decrecer monotónicamente hacia 0 conforme el enjambre converge. Para múltiples estímulos: se espera que *suba* conforme los robots se dividen entre fuentes — esto es el comportamiento emergente deseado con múltiples estímulos. Los marcadores de primera llegada muestran qué estímulo fue el detonante de la fragmentación: si la curva sube justo después de un marcador, ese estímulo atrajo un subgrupo antes de que el resto llegara.

### Figura 4 — `4_stimulus_load_balance.png`

**Qué muestra:** Dos paneles de barras con error (media ± std) para `stimulus_occupancy` y `mean_robots_at_stimulus` por estímulo. Los puntos semitransparentes muestran cada réplica individual.

**Cómo leer:** Barras de igual altura indican distribución equilibrada. Barras muy desiguales revelan asimetría emergente: algún estímulo atrae sistemáticamente más robots. Los puntos individuales son clave: si están dispersos alrededor de la barra, la distribución varía por réplica (comportamiento estocástico). Si están agrupados, la asimetría es estructural (posición o `r_s` diferente).

### Figura 5 — `5_convergence_ecdf.png`

**Qué muestra:** Función de distribución acumulada empírica (ECDF) de `convergence_time` y `physical_convergence_time`. Si hay múltiples estímulos, panel derecho con ECDF por estímulo (sólido = sensorial, punteado = físico).

**Cómo leer:** El valor en el eje X donde la curva cruza el 50% es la mediana; donde cruza el 90% es el percentil 90. Una curva con forma de S suave indica distribución concentrada (alta consistencia). Una curva casi plana con escalones grandes indica alta variabilidad entre réplicas. La diferencia horizontal entre la curva sensorial y la física es el "gap de llegada" promedio. Para comparar escenarios, una curva desplazada a la izquierda es estrictamente mejor.

### Figura 6 — `6_fuzzy_wi_surface.png`

**Qué muestra:** Dos mapas de calor 2D de la superficie de inferencia `w_I(density, distance)` evaluada analíticamente: panel izquierdo para 1 estímulo detectado, panel derecho para ≥2 estímulos.

**Cómo leer:** El eje X es la densidad de vecinos (E1): izquierda = robot aislado, derecha = robot rodeado. El eje Y es la distancia normalizada al estímulo (E2): abajo = robot encima del estímulo, arriba = robot en el límite de detección. Verde = `w_I` bajo (cohesión grupal domina), rojo = `w_I` alto (influencia domina). La esquina inferior-izquierda (aislado, cerca del estímulo) siempre es roja: un robot solo y próximo a la fuente debe seguirla fuertemente. La comparación entre paneles muestra cómo la ambigüedad de múltiples estímulos hace al sistema más conservador (más verde en general).

### Figura 7 — `7_localization_timeline.png`

**Qué muestra:** Diagrama de Gantt con tres fases por estímulo basado en medianas sobre réplicas. Las barras de error horizontales muestran el IQR de cada transición.

**Fases:**
- **Approach** (verde): desde t=0 hasta `first_arrival`. Ningún robot ha llegado al estímulo aún.
- **Build-up** (naranja): desde `first_arrival` hasta `convergence_time_per_stimulus`. Robots entrando en la zona de detección.
- **Dwelling** (azul): desde `convergence_time_per_stimulus` hasta `physical_convergence_time_per_stimulus`. El umbral sensorial se superó; robots llegando físicamente.
- **Post-convergence** (gris claro): tiempo restante hasta T.

**Cómo leer:** Una barra de Approach larga indica exploración lenta (ajustar `r_I` o `r_a`). Una barra de Build-up larga indica que la señal de influencia es débil o que los robots llegan de uno en uno. Si la barra de Dwelling o Post-convergence domina, el enjambre tiene tiempo más que suficiente — T puede reducirse. Si no aparece la fase Dwelling, el estímulo nunca alcanzó el umbral de convergencia.

### Figura 8 — `8_raoi_state_evolution.png`

**Qué muestra:** Distribución temporal de los estados conductuales RAOI como área apilada, promediada sobre todas las réplicas. Estados: Libre, Repulsión, Atracción, Orientación, Influencia. La banda semitransparente sobre Influencia muestra ± 1 std.

**Cómo leer:** Esta figura verifica directamente que el modelo funciona como se diseñó. El patrón esperado es: Libre domina al inicio (robots buscando), Atracción aparece conforme el enjambre se forma, Influencia crece conforme los robots detectan estímulos y debe dominar en el estado final. Si Influencia nunca sube, revisar `r_I` (demasiado pequeño) o posición de estímulos. Si Repulsión es persistentemente alta, el área está sobrepoblada para los radios configurados. Si Libre domina hasta el final, los estímulos no están siendo detectados.

---

## Escenarios predefinidos

```python
import raoi_simulator.config as cfg

cfg.STIMULI_SCENARIOS[1]            # 1 fuente  en (7.5, 7.5)
cfg.STIMULI_SCENARIOS[2]            # 2 fuentes en esquinas opuestas
cfg.STIMULI_SCENARIOS[3]            # 3 fuentes en triángulo
cfg.STIMULI_SCENARIOS[4]            # 4 fuentes en cuadrícula

cfg.OBSTACLES_SCENARIOS["none"]     # sin obstáculos
cfg.OBSTACLES_SCENARIOS["low"]      # 2 obstáculos
cfg.OBSTACLES_SCENARIOS["medium"]   # 4 obstáculos
cfg.OBSTACLES_SCENARIOS["high"]     # 6 obstáculos
```

---

## Autores

Erick de Jesús Ordaz-Rivas        — erick.ordazrv@uanl.edu.mx
Dominik Alejandro Galván Vázquez  — dominik.galvanv@uanl.edu.mx
FIME — Universidad Autónoma de Nuevo León

**Referencias:**  
Ordaz-Rivas et al. (2018). *Collective Tasks for a Flock of Robots Using Influence Factor.* Journal of Intelligent & Robotic Systems.  
Galván-Vázquez, D. A., Ordaz-Rivas, E., Torres-Treviño, L. M. (2026). *Fuzzy Adaptive Influence Weight for Multi-Stimulus Aggregation in RAOI Swarm Robotics.* COMIA 2027.
