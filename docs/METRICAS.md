# Glosario de métricas

Este documento define cada métrica que reporta el simulador, cómo se calcula y cómo leerla. Todas las funciones están en `raoi_simulator/metrics.py`.

## Convenciones

- **Iteración.** Un paso de simulación (`DT` = 1 s). Los tiempos se reportan en iteraciones.
- **Iteración-robot.** Un robot durante una iteración. Una corrida de T iteraciones con N robots tiene T·N iteraciones-robot.
- **Valor centinela.** Cuando un evento nunca ocurre, las métricas de tiempo devuelven el límite de la corrida (`T` o `iterations`), no NaN. Antes de promediar entre réplicas conviene contar cuántas corridas dieron el centinela, porque un promedio que lo incluye mezcla "tardó mucho" con "no lo logró".
- **NaN.** Solo aparece donde la métrica no tiene sentido, por ejemplo `target_distribution_entropy` con una sola presa o `influence_weight_mean` si ningún robot detectó nada. Usar `np.nanmean` al promediar.
- **Robots en el estímulo.** "Llegar" a un estímulo es entrar a su radio físico `r_s`. "Detectarlo" es entrar a `r_I + r_s` (intersección del sensor de luz del robot con la luz de la fuente).
- **Umbral del enjambre.** `LOCALIZATION_THRESHOLD` = 0.4: fracción mínima del enjambre que debe cumplir una condición para que cuente como convergencia.

## Cómo comparar w_I fijo contra w_I difuso

Cada condición experimental se corre con `use_fuzzy=False` (w_I constante = `RAOI_WEIGHTS["w_I"]` = 0.2) y con `use_fuzzy=True` (w_I difuso entre 0.10 y 1.20), con las mismas semillas. El w_I difuso medio es mayor (0.48 a 0.74), así que la diferencia combina el efecto de adaptar w_I con el de usar más influencia en promedio; `influence_weight_mean` permite reportarlo. La comparación natural es por pares OFF/ON de la misma réplica. Las métricas principales de cada tarea son:

| Tarea | Eficacia | Rapidez | Costo y seguridad | Organización del enjambre |
|---|---|---|---|---|
| Agregación | `failure_rate`, `distribution_entropy` | `mean_localization_time`, `physical_convergence_time` | `distance_traveled_mean`, `collision_rate` | `cohesion_final`, `fragmentation_final` |
| Foraging | `success_fraction` | `completion_time`, `mean_delivery_time` | `distance_traveled_mean`, `collision_rate` | `load_balance_std`, `cohesion_mean` |
| Presa-depredador | `success_fraction` | `completion_time`, `mean_capture_time` | `distance_traveled_mean`, `collision_rate` | `prey_crowding_excess`, `target_distribution_entropy` |

Para mostrar que el difuso se adapta, y no solo que cambia el resultado, se usan las métricas de w_I por fase: `influence_weight_mean_searching` contra `influence_weight_mean_carrying` en foraging, y `influence_weight_mean_single_prey` contra `influence_weight_mean_multi_prey` en presa-depredador. Con `rule_set="task_adapted"` la diferencia entre fases debe ser mayor que con `stimulus_count`.

`adaptation_gain(ct_on, ct_off)` = (ct_off − ct_on) / ct_off resume la ganancia relativa en tiempo: 0.25 significa que la versión difusa tardó 25 % menos. Es positiva si ON es más rápido y negativa si es más lento.

El script `python -m raoi_simulator.analysis <csv>` hace estas comparaciones por pares sobre el CSV factorial (ver la última sección).

---

## Métricas del peso difuso w_I (las tres tareas)

Se calculan sobre las iteraciones-robot en que el robot detectó un objetivo, que son las únicas en las que w_I se aplica. En presa-depredador solo cuentan los predadores.

| Métrica | Definición | Rango | Cómo leerla |
|---|---|---|---|
| `influence_weight_mean` | Media de w_I aplicado. | [0.10, 1.20] | Con `use_fuzzy=False` vale exactamente 0.2 y sirve de control. Con difuso, la diferencia contra 0.2 indica cuánta influencia extra aplica el sistema en promedio. Con difuso, un valor alto indica que los robots suelen estar aislados o lejos del objetivo (el sistema prioriza la influencia). Uno bajo indica que suelen estar en grupo o cerca (prioriza la cohesión). |
| `influence_weight_std` | Desviación estándar de w_I aplicado. | ≥ 0 | 0 con w_I fijo. Mide cuánto adapta el sistema difuso. Un valor cercano a 0 con `use_fuzzy=True` indica que las entradas casi no varían y el difuso actúa como una constante. |
| `influence_active_fraction` | Fracción de iteraciones-robot con un objetivo detectado. | [0, 1] | Cuánto tiempo pasa el enjambre guiado por influencia. Un valor bajo indica que los robots pasan la mayor parte del tiempo explorando sin percibir nada, y entonces w_I tiene poco efecto en el resultado. |

Métricas por fase (solo foraging y presa-depredador):

| Métrica | Definición | Cómo leerla |
|---|---|---|
| `influence_weight_mean_searching` | w_I medio de los robots sin objeto (buscando objetos o la zona de objetos). | Comparar con la fase de carga. NaN si no hubo influencia en esa fase. |
| `influence_weight_mean_carrying` | w_I medio de los robots que regresan al nest con un objeto. | Con `task_adapted` (base `carrying`) debe ser alto: el robot cargado prioriza llegar al nest sobre la cohesión. |
| `influence_weight_mean_single_prey` | w_I medio de los predadores que detectan una sola presa. | Persecución sin ambigüedad. |
| `influence_weight_mean_multi_prey` | w_I medio de los predadores que detectan dos o más presas. | Con `task_adapted` (base `pursuit_crowded`) baja cuando la presa objetivo ya está rodeada. Una diferencia grande contra `single_prey` muestra que el difuso responde a la ambigüedad. |

Entradas del sistema difuso, por si hace falta interpretar w_I:

| Entrada | Definición |
|---|---|
| E1, densidad | min((n_r + n_o + n_a) / 20, 1): vecinos detectados en las zonas de repulsión, orientación y atracción, saturados en `DENSITY_SATURATION` = 20. No depende de N. En presa-depredador con `rule_set="task_adapted"` y ≥ 2 presas detectadas, E1 es la saturación de la presa objetivo (predadores percibidos que ya la rodean / `PREY_CROWDING_SATURATION`). |
| E2, distancia | Distancia percibida al objetivo dividida entre el alcance del sensor que lo detecta (r_I + r_s, o la cámara en foraging). 0 = encima del objetivo, 1 = en el borde de detección. |
| E3, conteo | Número de objetivos detectados. Selecciona la base de reglas (un objetivo o varios). |

---

## Agregación multi-estímulo

`metrics.compute_all(report, stimuli, i_r, obstacles, report_baseline, r_rep)`.

### Convergencia

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `convergence_time` | Primera iteración (t ≥ 1) en que al menos 40 % del enjambre está a menos de `r_I + r̄_s` del centroide de los estímulos (r̄_s = radio medio de los estímulos). | iter | Mide cuándo el grueso del enjambre detecta la zona de estímulos. Con un solo estímulo, es la detección de ese estímulo. Con varios estímulos separados puede no alcanzarse aunque cada subgrupo haya llegado a su fuente; en ese caso usar `physical_convergence_time`. Vale `T` si nunca ocurrió. |
| `convergence_time_per_stimulus` | Lo mismo, por estímulo: 40 % del enjambre dentro de `r_I + r_s` de ese estímulo. | list[iter] | Valores muy desiguales indican que un estímulo atrae antes por su posición o su `r_s`. Con k estímulos y el enjambre repartido, ningún estímulo puede reunir 40 % si k ≥ 3, y el valor será `T`. |
| `physical_convergence_time` | Primera iteración en que al menos 40 % del enjambre está dentro del radio `r_s` de **cualquier** estímulo. | iter | Es la métrica de convergencia más robusta en multi-estímulo, porque cuenta a todos los robots que llegaron a alguna fuente. |
| `physical_convergence_time_per_stimulus` | 40 % del enjambre dentro del radio `r_s` de ese estímulo. | list[iter] | Siempre ≥ `convergence_time_per_stimulus` del mismo estímulo. La diferencia entre ambas es el tiempo que tarda el grupo en pasar de detectar a llegar. |

### Cohesión y fragmentación

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `cohesion_mean` | Distancia media de los robots al centroide del enjambre, promediada sobre todas las iteraciones. | m | Menor = enjambre más compacto. Con varios estímulos un valor alto no es un fallo si el enjambre se dividió entre fuentes; leerla junto con `fragmentation_mean` y `distribution_entropy`. |
| `cohesion_final` | La misma distancia en la última iteración. | m | Si es menor que `cohesion_mean`, el enjambre terminó más compacto de lo que estuvo en promedio. |
| `fragmentation_mean` | Fracción de pares de robots separados más de `FRAGMENTATION_DISTANCE` (3.0 m, 1.5 × r_a), promediada en el tiempo. | [0, 1] | 0 = un solo grupo. Con k grupos iguales y bien separados el valor esperado es ≈ (k − 1)/k (0.5 con dos, 0.67 con tres). Con un estímulo debería tender a 0. |
| `fragmentation_final` | La misma fracción en la última iteración. | [0, 1] | Estado final del reparto. Si es mucho menor que `fragmentation_mean`, la fragmentación fue transitoria. |

### Reparto entre estímulos

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `robots_per_stimulus` | Robots asignados a cada estímulo en la última iteración. Un robot se asigna a su estímulo más cercano si está a menos de `STIMULUS_ASSIGNMENT_THRESHOLD` (1.5 m) del centro; si no, queda sin asignar. | list[int] | La suma puede ser menor que N. La diferencia es el número de robots que no terminaron en ninguna fuente. |
| `distribution_entropy` | Entropía de Shannon −Σ p_k log₂ p_k, con p_k = robots en el estímulo k / N. | bits | log₂(k) si todo el enjambre se reparte por igual entre k estímulos (1 bit con 2, 1.58 con 3). 0 si todos terminan en el mismo estímulo o ninguno queda asignado. Como p_k se divide entre N y no entre los robots asignados, con robots sin asignar el valor deja de ser una entropía normalizada y puede quedar algo por arriba o por abajo de log₂(k). Leerla siempre junto con `robots_per_stimulus`. |

### Permanencia en estímulos

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `first_arrival` | Primera iteración (t ≥ 1) en que algún robot entra al radio `r_s` del estímulo. | list[iter] | Mide la exploración: cuándo un explorador encuentra la fuente. Siempre ≤ `physical_convergence_time_per_stimulus`. |
| `dwell_count` | Total de iteraciones-robot dentro de `r_s` del estímulo. | list[int] | Inversión total del enjambre en cada fuente. Sirve para comparar estímulos entre sí. |
| `stimulus_occupancy` | Fracción de iteraciones con al menos un robot dentro de `r_s`. | list[float] [0, 1] | Cerca de 1 = la fuente quedó ocupada casi siempre. Incluye el tiempo antes de la primera llegada, así que un estímulo lejano tiene una cota menor. |
| `mean_robots_at_stimulus` | Media temporal de robots simultáneamente dentro de `r_s`. | list[float] | Distingue ocupación sostenida (valor alto) de visitas de un solo robot (alta ocupación pero valor bajo). |
| `transit_fraction` | Fracción de iteraciones-robot fuera de `r_s` de todos los estímulos. | [0, 1] | Tiempo en tránsito o exploración. Baja cuando los robots llegan y se quedan. Nunca llega a 0 si la corrida incluye el viaje inicial. |

### Localización por robot

Siguen las funciones objetivo f1 y f3 de Ordaz-Rivas y Torres-Treviño (2024).

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `mean_localization_time` | Media sobre los robots de la primera iteración (t ≥ 1) en que cada uno entra al radio `r_s` de cualquier estímulo. Un robot que nunca llega cuenta con `T`. | iter | A diferencia de `convergence_time`, que solo mira cuándo llega el 40 % del enjambre, esta métrica cuenta a todos los robots y castiga a los rezagados. Menor es mejor. |
| `failure_rate` | Fracción de robots que nunca entraron al radio `r_s` de ningún estímulo. | [0, 1] | Confiabilidad. 0 = todos los robots localizaron al menos un estímulo. |

### Costo y seguridad

Se calculan igual en las tres tareas (en presa-depredador, solo sobre los predadores).

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `distance_traveled_mean` | Longitud media de la trayectoria de cada robot durante la corrida. | m | Costo de desplazamiento, aproximación al consumo de energía (Ordaz-Rivas et al., 2021a). Si el difuso termina antes, también suele recorrer menos. Para comparar eficiencia de la trayectoria sin el efecto de la duración, dividir entre el número de iteraciones. |
| `collision_rate` | Fracción de iteraciones-robot en que el robot queda traslapado con otro robot (distancia entre centros menor que `2 · ROBOT_BODY_RADIUS`) al final de la iteración. | [0, 1] | Con `ROBOT_COLLISIONS = True` (por defecto) el simulador separa los cuerpos traslapados, así que debe valer ≈ 0; un valor mayor indica grupos tan compactos que las pasadas de separación no alcanzan. Con `ROBOT_COLLISIONS = False` mide cuántas veces la repulsión RAOI no evitó el traslape, por ejemplo porque un w_I alto se impuso. Menor es mejor. |

### Obstáculos

Solo se calculan si hay obstáculos.

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `obstacle_interaction_rate` | Fracción de iteraciones-robot en que el robot está a menos de `r_rep + r_obstáculo` de algún obstáculo (repulsión activa). | [0, 1] | Cuánto perturban los obstáculos la dinámica. 0 = ningún robot se acercó a un obstáculo. |
| `detour_ratio` | Longitud media de trayectoria con obstáculos dividida entre la de una corrida sin obstáculos con la misma semilla. Requiere `report_baseline`. | ≥ 1 | 1.0 = los obstáculos no alargaron el recorrido. 1.15 = 15 % de recorrido adicional. |

### Relaciones útiles para verificar resultados

```
convergence_time_per_stimulus[k]  ≤  physical_convergence_time_per_stimulus[k]  ≤  T
first_arrival[k]                  ≤  physical_convergence_time_per_stimulus[k]
sum(robots_per_stimulus)          ≤  N
mean_localization_time            ≥  min_k first_arrival[k]
failure_rate = 0                  ⇒  mean_localization_time < T
```

Si una corrida rompe alguna de estas relaciones, hay un error en los datos o en el post-proceso.

---

## Foraging

`foraging.run(...)` devuelve el dict de métricas como tercer elemento. En el CSV las columnas siguen el orden de `foraging.METRIC_KEYS`.

### Resultado de la tarea

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `success_fraction` | Objetos entregados en el nest / objetos totales. | [0, 1] | Eficacia. 1 = se entregó todo. |
| `delivered` | Objetos entregados. | conteo | Igual que `success_fraction` pero en número. |
| `objects_undelivered` | Objetos no entregados al terminar. | conteo | `n_objects − delivered`. |
| `completion_time` | Iteración de la última entrega si se entregaron todos los objetos. Si no, el límite de iteraciones de la corrida. | iter | Rapidez. Solo es comparable entre corridas con `success_fraction` = 1; las demás dan el centinela. |

### Eficiencia por objeto

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `mean_search_time` | Para cada robot que recolectó al menos un objeto: iteraciones sin carga / objetos recolectados. Luego se promedia entre esos robots. | iter/objeto | Lo que tarda un robot en encontrar un objeto. Depende sobre todo de la exploración y del radio del sensor de luz `i_r`. Si ningún robot recolectó nada, vale el límite de iteraciones. |
| `mean_delivery_time` | Lo mismo con las iteraciones con carga. | iter/objeto | Lo que tarda en llevar un objeto al nest. Es donde más actúa w_I en el viaje de regreso (base `carrying` con `task_adapted`). |
| `mean_transport_fraction` | Iteraciones-robot con carga / iteraciones-robot totales. | [0, 1] | Fracción del esfuerzo del enjambre dedicado a transportar. |
| `load_balance_std` | Desviación estándar del número de objetos recolectados por robot. | objetos | 0 = todos los robots recolectaron lo mismo. Un valor alto indica que pocos robots hacen la mayor parte del trabajo. |
| `idle_fraction` | Fracción de iteraciones en que ningún robot está en estado de influencia (ninguno ve un objeto, la zona de objetos o el nest). | [0, 1] | Tiempo en que todo el enjambre explora a ciegas. Alto = el enjambre tarda en encontrar la tarea. |
| `distance_traveled_mean` | Distancia media recorrida por robot. | m | Ver "Costo y seguridad" en agregación. |
| `collision_rate` | Contactos entre robots por iteración-robot. | [0, 1] | Ver "Costo y seguridad" en agregación. Con el enjambre concentrado en el nest y la zona de objetos los contactos suben. |

### Enjambre

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `cohesion_mean` | Distancia media al centroide, promediada en el tiempo. | m | Como en agregación. En foraging el enjambre se estira entre la zona de objetos y el nest, así que un valor alto es esperable. |
| `swarm_area_mean` | Área media de la elipse π·σx·σy de las posiciones. | m² | Extensión espacial del enjambre. |
| `mean_speed` | Velocidad lineal media de todos los robots en todas las iteraciones. | m/s | Valores bajos indican congestión o robots detenidos por repulsión. |

Además incluye las métricas de w_I (generales y por fase) y `obstacle_interaction_rate` (0 sin obstáculos).

---

## Presa-depredador

`prey_predator.run(...)` devuelve el dict de métricas como tercer elemento. Las métricas de enjambre, w_I y obstáculos se calculan **solo sobre los predadores**, excepto `mean_speed`, que incluye presas. En el CSV las columnas siguen `prey_predator.METRIC_KEYS`.

### Resultado de la tarea

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `success_fraction` | Presas capturadas / presas totales. | [0, 1] | Eficacia. |
| `n_captured` | Presas capturadas al final. | conteo | Igual en número. |
| `completion_time` | Iteración de la última captura si se capturaron todas. Si no, el límite de iteraciones. | iter | Rapidez. Solo es comparable entre corridas con `success_fraction` = 1. |
| `first_capture_time` | Iteración de la primera captura (`iterations` si no hubo). | iter | Rapidez para formar el primer cerco. |
| `mean_capture_time` | Media de los tiempos de captura de las presas capturadas (`iterations` si ninguna). | iter | Rapidez media. Solo promedia las presas capturadas, así que comparar siempre junto con `success_fraction`. |
| `capture_time_std` | Desviación estándar de esos tiempos (0 con menos de dos capturas). | iter | Bajo = capturas casi simultáneas. Alto = capturas escalonadas, típico cuando el enjambre caza las presas una por una. |

### Cooperación de los predadores

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `predator_engagement_fraction` | Fracción de iteraciones-predador en estado de influencia (persiguiendo una presa detectada). | [0, 1] | Cuánto tiempo pasan los predadores cazando y no explorando. |
| `target_distribution_entropy` | En cada iteración con ≥ 2 presas vivas y algún predador persiguiendo, entropía del reparto de perseguidores entre presas, normalizada por log₂(presas vivas). Se promedia sobre esas iteraciones. | [0, 1] o NaN | 1 = predadores repartidos por igual entre las presas. 0 = todos persiguen la misma presa. Ni el valor alto ni el bajo es mejor en sí mismo: concentrarse forma cercos más rápido y repartirse permite capturas en paralelo. Vale NaN con una sola presa. |
| `dispersion` | √(σx² + σy²) de las posiciones de los predadores, juntando todas las iteraciones. | m | Extensión del área que cubrieron los predadores durante la corrida. Mezcla dispersión del grupo y desplazamiento, así que mide cobertura más que cohesión. |
| `prey_crowding_excess` | En cada iteración, para cada presa viva perseguida por al menos un predador, predadores en su radio de cooperación por encima de los `MIN_PREDATORS_FOR_CAPTURE` (3) que exige la captura. Se promedia sobre los pares (iteración, presa perseguida). | predadores | Predadores redundantes: ya no aportan al cerco de esa presa y podrían perseguir otra. Es lo que la base `pursuit_crowded` busca reducir. Menor es mejor cuando hay varias presas; con una sola presa el exceso no tiene costo. NaN si ninguna presa fue perseguida. |
| `predators_at_capture` | Predadores en el radio de cooperación en el momento de cada captura, promedio sobre las capturas. | predadores | Tamaño del cerco que logró la captura. Cerca de 3 = cercos ajustados; mucho mayor = el enjambre entero se amontonó sobre la presa. NaN sin capturas. |
| `distance_traveled_mean` | Distancia media recorrida por predador. | m | Ver "Costo y seguridad" en agregación. |
| `collision_rate` | Contactos entre predadores por iteración-predador. | [0, 1] | Ver "Costo y seguridad" en agregación. El cerco acerca a los predadores, así que se espera algo mayor que en agregación. |

### Enjambre de predadores

| Métrica | Definición | Unidad | Cómo leerla |
|---|---|---|---|
| `cohesion_mean` | Distancia media de los predadores a su centroide. | m | Como en agregación. |
| `swarm_area_mean` | Área media de la elipse π·σx·σy de los predadores. | m² | Extensión instantánea del grupo de predadores. |
| `mean_speed` | Velocidad lineal media de todos los robots, presas incluidas. | m/s | Actividad general. |

Además incluye las métricas de w_I (generales y por número de presas detectadas) y `obstacle_interaction_rate`, sobre los predadores.

---

## Columnas del CSV del diseño factorial

`python -m raoi_simulator.experiments <tarea> <réplicas>` escribe una fila por corrida en `results/experiments/<tarea>_factorial_<fecha>.csv`:

| Columna | Contenido |
|---|---|
| `condition_id` | Índice de la condición del diseño factorial. Las réplicas de una condición comparten este valor. |
| `obstacle_scenario` | Clave del escenario de obstáculos (`none`, `medium`, …). |
| `task`, `replica`, `seed` | Tarea, número de réplica y semilla (`SEED + replica`). La misma semilla en OFF y ON permite comparar por pares. |
| Parámetros | Radios RAOI, tamaño del enjambre, `i_r` (r_I), radios r_s de las fuentes de luz (`nest_r_s` y `box_r_s` en foraging, `prey_r_s` en presa-depredador), número de objetos o presas, `n_obstacles`, `use_fuzzy` (0/1) y `rule_set`. |
| Métricas | Las de la tarea, en el orden de `METRIC_KEYS`. |

---

## Series temporales y figuras de avance

El dict de métricas de foraging y presa-depredador trae una entrada `series` que no va al CSV:

| Clave | Contenido |
|---|---|
| `series["delivered"]` / `series["captured"]` | Objetos entregados o presas capturadas acumulados por iteración. |
| `series["total"]` | Número total de objetos o presas. |
| `series["influence_weight"]` | w_I medio por iteración sobre los robots con influencia (NaN si ninguno). |

`python -m raoi_simulator.experiments <tarea> <réplicas> --jobs 4 --progress` corre la configuración base con w_I fijo, difuso `stimulus_count` y difuso `task_adapted`, con las mismas semillas, y guarda en `results/experiments/figures/`:

- `<tarea>_progress.png`: fracción de la tarea completada contra iteración (mediana e IQR). Una curva difusa que sube antes y llega a 1 muestra a la vez rapidez y eficacia.
- `<tarea>_influence_weight.png`: w_I aplicado contra iteración (mediana e IQR, media móvil de 25 iteraciones). Muestra cuándo el difuso sube o baja el peso: por ejemplo, picos durante los regresos al nest con `task_adapted`.

---

## Análisis pareado del diseño factorial

`python -m raoi_simulator.analysis results/experiments/<tarea>_factorial_<fecha>.csv` compara corridas pareadas (mismas condiciones y misma semilla):

- **w_I fijo contra difuso**, una vez por cada base de reglas presente en el CSV.
- **`stimulus_count` contra `task_adapted`**, si el CSV incluye las dos bases (diseño por defecto).

Escribe junto al CSV:

| Archivo | Contenido |
|---|---|
| `<nombre>_paired.csv` / `.md` | Una fila por (comparación, condición, métrica): pares, mediana [Q1, Q3] de cada lado, p de Wilcoxon ajustado por Holm y r. |
| `<nombre>_figures/` | Diagramas de caja de las métricas principales por condición. |

Cómo leer la tabla:

- **p (Holm).** Prueba de rangos con signo de Wilcoxon (no supone normalidad), ajustada por Holm sobre todas las métricas de la misma condición. p < 0.05 indica una diferencia sistemática entre los pares.
- **r.** Correlación rango-biserial pareada, entre −1 y 1. Positiva si el segundo nivel (difuso, o `task_adapted`) da valores mayores. Como referencia, |r| ≥ 0.1 es un efecto pequeño, ≥ 0.3 mediano y ≥ 0.5 grande. Para métricas donde menor es mejor (tiempos, distancia, colisiones, exceso de predadores), un r negativo favorece al difuso.
- Con 60 réplicas por condición (semillas 42 a 101) la prueba tiene potencia suficiente para efectos pequeños a medianos. Con menos de 6 pares Wilcoxon no puede dar p < 0.05.
- Las métricas con centinela (`completion_time` cuando la tarea no se completa) se comparan tal cual; revisar `success_fraction` en la misma tabla antes de interpretar tiempos.
