# ROGII Wellbore Geology Prediction

Proyecto de la materia Reconocimiento de Patrones para la competencia de Kaggle [ROGII Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction). Este documento es el reporte técnico: qué se predice, qué encontramos, cómo validamos, qué probamos (incluido lo que falló), qué resultado obtuvimos y cómo reproducirlo.


## 1. El problema

**Qué se predice.** La *True Vertical Thickness* (TVT, en pies) de cada punto de un pozo horizontal, desde el punto de inicio de predicción (PS) hasta el final del pozo. La TVT indica en qué posición de la columna estratigráfica está la barrena. En geonavegación sirve para mantener el pozo dentro de la capa objetivo.

**Con qué datos.** Por pozo, una trayectoria con `MD, X, Y, Z, GR` y `TVT_input`, que coincide con la TVT hasta PS y queda vacío después. Cada pozo trae también un *typewell* (registro de referencia de GR contra TVT). El entrenamiento incluye la TVT completa y los topes de formaciones (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA), que **no existen en test**.

**Métrica.** RMSE sobre `dTVT` de **todos los puntos predichos juntos** (RMSE agrupado), en pies. Como se agrupan los puntos, los pozos largos y difíciles pesan más. Tiene sentido para el problema porque penaliza más los errores grandes, que son los que sacan al pozo de la capa, y se expresa en pies, la unidad del problema. Un RMSE bajo significa que la trayectoria estimada sigue la geología con pocos pies de desviación hasta el final del pozo.


## 2. Los datos

Detalle en `libretas/01-exploracion.ipynb`.

| Hallazgo | Por qué importó |
|---|---|
| 773 pozos de entrenamiento y 5,092,255 filas, paso de MD de 1 ft, sin duplicados ni TVT faltante. | Las filas de un mismo pozo están pegadas entre sí: la unidad de análisis es el pozo, no la fila. |
| En la mediana hay que predecir el 74 % del pozo. | El problema es extrapolar un tramo largo, no interpolar. |
| `GR` falta en 29.6 % de las filas (24 % antes de PS y 32 % después), con huecos de hasta 331 filas y niveles que cambian mucho entre pozos. | Se usan ventanas de GR y comparación contra el typewell, no el valor crudo. |
| `TVT + Z − tope` es constante dentro de cada pozo (desviación ≈ 0.007 ft). | Predecir TVT equivale a estimar una superficie geológica. Por eso **los topes jamás se usan como característica del pozo evaluado** (fuga casi exacta). |
| Repetir el último TVT da 15.9 ft agrupado. El 10 % de los pozos con más error acumula el 52 % del error cuadrático. | Los casos difíciles dominan la métrica. |
| La mitad de los puntos tiene otro pozo a 362 ft o menos. Con vecinos cerca la superficie se estima con error de 8 a 9 ft, y crece mucho a más de 1000 ft. | Los pozos vecinos son la fuente de información más prometedora, pero hay que medir cuánto confiar en ellos. |
| La pendiente previa de `TVT + Z` anticipa la posterior solo en parte (0.53 dentro de cada grupo; el 0.93 global estaba inflado). | Extrapolar la pendiente completa empeora; no es un buen atajo. |
| Los 3 pozos visibles del test están también en `train/`. | Se excluyen del entrenamiento y de los vecinos, para no filtrar sus respuestas. |
| Hay 752 typewells distintos; 34 pozos comparten uno. | Los typewell compartidos no se separan al validar. Es una limitación (ver sección 7). |

**Diferencias entre entrenamiento y prueba.** No tuvimos acceso al test oculto. El test visible tiene solo 3 pozos (14,151 filas) y no permite comparar distribuciones. No sabemos si el test está más aislado o menos aislado de los pozos de entrenamiento que nuestra validación.


## 3. La validación

Detalle en `libretas/02-validacion-y-linea-base.ipynb` y `src/validacion.py`.

**Partición.** `GroupKFold` por pozo, 5 particiones, semilla 42, 770 pozos (se excluyen los 3 pozos del test visible). Cada pozo completo está en entrenamiento o en validación, y se mide **solo después de su PS real**, porque `TVT_input` queda vacío ahí de forma natural. La métrica es el RMSE agrupado sobre esos puntos, igual que Kaggle.

**Por qué imita la competencia.** Kaggle evalúa pozos que el modelo nunca vio, así que separar por fila produciría un resultado falsamente bueno (puntos a 1 ft de distancia en lados distintos).

| Riesgo de fuga | Cómo se evita |
|---|---|
| Filas del mismo pozo en entrenamiento y validación | La unidad de partición es el pozo |
| Usar `TVT` o topes del pozo evaluado | La función de predicción solo recibe las columnas que existen en test |
| Vecinos que incluyan al pozo evaluado o a su partición | Cada pozo se excluye de sus propios vecinos y el ajuste usa solo las otras particiones |
| Los 3 pozos del test visible, copiados en train | Se excluyen |

**Variación entre particiones.** La desviación por partición es de aproximadamente 1.2 ft, así que diferencias pequeñas entre modelos pueden ser ruido. Por eso fijamos de antemano un criterio de aceptación: **mejorar más de 0.1 ft y ser mejor en al menos 4 de 5 particiones**.

### Validación local contra leaderboard

Los dos envíos son tardíos (la competencia ya cerró). Los valores públicos y privados están registrados en `experimentos.csv`.

| Envío | Modelo | Validación local | Leaderboard público | Diferencia (público − local) | Leaderboard privado | Diferencia (privado − local) |
|---|---|---|---|---|---|---|
| `59568795` (E31) | Random Forest, 27 características | 10.115 | 9.775 | −0.340 | 10.042 | −0.073 |
| `59625496` (E35) | Random Forest, 29 características (con plano) | 9.225 | 10.275 | **+1.050** | 9.435 | +0.210 |

**Qué creemos que pasa** (hipótesis, no comprobadas):

- El privado se comporta como la validación local: el modelo con plano mejora en ambos (10.04 → 9.44 en privado, 10.12 → 9.23 en local), con diferencias de −0.07 y +0.21 ft respecto de local.
- El público contradice a los dos: el segundo modelo empeora (9.78 → 10.28). Cada tabla es un subconjunto distinto de pozos de test (el público es una porción pequeña), así que unos pocos pozos difíciles pueden mover mucho el RMSE agrupado. Una causa concreta sería que el plano ayude en pozos con vecinos cercanos y perjudique en pozos aislados; **no lo hemos verificado**.
- No se eligió el modelo mirando el público. La validación local se fijó antes de enviar.
- Con solo dos envíos no es posible estimar bien la relación entre local y leaderboard. Falta un tercer envío.


## 4. La línea base y la ruta de mejora

Todos los valores son RMSE agrupado en validación (ft), con la validación de la sección 3. Registro completo en `experimentos.csv`.

### Líneas base (libreta 02)

| Id | Experimento | RMSE | Resultado |
|---|---|---|---|
| E01 | Repetir el último TVT conocido | **15.924** | **Línea base.** Referencia mínima razonable: no usa información nueva |
| E02 | Extrapolar la pendiente de `TVT+Z` con amortiguación | 38.992 | **Falló.** El error se acumula en miles de pies (ajuste de `a` entre 0.91 y 0.95) |
| E03 | Superficie estimada con pozos vecinos (IDW) | 25.532 | **Falló en agrupado.** Mejora la mediana por pozo (9.16 contra 10.67), pero a más de 1000 ft de un vecino el error explota |

Lo útil de los fallos: la pendiente ayuda cerca de PS y los vecinos ayudan cuando están cerca, así que el modelo debe saber **cuándo confiar en cada fuente**.

### Filtro de partículas (libreta 03)

| Id | Experimento | RMSE |
|---|---|---|
| E04 | Filtro de partículas (500 partículas, paso 5 ft, parámetros fijos y sin ajustar), comparando GR con el typewell | 13.509 |

### Ablación por grupos de características (HistGradientBoosting, libreta 03)

Se añadió un grupo a la vez para saber cuál aportaba.

| Id | Se añade | RMSE |
|---|---|---|
| E05 | geometría | 15.968 (no mejora) |
| E06 | pendiente | 15.822 |
| E07 | vecinos | 12.822 |
| E08 | confianza (`dist1`, `n_pozos`, `desacuerdo`, `un_lado`, `error_prefijo`) | 12.185 |
| E09 | GR | 12.174 |
| E10 | typewell | 12.135 |
| E11 | **salida del filtro de partículas** | **10.175** |

Las características importaron más que el algoritmo. Los vecinos, su confianza y el filtro de partículas explican casi toda la mejora. Las de GR y typewell aportan casi nada.

### Algoritmos y ensambles (todas las características)

| Id | Modelo | RMSE |
|---|---|---|
| E12 | Árbol de decisión | 10.663 |
| E14 | **Random Forest** (bagging) | **10.048** |
| E17 | HistGradientBoosting (boosting) | 10.175 |
| E20, E21 | HGB con árboles de 7 y 127 hojas | 10.243 / 10.311 |
| E29 | Voting (RF + HGB) | 9.983 |
| E30 | Voting reescalado por partición | 9.999 (**descartado**, no mejora) |

El voting es 0.065 ft mejor que RF, una diferencia muy inferior a la variación entre particiones. Elegimos el **Random Forest** por ser un solo modelo, más simple de explicar y reproducir.

### Segunda ronda: mejorar las características de vecinos

Tras el primer envío probamos mejorar la estimación de la superficie con vecinos, sin cambiar el modelo.

| Id | Cambio | RMSE | Mejora respecto de E31 | Particiones mejores | Criterio |
|---|---|---|---|---|---|
| E31 | Base (código de `src/`) | 10.115 | — | — | — |
| E32 | Vecinos con muestreo denso (cada 20 ft) | 10.103 | +0.012 | 1/5 | **No cumple** |
| E33 | Plano inclinado local (mínimos cuadrados ponderados) | 9.479 | +0.636 | 5/5 | Cumple |
| E34 | Denso + plano | **9.225** | +0.890 | 5/5 | **Cumple, adoptado** |

El plano ajusta la inclinación de la superficie de BUDA con los pozos vecinos, en lugar de promediar sus alturas. Esto corrige el sesgo cuando los vecinos están solo a un lado del pozo. Muestrear denso por sí solo no ayudó, pero combinado con el plano sí.

### Qué no funcionó (resumen)

- Amortiguar la pendiente (E02), la superficie de vecinos sin información de confianza (E03), el reescalado de predicciones (E30) y el stacking.
- Añadir solo geometría (E05).
- El muestreo denso de vecinos por sí solo (E32).
- Elegir la TVT con el GR más parecido al typewell punto por punto (30.1 ft en la exploración, contra 15.9 ft de la línea base).


## 5. El modelo final

Implementado en `src/atributos.py` y ejecutado en `libretas/04-envio-final.ipynb`.

- **Algoritmo:** `RandomForestRegressor` de scikit-learn.
- **Objetivo:** `delta = TVT − TVT_PS`. El modelo predice el cambio respecto del último valor conocido, no la TVT absoluta.
- **Hiperparámetros:** `n_estimators=100`, `max_depth=12`, `min_samples_leaf=100`, `max_features=0.4`, `max_samples=0.5`, semilla 42.
- **Cómo se eligieron:** son los de E14 (libreta 03), con valores moderados para limitar el sobreajuste a pozos concretos (hojas grandes, submuestreo de filas y de columnas). **No se hizo una búsqueda exhaustiva de hiperparámetros**; las variantes probadas están en E12 a E21.
- **Preprocesamiento:** se modela sobre una rejilla de 1 de cada 20 filas después de PS y se interpola a todas las filas. No se imputa GR: se calculan ventanas con los valores disponibles.
- **29 características** (`COLUMNAS_FINALES`):
  - geometría respecto de PS (`d`, `dz`, `dx`, `dy`, `largo`) y pendiente previa de `TVT+Z` con su extrapolación (`pendiente`, `extrapol`);
  - vecinos: superficie estimada de BUDA con IDW de hasta 6 pozos distintos, **más el plano inclinado local** y su error;
  - confianza de los vecinos: `dist1`, `n_pozos`, `desacuerdo`, `un_lado`, `error_prefijo`;
  - ventanas de GR (`gr_11`, `gr_51`, `gr_201`, `gr_std51`, `gr_falta`) y diferencias contra el typewell a distintos desplazamientos de TVT (`tw_*`, `tw_vecinos`);
  - salida del filtro de partículas.
- **Entrenamiento:** los 770 pozos (se excluyen los 3 del test visible). Cada pozo se excluye de sus propios vecinos.
- **Tiempo:** la libreta 04 completa tarda unos **127 s** en local (incluye la validación cruzada de comprobación). El entrenamiento y las características de la libreta tardaron 17 s según su salida. *No se midió el tiempo por separado en un entorno de referencia.*
- **Por qué este modelo:** RF fue el mejor modelo individual (10.048 contra 10.175 de HGB y 10.663 del árbol). El voting fue marginalmente mejor, pero el beneficio no justifica un segundo modelo. El cambio decisivo no fue el algoritmo, sino las características (el plano, −0.89 ft).


## 6. El resultado

| Dato | Valor |
|---|---|
| Envío final | `59625496` (envío tardío, Random Forest con plano, E35) |
| Validación local | 9.225 ft |
| Leaderboard público | **10.275 ft** |
| Leaderboard privado | **9.435 ft** |
| Envío anterior (E31, `59568795`) | público 9.775, privado 10.042 |

**Posición.** Las dos tablas son de una competencia ya cerrada. Un envío tardío no aparece en el leaderboard, por eso se habla de **posición equivalente**.

| Leaderboard | Posición equivalente | Equipos | Origen |
|---|---|---|---|
| Público (10.275) | ≈ 3902 | 6,125 (≈ 64 % de la tabla) | Calculado por nosotros con la tabla pública descargada |
| Privado (9.435) | **1172** | *pendiente de confirmar el total* | Reportado por el equipo desde la tabla privada de Kaggle; falta el total y la captura |




## 7. Qué haríamos con más tiempo

Cada punto sale de una limitación que observamos.

- **Mejorar el filtro de partículas.** Se usó con parámetros fijos, sin ajustar, y fue la característica que más aportó (E11: de 12.1 a 10.2 ft). Ajustar su ruido, su verosimilitud y su número de partículas es la mejora más probable. Es la opción B que quedó sin probar.
- **Revisar si el plano falla en pozos aislados.** El público empeoró con el plano mientras el privado y la validación local mejoraron. Habría que medir el error del plano por distancia al vecino más cercano y, si lo confirma, combinarlo con el IDW según la confianza.
- **Un tercer envío** (por ejemplo el voting RF + HGB o la línea base) para tener más puntos en la tabla local contra leaderboard y poder juzgar mejor cuánto confiar en la validación.
- **Validación más estricta.** `GroupKFold` por pozo deja pozos vecinos en entrenamiento y typewells compartidos entre particiones. Si el test está más aislado, la estimación local es optimista. Alternativa: agrupar por zona espacial o por typewell.
- **Ajuste de hiperparámetros** del RF y del HGB con búsqueda dentro de la validación.
- **Modelos secuenciales** (por ejemplo, un modelo de secuencia sobre GR) en lugar de ventanas manuales; no se exploraron.
- **Limitaciones actuales:** el muestreo a 1 de cada 20 filas pierde detalle fino; no se comprobó la estabilidad con otras semillas; el tiempo no se midió de forma controlada.


## 8. Equipo y uso de IA


**Uso de IA.** Se usó **Claude Code** (Anthropic) como mentor técnico, bajo reglas definidas en un archivo de instrucciones del proyecto:


**Cómo se verificó.** Las decisiones las tomó el equipo (modelo final, validación, qué experimentos mantener). El código se ejecutó y sus resultados se compararon contra la validación local; el mismo código de `src/` se usó en la libreta 03 y en la 04 y reprodujo 9.225 ft en ambas. Las predicciones se revisaron con aserciones de formato y se contrastaron en los 3 pozos visibles. Hubo errores de la IA que se detectaron y corrigieron: una libreta quedó sobrescrita por una versión vieja y el segundo envío repitió el puntaje del primero hasta que se encontró la causa; también una estimación errónea de la posición privada que el equipo corrigió con el dato real. Los puntajes de Kaggle salen de la API, no de la IA. Las observaciones de la libreta 04 están marcadas como redactadas con apoyo de IA y pendientes de revisión del equipo.


## 9. Cómo reproducirlo

**Requisitos.** Python 3.12 (lo fija `.python-version`), [uv](https://docs.astral.sh/uv/), una cuenta de Kaggle con las reglas de la competencia aceptadas, unos 1.2 GB libres para los datos y las credenciales de la API de Kaggle.

```bash
# 1. Clonar e instalar el entorno (crea .venv con las versiones de uv.lock)
git clone https://github.com/rgperalta04/ROGII.git
cd ROGII
uv sync

# 2. Credenciales de Kaggle (nunca se suben al repositorio)
#    Crea el token en kaggle.com > Settings > API y guárdalo en ~/.kaggle/
#    (kaggle.json con permisos 600, o ~/.kaggle/access_token).
chmod 600 ~/.kaggle/kaggle.json

# 3. Descargar los datos a datos/ (no sobrescribe si ya existen)
uv run python datos/descargar.py

# 4. Ejecutar las libretas en orden
uv run jupyter lab
#    libretas/01-exploracion.ipynb
#    libretas/02-validacion-y-linea-base.ipynb
#    libretas/03-modelos.ipynb
#    libretas/04-envio-final.ipynb
```

- El código reutilizable está en `src/atributos.py` y `src/validacion.py`; las libretas lo importan.
- **Salida:** la libreta 04 genera `datos/submission.csv` (14,151 filas, el orden de `sample_submission.csv`) y comprueba el formato.
- La libreta 04 también se ejecuta en Kaggle sin internet: detecta `/kaggle/input` e importa `atributos.py` y `validacion.py` desde un dataset privado con esos dos archivos.
- La competencia solo recibe notebooks. Para enviar: crear en Kaggle un dataset privado con `src/atributos.py` y `src/validacion.py`, importar la libreta 04, agregar como entradas los datos de la competencia y ese dataset, desactivar Internet, ejecutar con *Save & Run All* y enviar `submission.csv` desde la versión guardada.
- Semillas: 42 en la partición, el modelo y el filtro (por pozo, con `zlib.crc32` del id).



## Estructura del repositorio

```text
├── README.md
├── pyproject.toml / uv.lock / .python-version
├── datos/descargar.py        # los datos descargados no se versionan
├── libretas/                 # 01 exploración, 02 validación y línea base, 03 modelos, 04 envío final
├── src/                      # atributos.py, validacion.py
├── experimentos.csv          # bitácora, un renglón por experimento
└── leaderboard/              # capturas 
```
