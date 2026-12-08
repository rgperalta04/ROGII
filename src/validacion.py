"""Carga de pozos, particiones, métrica y bitácora.

Lo usan las libretas 02, 03 y 04 para que todos los experimentos se midan igual.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

# Columnas del pozo horizontal que también existen en test
COLUMNAS_TEST = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
N_PARTICIONES = 5
SEMILLA = 42


def cargar_pozos(carpeta_datos, excluir_test_visible=True):
    """Devuelve {id: DataFrame} con los pozos de entrenamiento.

    Por defecto excluye los pozos que también aparecen en test/.
    """
    carpeta = Path(carpeta_datos)
    sufijo = "__horizontal_well.csv"
    visibles = {r.name.removesuffix(sufijo) for r in (carpeta / "test").glob("*" + sufijo)}
    pozos = {}
    for ruta in sorted((carpeta / "train").glob("*" + sufijo)):
        pozo = ruta.name.removesuffix(sufijo)
        if not (excluir_test_visible and pozo in visibles):
            pozos[pozo] = pd.read_csv(ruta)
    if not pozos:
        raise FileNotFoundError(f"No hay pozos en {carpeta / 'train'}: ejecuta datos/descargar.py")
    return pozos


def indice_ps(pozo):
    """Posición de la primera fila a predecir (primer TVT_input vacío)."""
    vacio = pozo["TVT_input"].isna().to_numpy()
    if not vacio.any():
        raise ValueError("El pozo no tiene filas por predecir")
    return int(vacio.argmax())


def crear_particiones(ids, n=N_PARTICIONES, semilla=SEMILLA):
    """GroupKFold por pozo: devuelve {id: número de partición}."""
    ids = np.array(sorted(ids))
    separador = GroupKFold(n_splits=n, shuffle=True, random_state=semilla)
    particion = {}
    for k, (_, valid) in enumerate(separador.split(ids, groups=ids)):
        particion.update({pozo: k for pozo in ids[valid]})
    return particion


def evaluar(pozos, particion, ajustar, predecir):
    """Validación cruzada sobre el tramo posterior a PS.

    ajustar(pozos_entrenamiento) -> estado
    predecir(estado, vista) -> TVT para las filas desde PS hasta el final

    `vista` contiene solo las columnas que existen en test, así que el modelo
    no puede leer TVT ni los topes del pozo que está prediciendo.

    Devuelve (tabla por pozo, errores {id: predicción - real}).
    """
    filas, errores = [], {}
    for k in sorted(set(particion.values())):
        entrenamiento = {w: d for w, d in pozos.items() if particion[w] != k}
        estado = ajustar(entrenamiento)
        for w, d in pozos.items():
            if particion[w] != k:
                continue
            i = indice_ps(d)
            pred = np.asarray(predecir(estado, d[COLUMNAS_TEST].copy()), dtype=float)
            real = d["TVT"].to_numpy()[i:]
            if pred.shape != real.shape or not np.isfinite(pred).all():
                raise ValueError(f"Predicción inválida en el pozo {w}")
            error = pred - real
            errores[w] = error
            filas.append({"pozo": w, "particion": k, "n": len(error),
                          "sse": float(np.sum(error ** 2)),
                          "rmse": float(np.sqrt(np.mean(error ** 2)))})
    return pd.DataFrame(filas).set_index("pozo"), errores


def rmse_agrupado(tabla):
    """Métrica oficial: RMSE sobre todos los puntos predichos juntos."""
    return float(np.sqrt(tabla["sse"].sum() / tabla["n"].sum()))


def resumen(tabla):
    por_particion = tabla.groupby("particion").apply(rmse_agrupado, include_groups=False)
    return {
        "rmse_agrupado": rmse_agrupado(tabla),
        "media_particiones": float(por_particion.mean()),
        "desv_particiones": float(por_particion.std()),
        "mediana_por_pozo": float(tabla["rmse"].median()),
    }


def registrar_experimento(ruta, fila):
    """Agrega un renglón a la bitácora; si el id ya existe, lo reemplaza."""
    ruta = Path(ruta)
    nueva = pd.DataFrame([fila])
    if ruta.exists():
        previa = pd.read_csv(ruta, dtype=str)
        nueva = pd.concat([previa[previa["id"] != fila["id"]], nueva.astype(str)])
    nueva.sort_values("id").to_csv(ruta, index=False)
