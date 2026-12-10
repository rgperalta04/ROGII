"""Características del modelo final: filtro de partículas, pozos vecinos, GR y typewell.

Es el código de la libreta 03 reunido para entrenar y predecir en la libreta 04.
Se importa con la carpeta src/ en sys.path (también funciona en Kaggle).
"""

import zlib

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from validacion import SEMILLA, indice_ps

PASO = 20                                   # se modela 1 de cada 20 filas
DESPL = [-20, -10, -5, 0, 5, 10, 20]        # TVT hipotéticas respecto a PS (ft)
N_CANDIDATOS, N_VECINOS = 40, 6

COLUMNAS_MODELO = (
    ["d", "dz", "dx", "dy", "largo", "pendiente", "extrapol", "vecinos",
     "dist1", "n_pozos", "desacuerdo", "un_lado", "error_prefijo",
     "gr_11", "gr_51", "gr_201", "gr_std51", "gr_falta"]
    + [f"tw_{o:+d}" for o in DESPL] + ["tw_vecinos", "particulas"]
)


def leer_typewell(ruta):
    t = pd.read_csv(ruta).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    return t["TVT"].to_numpy(), t["GR"].to_numpy()


def rejilla(pozo):
    """(fila PS, filas muestreadas antes de PS, filas muestreadas desde PS)."""
    i = indice_ps(pozo)
    post = np.unique(np.append(np.arange(i + PASO - 1, len(pozo), PASO), len(pozo) - 1))
    return i, np.arange(max(0, i - 2000), i, PASO), post


def a_todas_las_filas(pozo, valores):
    """Interpola el delta de la rejilla a todas las filas desde PS (delta = 0 en PS)."""
    i, _, post = rejilla(pozo)
    return np.interp(np.arange(i, len(pozo)), np.concatenate([[i - 1], post]),
                     np.concatenate([[0.0], valores]))


def pendiente_previa(vista, i):
    previo = vista.iloc[max(0, i - 500):i]
    return np.polyfit(previo["MD"], previo["TVT_input"] + previo["Z"], 1)[0]


def filtro_particulas(vista, tw, semilla, n=500, paso=5):
    """Delta de TVT desde PS estimado siguiendo 500 hipótesis a lo largo del pozo."""
    tw_tvt, tw_gr = tw
    i = indice_ps(vista)
    md, z, tvt_in = (vista[c].to_numpy() for c in ["MD", "Z", "TVT_input"])
    gr = vista["GR"].rolling(paso, min_periods=1, center=True).mean().to_numpy()
    m = pendiente_previa(vista, i)
    resid = vista["GR"].to_numpy()[:i] - np.interp(tvt_in[:i], tw_tvt, tw_gr)
    sigma = np.clip(np.nanstd(resid), 10, 40) if np.isfinite(resid).any() else 25.0

    azar = np.random.default_rng(semilla)
    u = tvt_in[i - 1] + z[i - 1] + azar.normal(0, 0.5, n)
    r = m + azar.normal(0, 0.005, n)
    peso = np.full(n, 1 / n)
    filas = np.unique(np.append(np.arange(i, len(vista), paso), len(vista) - 1))
    salida, anterior = np.empty(len(filas)), md[i - 1]
    for k, f in enumerate(filas):
        dm, anterior = md[f] - anterior, md[f]
        r = r + azar.normal(0, 0.002, n)
        u = u + r * dm + azar.normal(0, 0.3, n)
        if np.isfinite(gr[f]):
            error = (gr[f] - np.interp(u - z[f], tw_tvt, tw_gr)) / sigma
            logv = -0.25 * error ** 2
            peso = peso * np.exp(logv - logv.max())
            peso /= peso.sum()
        salida[k] = peso @ u
        if 1 / np.sum(peso ** 2) < n / 2:
            pos = (azar.random() + np.arange(n)) / n
            elegidas = np.minimum(np.searchsorted(np.cumsum(peso), pos), n - 1)
            u, r, peso = u[elegidas], r[elegidas], np.full(n, 1 / n)
    return np.interp(np.arange(i, len(vista)), filas, salida - z[filas]) - tvt_in[i - 1]


class Vecinos:
    """Superficie geológica (tope BUDA) de los pozos de entrenamiento."""

    def __init__(self, pozos_entrenamiento, paso=100):
        self.ids = np.array(list(pozos_entrenamiento))
        self.puntos = [pozos_entrenamiento[w].iloc[::paso][["X", "Y", "BUDA"]].dropna().to_numpy()
                       for w in self.ids]
        self.arboles = [KDTree(p[:, :2]) for p in self.puntos]
        self.centros = np.array([p[:, :2].mean(axis=0) for p in self.puntos])

    def rasgos(self, pozo_id, vista, excluir=frozenset()):
        """Estimación y confianza. Nunca usa el propio pozo ni los de `excluir`."""
        i, prefijo, post = rejilla(vista)
        filas = np.concatenate([prefijo, [i - 1], post])
        xy = vista[["X", "Y"]].to_numpy()[filas]
        orden = np.argsort(np.hypot(*(self.centros - xy.mean(axis=0)).T))
        prohibidos = set(excluir) | {pozo_id}
        cercanos = [j for j in orden if self.ids[j] not in prohibidos][:N_CANDIDATOS]

        D = np.empty((len(filas), len(cercanos)))
        V, UX, UY = np.empty_like(D), np.empty_like(D), np.empty_like(D)
        for c, j in enumerate(cercanos):          # punto más cercano de cada pozo
            dist, pos = self.arboles[j].query(xy, k=1)
            p = self.puntos[j][pos[:, 0]]
            D[:, c], V[:, c] = dist[:, 0], p[:, 2]
            norma = np.maximum(dist[:, 0], 1.0)
            UX[:, c], UY[:, c] = (p[:, 0] - xy[:, 0]) / norma, (p[:, 1] - xy[:, 1]) / norma

        sel = np.argsort(D, axis=1)[:, :N_VECINOS]
        d, v = np.take_along_axis(D, sel, 1), np.take_along_axis(V, sel, 1)
        peso = 1 / np.maximum(d, 1.0) ** 2
        peso /= peso.sum(1, keepdims=True)
        s = (peso * v).sum(1)

        z, tvt_in = vista["Z"].to_numpy(), vista["TVT_input"].to_numpy()
        p = len(prefijo)
        est = -(z[filas] - z[i - 1]) + (s - s[p])
        error_prefijo = np.sqrt(np.mean((tvt_in[i - 1] + est[:p] - tvt_in[prefijo]) ** 2))
        cambio = v - V[p][sel]
        media = (peso * cambio).sum(1)
        ux, uy = np.take_along_axis(UX, sel, 1), np.take_along_axis(UY, sel, 1)
        q = slice(p + 1, None)
        return {
            "vecinos": est[q],
            "dist1": d[q, 0],
            "n_pozos": (D < 1000).sum(1)[q],
            "desacuerdo": np.sqrt((peso * (cambio - media[:, None]) ** 2).sum(1))[q],
            "un_lado": np.hypot((peso * ux).sum(1), (peso * uy).sum(1))[q],
            "error_prefijo": np.full(len(post), error_prefijo),
        }


def delta_particulas(pozo_id, vista, tw):
    """Filtro de partículas con una semilla fija para cada pozo."""
    return filtro_particulas(vista, tw, SEMILLA + zlib.crc32(pozo_id.encode()))


def rasgos_pozo(pozo_id, vista, tw, vecinos, particulas, excluir=frozenset()):
    """Tabla de características (una fila por punto de la rejilla tras PS).

    `vista` debe contener solo columnas disponibles en test.
    """
    i, _, post = rejilla(vista)
    md, x, y, z, tvt_in = (vista[c].to_numpy() for c in ["MD", "X", "Y", "Z", "TVT_input"])
    m = pendiente_previa(vista, i)
    tvt_ps, dist = tvt_in[i - 1], md[post] - md[i - 1]
    gr = vista["GR"].interpolate(limit_direction="both")

    f = {"d": dist, "dz": z[post] - z[i - 1], "dx": x[post] - x[i - 1], "dy": y[post] - y[i - 1],
         "largo": np.full(len(post), len(vista) - i),
         "pendiente": np.full(len(post), m), "extrapol": m * dist - (z[post] - z[i - 1])}
    for v in [11, 51, 201]:
        f[f"gr_{v}"] = gr.rolling(v, min_periods=1, center=True).mean().to_numpy()[post]
    f["gr_std51"] = gr.rolling(51, min_periods=2, center=True).std().to_numpy()[post]
    f["gr_falta"] = vista["GR"].isna().rolling(51, min_periods=1, center=True).mean().to_numpy()[post]
    tw_tvt, tw_gr = tw
    for o in DESPL:
        f[f"tw_{o:+d}"] = f["gr_11"] - np.interp(tvt_ps + o, tw_tvt, tw_gr)
    f["particulas"] = particulas[post - i]
    f.update(vecinos.rasgos(pozo_id, vista, excluir))
    f["tw_vecinos"] = f["gr_11"] - np.interp(tvt_ps + f["vecinos"], tw_tvt, tw_gr)
    return pd.DataFrame(f)[COLUMNAS_MODELO].astype("float32")


class VecinosPlano(Vecinos):
    """Estima la superficie ajustando un plano inclinado a los pozos cercanos.

    S = a + b·dx + c·dy, por mínimos cuadrados ponderados, con 3 puntos de cada uno
    de los N_VECINOS pozos más cercanos (el más próximo y otros a ±salto_ft).
    La regularización sobre b y c evita planos extremos con puntos casi alineados.
    """

    def __init__(self, pozos_entrenamiento, paso=20, salto_ft=500, suavizado_ft=100, regularizacion=0.01):
        super().__init__(pozos_entrenamiento, paso)
        self.salto = salto_ft // paso
        self.suavizado, self.regularizacion = suavizado_ft, regularizacion

    def rasgos(self, pozo_id, vista, excluir=frozenset()):
        """Devuelve la estimación del plano y su error en el tramo anterior a PS."""
        i, prefijo, post = rejilla(vista)
        filas = np.concatenate([prefijo, [i - 1], post])
        xy = vista[["X", "Y"]].to_numpy()[filas]
        orden = np.argsort(np.hypot(*(self.centros - xy.mean(axis=0)).T))
        prohibidos = set(excluir) | {pozo_id}
        cercanos = [j for j in orden if self.ids[j] not in prohibidos][:N_CANDIDATOS]
        D = np.empty((len(filas), len(cercanos)))
        P = np.empty(D.shape, dtype=int)
        for c, j in enumerate(cercanos):
            dist, pos = self.arboles[j].query(xy, k=1)
            D[:, c], P[:, c] = dist[:, 0], pos[:, 0]
        sel = np.argsort(D, axis=1)[:, :N_VECINOS]

        muestras = np.empty((len(filas), N_VECINOS, 3, 3))   # (punto, pozo, desplazamiento, x/y/tope)
        pos_sel = np.take_along_axis(P, sel, 1)
        for c in np.unique(sel):
            puntos = self.puntos[cercanos[c]]
            fila, vecino = np.nonzero(sel == c)
            for k, salto in enumerate([-self.salto, 0, self.salto]):
                muestras[fila, vecino, k] = puntos[np.clip(pos_sel[fila, vecino] + salto, 0, len(puntos) - 1)]
        m = muestras.reshape(len(filas), -1, 3)

        dx = (m[:, :, 0] - xy[:, None, 0]) / 1000          # en miles de pies
        dy = (m[:, :, 1] - xy[:, None, 1]) / 1000
        peso = 1 / (dx ** 2 + dy ** 2 + (self.suavizado / 1000) ** 2)
        peso /= peso.sum(1, keepdims=True)
        A = np.stack([np.ones_like(dx), dx, dy], axis=2)
        normal = np.einsum("nki,nk,nkj->nij", A, peso, A) + np.diag([0.0, self.regularizacion, self.regularizacion])
        lado = np.einsum("nki,nk,nk->ni", A, peso, m[:, :, 2])
        s = np.linalg.solve(normal, lado[:, :, None])[:, 0, 0]

        z, tvt_in = vista["Z"].to_numpy(), vista["TVT_input"].to_numpy()
        p = len(prefijo)
        est = -(z[filas] - z[i - 1]) + (s - s[p])
        error = np.sqrt(np.mean((tvt_in[i - 1] + est[:p] - tvt_in[prefijo]) ** 2))
        return {"plano": est[p + 1:], "error_plano": np.full(len(post), error)}


# Modelo del segundo envío: vecinos densos (20 ft) más la estimación del plano
COLUMNAS_FINALES = COLUMNAS_MODELO + ["plano", "error_plano"]


def rasgos_finales(pozo_id, vista, tw, vecinos, plano, particulas, excluir=frozenset()):
    tabla = rasgos_pozo(pozo_id, vista, tw, vecinos, particulas, excluir)
    extra = plano.rasgos(pozo_id, vista, excluir)
    return tabla.assign(**{k: v.astype("float32") for k, v in extra.items()})[COLUMNAS_FINALES]
