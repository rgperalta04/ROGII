"""Descarga los datos de la competencia ROGII con la API de Kaggle.

Uso (desde la raíz del proyecto):
    uv run python datos/descargar.py

Requiere credenciales de Kaggle en ~/.kaggle/ y haber aceptado las reglas
de la competencia en la web.
"""

import sys
import zipfile
from pathlib import Path

COMPETENCIA = "rogii-wellbore-geology-prediction"
CARPETA_DATOS = Path(__file__).resolve().parent


def hay_datos() -> bool:
    """True si en datos/ hay algo además de este script (y archivos ocultos)."""
    return any(
        p.name != Path(__file__).name and not p.name.startswith(".")
        for p in CARPETA_DATOS.iterdir()
    )


def main() -> None:
    if hay_datos():
        print(f"Ya hay contenido en {CARPETA_DATOS}; no se sobrescribe nada.")
        print("Si quieres descargar de nuevo, vacía la carpeta manualmente.")
        return

    try:
        # Importar `kaggle` autentica automáticamente con las credenciales locales
        from kaggle import api

        api.competition_download_files(COMPETENCIA, path=str(CARPETA_DATOS), quiet=False)
    except Exception as error:
        sys.exit(
            f"Falló la descarga: {error}\n"
            "401: credenciales inválidas, genera un token nuevo en Kaggle.\n"
            "403: no has aceptado las reglas de la competencia."
        )

    ruta_zip = CARPETA_DATOS / f"{COMPETENCIA}.zip"
    with zipfile.ZipFile(ruta_zip) as archivo:
        archivo.extractall(CARPETA_DATOS)
    ruta_zip.unlink()  # se borra el zip recién descargado para ahorrar disco
    print(f"Datos descomprimidos en {CARPETA_DATOS}")


if __name__ == "__main__":
    main()
