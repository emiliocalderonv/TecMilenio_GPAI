"""
OVARA · Valida un archivo de estado deseado (despliegue/<entorno>.env) antes de aplicarlo (GitOps).

Comprueba que estén todas las claves, que las imágenes apunten al registro del proyecto con una etiqueta fija
(nunca "latest") y que el modelo tenga URL de Release y huella SHA-256. Opcionalmente exporta las variables
al entorno de GitHub Actions ($GITHUB_ENV).

Uso:
    python pipeline/validar_estado.py despliegue/produccion.env [--exportar]
    python pipeline/validar_estado.py despliegue/staging.env --solo_modelo --exportar   (staging fija solo el modelo)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

REQUERIDAS = {
    "OVARA_VERSION_APP": r"^\d+\.\d+\.\d+$",
    "OVARA_IMAGEN_BACKEND": r"^ghcr\.io/[a-z0-9_.-]+/ovara-backend:(?!latest$)[A-Za-z0-9_.-]+$",
    "OVARA_IMAGEN_FRONTEND": r"^ghcr\.io/[a-z0-9_.-]+/ovara-frontend:(?!latest$)[A-Za-z0-9_.-]+$",
    "OVARA_MODELO_VERSION": r"^\d+\.\d+\.\d+$",
    "OVARA_MODELO_URL": r"^https://github\.com/[^/]+/[^/]+/releases/download/[^/]+/[^/]+\.zip$",
    "OVARA_MODELO_HUELLA": r"^[0-9a-f]{64}$",
}


def leer(ruta: Path) -> dict:
    datos = {}
    for n, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), 1):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if "=" not in linea:
            raise SystemExit(f"✗ línea {n} sin formato CLAVE=valor: {linea}")
        k, v = linea.split("=", 1)
        datos[k.strip()] = v.strip()
    return datos


def main():
    ruta = Path(sys.argv[1])
    datos = leer(ruta)
    errores = []
    claves = {k: v for k, v in REQUERIDAS.items() if k.startswith("OVARA_MODELO")} if "--solo_modelo" in sys.argv else REQUERIDAS
    for k, patron in claves.items():
        if k not in datos:
            errores.append(f"falta {k}")
        elif not re.match(patron, datos[k]):
            errores.append(f"{k} con formato inválido: {datos[k]}")
    if errores:
        print("✗ Estado deseado inválido:\n  - " + "\n  - ".join(errores))
        sys.exit(1)
    print(f"✓ Estado deseado válido ({ruta.name}):")
    for k in claves:
        print(f"    {k} = {datos[k]}")
    if "--exportar" in sys.argv and os.getenv("GITHUB_ENV"):
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in datos.items())
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(f"### Estado deseado · `{ruta}`\n\n| Clave | Valor |\n|---|---|\n")
            f.writelines(f"| {k} | `{datos[k]}` |\n" for k in claves)


if __name__ == "__main__":
    main()
