"""
OVARA · Detección de deriva de datos (data drift) y de predicción.

Estrategias implementadas:
  1. PSI (Population Stability Index) por característica de la imagen (brillo, contraste, saturación,
     nitidez, área de la lesión) contra la distribución de referencia del entrenamiento.
       PSI < 0.10 estable · 0.10–0.25 advertencia · > 0.25 deriva significativa.
  2. Prueba de Kolmogorov–Smirnov (dos muestras) como confirmación estadística (p-valor).
  3. Deriva de predicción: tasa de alertas de la ventana contra la esperada, con intervalo binomial
     (no necesita etiquetas, por eso es la señal más temprana).
  4. Guardia fuera de distribución (OOD): límites por característica (percentiles 0.5–99.5 del
     entrenamiento) que el backend usa para marcar imágenes como "no concluyentes".

Uso para construir la referencia (una vez por versión del modelo):
    python deriva.py --referencia --modelos ../modelos --imagenes <dir> --lista train_cls.txt --n 240
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

AQUI = Path(__file__).resolve().parent
ARCHIVO_REFERENCIA = AQUI / "referencia_deriva.json"
CARACTERISTICAS = ["brillo", "contraste", "saturacion", "nitidez", "area_lesion"]


def psi(referencia_cuantiles: list[float], muestra: np.ndarray, eps: float = 1e-4) -> float:
    """PSI usando como cortes los deciles de la referencia (cada bin esperado = 10 %)."""
    cortes = np.array(referencia_cuantiles)
    n_bins = len(cortes) + 1
    idx = np.searchsorted(cortes, muestra, side="right")
    obs = np.bincount(idx, minlength=n_bins) / max(1, len(muestra))
    esp = np.full(n_bins, 1 / n_bins)
    obs = np.clip(obs, eps, None)
    return float(np.sum((obs - esp) * np.log(obs / esp)))


def evaluar_deriva(ref: dict, muestras: list[dict]) -> dict:
    """Devuelve PSI y p-valor KS por característica para una ventana de eventos."""
    out = {}
    for c in CARACTERISTICAS:
        vals = np.array([m[c] for m in muestras if m.get(c) is not None], dtype=float)
        if len(vals) < 5 or c not in ref["caracteristicas"]:
            continue
        r = ref["caracteristicas"][c]
        out[c] = {"psi": round(psi(r["deciles"], vals), 4),
                  "ks_p": float(ks_2samp(vals, np.array(r["muestra"])).pvalue),
                  "media": round(float(vals.mean()), 4), "media_ref": r["media"]}
    return out


def deriva_prediccion(n: int, alertas: int, tasa_ref: float, p_valor: float = 0.01) -> dict:
    """Prueba binomial aproximada (normal) de la tasa de alertas observada vs la de referencia."""
    if n == 0:
        return {"tasa": None, "z": 0.0, "significativa": False}
    tasa = alertas / n
    se = math.sqrt(tasa_ref * (1 - tasa_ref) / n)
    z = (tasa - tasa_ref) / se if se else 0.0
    critico = 2.576 if p_valor <= 0.01 else 1.96
    return {"tasa": round(tasa, 4), "z": round(z, 2), "significativa": abs(z) > critico}


def cargar_referencia(ruta: Path = ARCHIVO_REFERENCIA) -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def limites_ood(ref: dict) -> dict:
    """Límites para la guardia fuera de distribución (los usa POST /admin/guardia)."""
    return {c: ref["caracteristicas"][c]["limites_ood"] for c in ("brillo", "contraste", "saturacion", "nitidez")}


# ------------------------------------------------------------------------------------------------ construcción de la referencia
def construir_referencia(modelos: Path, imagenes: Path, lista: Path, n: int, semilla: int = 3) -> dict:
    sys.path.insert(0, str(AQUI.parent / "backend"))
    from PIL import Image
    from app.inferencia import MotorOVARA

    motor = MotorOVARA(modelos)
    filas = [l.split() for l in lista.read_text().splitlines()
             if len(l.split()) == 2 and (imagenes / l.split()[0]).exists()]
    random.Random(semilla).shuffle(filas)
    filas = filas[:n]
    feats = {c: [] for c in CARACTERISTICAS}
    probs, alertas = [], 0
    for i, (archivo, _clase) in enumerate(filas, 1):
        r = motor.analizar(Image.open(imagenes / archivo), False)
        for c in CARACTERISTICAS:
            feats[c].append(float(r["caracteristicas"][c]))
        probs.append(r["probabilidad"]); alertas += int(r["alerta"])
        if i % 20 == 0:
            print(f"  {i}/{len(filas)}", flush=True)
    ref = {"version_modelo": motor.cfg.get("version"), "n": len(filas), "origen": str(lista.name),
           "tasa_alertas": round(alertas / len(filas), 4),
           "probabilidad": {"deciles": np.quantile(probs, np.linspace(0.1, 0.9, 9)).round(4).tolist(),
                            "muestra": np.round(probs, 4).tolist()},
           "caracteristicas": {}}
    for c, v in feats.items():
        v = np.array(v)
        ref["caracteristicas"][c] = {
            "media": round(float(v.mean()), 4), "desv": round(float(v.std()), 4),
            "deciles": np.quantile(v, np.linspace(0.1, 0.9, 9)).round(5).tolist(),
            "limites_ood": [round(float(np.quantile(v, 0.005)) * 0.9, 4), round(float(np.quantile(v, 0.995)) * 1.1, 4)],
            "muestra": np.round(v, 5).tolist()}
    return ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--referencia", action="store_true", help="construir referencia_deriva.json")
    ap.add_argument("--modelos", type=Path, default=AQUI.parent / "modelos")
    ap.add_argument("--imagenes", type=Path, required=True)
    ap.add_argument("--lista", type=Path, required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--salida", type=Path, default=ARCHIVO_REFERENCIA)
    a = ap.parse_args()
    ref = construir_referencia(a.modelos, a.imagenes, a.lista, a.n)
    a.salida.write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    print(f"Referencia guardada en {a.salida} · tasa de alertas {ref['tasa_alertas']}")
