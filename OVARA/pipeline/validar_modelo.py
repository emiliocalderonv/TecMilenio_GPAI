"""
OVARA · Compuerta de calidad del MODELO REAL (prueba de regresión).

Se ejecuta en el CI y antes de cada despliegue:
  1. Verifica la integridad de los pesos (SHA-256 de cada archivo y huella del manifiesto).
  2. Analiza las imágenes de ejemplo con el modelo real.
  3. Prueba de regresión: compara contra el "archivo dorado" pipeline/referencia_ejemplos.json (probabilidades que
     dio la versión aprobada del modelo con estas mismas imágenes). La probabilidad no debe moverse más de
     --tolerancia. Además, la alerta debe ser idéntica a las predicciones validadas del conjunto de prueba
     (evidencias/referencia). Si algo cambió sin querer (pesos, preprocesamiento, librerías), falla.
  4. Mide aciertos contra la etiqueta real y la latencia.
Deja un reporte JSON y, en GitHub Actions, un resumen en la página de la ejecución.

Uso:
    python pipeline/validar_modelo.py --modelos modelos --salida resultados_validacion.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "backend"))


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verificar_integridad(modelos: Path, huella_esperada: str | None) -> dict:
    malos = []
    for linea in (modelos / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h, nombre = linea.split(maxsplit=1)
        if sha256(modelos / nombre) != h:
            malos.append(nombre)
    huella = sha256(modelos / "SHA256SUMS.txt")
    return {"archivos_ok": not malos, "archivos_alterados": malos, "huella_manifiesto": huella,
            "huella_coincide": huella_esperada is None or huella == huella_esperada}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", type=Path, default=RAIZ / "modelos")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados_validacion.json")
    # Tolerancia medida: entre CPUs distintas (equipo de desarrollo vs servidores de GitHub) la U-Net puede mover la
    # máscara un píxel y el recorte cambia un poco; la probabilidad varió hasta 0.018. Por eso ±0.03; la alerta
    # (lo que ve el médico) debe ser idéntica.
    ap.add_argument("--tolerancia", type=float, default=0.03)
    ap.add_argument("--aciertos_min", type=int, default=15, help="aciertos mínimos sobre las 16 imágenes de ejemplo")
    ap.add_argument("--huella", default=os.getenv("OVARA_MODELO_HUELLA"), help="SHA-256 esperado de SHA256SUMS.txt")
    ap.add_argument("--crear_dorado", action="store_true", help="(re)genera pipeline/referencia_ejemplos.json con este modelo")
    a = ap.parse_args()

    integ = verificar_integridad(a.modelos, a.huella)
    from app.inferencia import MotorOVARA
    t0 = time.perf_counter()
    motor = MotorOVARA(a.modelos)
    t_carga = time.perf_counter() - t0

    with (RAIZ / "evidencias" / "referencia" / "predicciones_validadas.csv").open(encoding="utf-8") as f:
        ref = {r["archivo"]: r for r in csv.DictReader(f)}
    with (RAIZ / "ejemplos" / "etiquetas.csv").open(encoding="utf-8") as f:
        etiquetas = list(csv.DictReader(f))

    dorado_ruta = RAIZ / "pipeline" / "referencia_ejemplos.json"
    dorado = {} if a.crear_dorado else json.loads(dorado_ruta.read_text(encoding="utf-8"))["probabilidades"]
    casos, lat = [], []
    for e in etiquetas:
        img = Image.open(RAIZ / "ejemplos" / e["archivo"])
        t = time.perf_counter()
        r = motor.analizar(img, con_gradcam=False)
        lat.append(time.perf_counter() - t)
        p_ref = dorado.get(e["archivo"], r["probabilidad"])
        casos.append({"archivo": e["archivo"], "endometrioma": int(e["endometrioma"]), "prob": r["probabilidad"],
                      "prob_referencia": p_ref, "diferencia": round(abs(r["probabilidad"] - p_ref), 4),
                      "alerta": int(r["alerta"]), "alerta_referencia": int(ref[e["archivo"]]["alerta"]),
                      "acierto": int(r["alerta"]) == int(e["endometrioma"])})
    if a.crear_dorado:
        dorado_ruta.write_text(json.dumps({"version_modelo": motor.cfg.get("version"), "huella_manifiesto": integ["huella_manifiesto"],
                                           "probabilidades": {c["archivo"]: c["prob"] for c in casos}}, indent=2), encoding="utf-8")
        print(f"Archivo dorado guardado en {dorado_ruta}")
    dif_max = max(c["diferencia"] for c in casos)
    alertas_iguales = all(c["alerta"] == c["alerta_referencia"] for c in casos)
    aciertos = sum(c["acierto"] for c in casos)
    lat_sorted = sorted(lat)
    reporte = {
        "version_modelo": motor.cfg.get("version"), "umbral": motor.umbral, "redes": len(motor.clasificadores),
        "integridad": integ, "segundos_carga": round(t_carga, 2),
        "casos": len(casos), "aciertos": aciertos, "dif_prob_max": dif_max, "alertas_identicas_a_referencia": alertas_iguales,
        "latencia_p50_s": round(lat_sorted[len(lat) // 2], 3), "latencia_max_s": round(lat_sorted[-1], 3),
        "metricas_validacion": motor.cfg.get("metricas_validacion"), "detalle": casos,
    }
    compuertas = {
        "Integridad de los pesos (SHA-256)": integ["archivos_ok"] and integ["huella_coincide"],
        f"Probabilidades dentro de ±{a.tolerancia} del archivo dorado": dif_max <= a.tolerancia,
        "Alertas idénticas a las predicciones validadas": alertas_iguales,
        f"Aciertos ≥ {a.aciertos_min} de {len(casos)}": aciertos >= a.aciertos_min,
    }
    reporte["compuertas"] = compuertas
    reporte["aprobado"] = all(compuertas.values())
    a.salida.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    lineas = [f"### Compuerta de calidad del modelo {reporte['version_modelo']}", "",
              "| Verificación | Resultado |", "|---|---|"]
    lineas += [f"| {k} | {'✅' if v else '❌'} |" for k, v in compuertas.items()]
    lineas += ["", f"Aciertos: **{aciertos}/{len(casos)}** · diferencia máxima de probabilidad: **{dif_max}** · "
                   f"latencia p50: **{reporte['latencia_p50_s']} s** · huella del manifiesto: `{integ['huella_manifiesto'][:16]}…`"]
    texto = "\n".join(lineas)
    print(texto)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(texto + "\n")
    sys.exit(0 if reporte["aprobado"] else 1)


if __name__ == "__main__":
    main()
