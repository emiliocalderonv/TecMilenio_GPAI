"""
OVARA · Simulación de incidentes de punta a punta (game day).

Levanta el backend real, el monitor, los runbooks y el tráfico clínico simulado, y ejecuta:

  Línea base    tráfico normal con la versión estable 1.0.0
  INC-A         despliegue de una versión degradada (1.1.0-candidata): pérdida de precisión
                → deriva de predicción + caída de precisión → RB-01 → rollback automático
  INC-B         instancia degradada: +4 s de latencia en cada análisis
                → consumo rápido del presupuesto de latencia → RB-02 → reemplazo azul/verde
  INC-C         una clínica envía imágenes de otra modalidad (CEUS con contraste)
                → deriva de datos (PSI/KS) → RB-03 → guardia OOD + solicitud de reentrenamiento

Todo queda en MLflow (experimentos OVARA-Monitoreo, OVARA-Runbooks, OVARA-Produccion-Trazas,
OVARA-Solicitudes-Reentrenamiento y el registro OVARA-endometrioma) y en la carpeta de salida.

    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000 &
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python simular_incidentes.py \
        --versiones ../modelos_versiones --datos2d <OTU_2d> --datos3d <OTU_3d>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import requests

import dashboard
import deriva
import registrar_modelo as reg
from instancias import GestorInstancias
from monitor import Monitor
from respuestas import Respuestas
from runbooks import EjecutorRunbooks
from simulador_trafico import Trafico, cargar_lista

AQUI = Path(__file__).resolve().parent
TOKEN = os.getenv("OVARA_ADMIN_TOKEN", "token-simulacion")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versiones", type=Path, required=True, help="carpeta con v1.0.0/ y v1.1.0/")
    ap.add_argument("--datos2d", type=Path, required=True)
    ap.add_argument("--datos3d", type=Path, required=True)
    ap.add_argument("--salida", type=Path, default=AQUI / "salidas")
    ap.add_argument("--base_s", type=float, default=240)
    ap.add_argument("--rapido", action="store_true", help="duraciones cortas para probar el flujo")
    a = ap.parse_args()

    if a.salida.exists():
        shutil.rmtree(a.salida)
    a.salida.mkdir(parents=True)
    (a.salida / "capturas").mkdir()
    log_ev, etq = a.salida / "eventos_backend.jsonl", a.salida / "etiquetas.jsonl"
    ref = deriva.cargar_referencia()
    fases: list[dict] = []

    def marca(nombre, **datos):
        f = {"ts": time.time(), "fase": nombre, **datos}
        fases.append(f)
        with (a.salida / "fases.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(f, ensure_ascii=False, default=str) + "\n")
        print(f"\n=== {time.strftime('%H:%M:%S')} {nombre} {datos if datos else ''}", flush=True)

    # ---------------------------------------------------------------- registro de versiones
    v_estable = reg.registrar(a.versiones / "v1.0.0", "Versión estable validada (MMOTU test)")
    reg.promover(v_estable, "versión inicial en producción")
    v_cand = reg.registrar(a.versiones / "v1.1.0", "Candidata (degradada a propósito para la simulación)")

    # ---------------------------------------------------------------- servicio + monitoreo
    gestor = GestorInstancias(a.versiones, log_ev, TOKEN, salida_dir=a.salida / "backend",
                              entorno_extra={"OVARA_TRAZAS": "1", "OVARA_TRAZAS_MUESTREO": "0.3",
                                             "OVARA_TRAZAS_EXPERIMENTO": "OVARA-Produccion-Trazas",
                                             "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true", "OVARA_HILOS": "2"})
    print("Levantando backend v1.0.0 …", flush=True)
    gestor.iniciar("v1.0.0")
    resp = Respuestas(gestor, a.salida / "respuestas.jsonl", ref)
    mon: Monitor | None = None
    rbs = EjecutorRunbooks(lambda: mon, resp, gestor, a.salida / "runbooks.jsonl")
    mon = Monitor(lambda: gestor.url, log_ev, etq, a.salida, ref, intervalo=5, respuestas=resp,
                  ejecutor_runbooks=rbs, nombre_run=f"simulacion-{time.strftime('%Y%m%d-%H%M')}")
    mon.iniciar_run()
    mon.iniciar_en_hilo()

    d2, d3 = a.datos2d, a.datos3d
    normales = cargar_lista(d2 / "images", d2 / "val_cls.txt")
    ood = cargar_lista(d3 / "images", d3 / "val_cls.txt") + cargar_lista(d3 / "images", d3 / "train_cls.txt")
    traf = Trafico(lambda: gestor.url, normales, ood, etq, a.salida / "trafico.jsonl",
                   gradcam_fn=lambda: False, retraso_etiqueta_s=20)
    escala = 0.4 if a.rapido else 1.0

    def esperar_runbook(rb, limite):
        t0 = time.time()
        while time.time() - t0 < limite:
            e = [x for x in rbs.ejecuciones if x["runbook"] == rb]
            if e and e[-1]["fin"]:
                return e[-1]
            time.sleep(3)
        return None

    def captura(nombre):
        time.sleep(6)
        est = json.loads((a.salida / "estado.json").read_text(encoding="utf-8"))
        dashboard.png(est, a.salida / "capturas" / f"{nombre}.png")
        (a.salida / "capturas" / f"{nombre}.html").write_text(dashboard.pagina(est), encoding="utf-8")

    try:
        marca("linea_base")
        traf.iniciar()
        time.sleep(a.base_s * escala)
        captura("01_linea_base")

        # ------------------------------------------------------------ INC-A: modelo degradado
        marca("INC-A inicio", descripcion="Despliegue de la versión 1.1.0-candidata (degradada)")
        reg.promover(v_cand, "despliegue de candidata (simulación)")
        requests.post(gestor.url + "/admin/modelo", headers=gestor.cabeceras(),
                      json={"version": "v1.1.0", "motivo": "despliegue programado de la candidata"}, timeout=120)
        e = esperar_runbook("RB-01", 420 * max(escala, 0.6))
        marca("INC-A mitigado", runbook=e and e["resultado"])
        time.sleep(90 * escala)
        captura("02_incidente_A_modelo")

        # ------------------------------------------------------------ INC-B: latencia
        marca("INC-B inicio", descripcion="Instancia degradada: +4 s de latencia")
        requests.post(gestor.url + "/admin/caos", headers=gestor.cabeceras(), json={"latencia_ms": 4000}, timeout=10)
        e = esperar_runbook("RB-02", 360)
        marca("INC-B mitigado", runbook=e and e["resultado"])
        time.sleep(90 * escala)
        captura("03_incidente_B_latencia")

        # ------------------------------------------------------------ INC-C: deriva de datos
        marca("INC-C inicio", descripcion="60 % de imágenes CEUS (otra modalidad)")
        traf.set_escenario("mixto", 0.6)
        e = esperar_runbook("RB-03", 420)
        marca("INC-C mitigado", runbook=e and e["resultado"])
        time.sleep(60 * escala)
        captura("04_incidente_C_deriva")
        traf.set_escenario("normal")
        marca("fin_deriva")
        time.sleep(90 * escala)
        captura("05_final")
    finally:
        traf.detener()
        time.sleep(8)
        mon.detener()
        rbs.esperar(60)
        mon.ciclo()
        ruido = mon.cerrar_run()
        gestor.detener()

    resumen = resumir(a.salida, mon, rbs, fases, ruido)
    (a.salida / "resumen_simulacion.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2, default=str),
                                                      encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=2, default=str))


def resumir(salida: Path, mon, rbs, fases, ruido):
    """MTTD/MTTR por incidente y calidad confirmada por versión."""
    notifs = [json.loads(l) for l in (salida / "notificaciones.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (salida / "notificaciones.jsonl").exists() else []
    inicio = {f["fase"].split()[0]: f["ts"] for f in fases if f["fase"].endswith("inicio")}
    rb_de = {"INC-A": "RB-01", "INC-B": "RB-02", "INC-C": "RB-03"}
    incidentes = {}
    for inc, t0 in inicio.items():
        primera = next((n for n in notifs if n["ts"] >= t0 and n["tipo"] == "disparada"), None)
        ej = next((e for e in rbs.ejecuciones if e["runbook"] == rb_de[inc] and e["inicio"] >= t0), None)
        accion = next((p for p in (ej or {}).get("pasos", []) if p["paso"].startswith(("Ejecutar", "Reemplazar", "Activar"))), None)
        incidentes[inc] = {
            "primera_alerta": primera and {k: primera[k] for k in ("regla", "prioridad", "valor", "incidente")},
            "mttd_s_sim": round(primera["ts"] - t0, 1) if primera else None,
            "mttd_real_estimado_min": round((primera["ts"] - t0), 1) if primera else None,
            "accion_s_sim": round(accion["ts"] - t0, 1) if accion else None,
            "mttr_s_sim": round(ej["fin"] - t0, 1) if ej and ej["fin"] else None,
            "runbook": ej and {"id": ej["id"], "resultado": ej["resultado"], "pasos": len(ej["pasos"]),
                               "antes": ej.get("antes"), "despues": ej.get("despues")}}
    # calidad confirmada por versión (todos los casos con etiqueta)
    calidad = {}
    for v in sorted({e.get("version") for e in mon.eventos if e.get("version")}):
        c = [e for e in mon.eventos if e["ok"] and e.get("version") == v and e["rid"] in mon.etiquetas and not e.get("nc")]
        if not c:
            continue
        y = np.array([mon.etiquetas[e["rid"]] for e in c]); p = np.array([e["alerta"] for e in c])
        tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
        calidad[v] = {"casos": len(c), "positivos": int(y.sum()), "tp": tp, "fp": fp, "fn": fn,
                      "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
                      "tasa_alertas": round(float(p.mean()), 3)}
    lat = [e["lat"] for e in mon.eventos if e["ok"]]
    return {"fases": fases, "incidentes": incidentes, "calidad_por_version": calidad, "ruido": ruido,
            "solicitudes": len(mon.eventos), "errores": sum(not e["ok"] for e in mon.eventos),
            "lat_p95_global": round(float(np.percentile(lat, 95)), 2) if lat else None,
            "notificaciones": len(notifs)}


if __name__ == "__main__":
    main()
