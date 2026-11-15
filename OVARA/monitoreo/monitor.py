"""
OVARA · Monitor proactivo.

Cada `intervalo` segundos:
  1. Lee los eventos nuevos del log JSON del backend (una línea por análisis o error).
  2. Lee las confirmaciones del médico (etiquetas diferidas) y las une por request_id.
  3. Consulta /health y /metrics (sonda sintética de disponibilidad y estado del modelo).
  4. Calcula indicadores: tasas de consumo del presupuesto de error, latencia p50/p95, calidad en
     ventana, PSI/KS por característica, deriva de la tasa de alertas.
  5. Evalúa las reglas (alertas.py), registra todo en MLflow y en estado.json (para el dashboard).
  6. Ante una alerta con acción automática, ejecuta el runbook correspondiente (runbooks.py).

Uso independiente (contra un backend ya levantado):
    python monitor.py --url http://localhost:8000 --log ../salidas/eventos.jsonl --duracion 600
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path

import mlflow
from mlflow.entities import Metric, Param
import numpy as np
import requests

import config_alertas as cfg
import deriva
from alertas import MotorAlertas

EXPERIMENTO = "OVARA-Monitoreo"


def wilson_superior(exitos: int, n: int, z: float) -> float:
    """Límite superior del intervalo de Wilson: la regla solo dispara si incluso este límite queda bajo el objetivo."""
    if n == 0:
        return 1.0
    p = exitos / n
    centro = p + z * z / (2 * n)
    margen = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centro + margen) / (1 + z * z / n)


class LectorJSONL:
    """Lee incrementalmente un archivo JSONL (como `tail -f`)."""
    def __init__(self, ruta: Path):
        self.ruta, self.pos = Path(ruta), 0

    def nuevos(self) -> list[dict]:
        if not self.ruta.exists():
            return []
        with self.ruta.open("r", encoding="utf-8") as f:
            f.seek(self.pos)
            datos = f.read()
            ultimo = datos.rfind("\n")
            if ultimo < 0:
                return []
            self.pos += len(datos[:ultimo + 1].encode("utf-8"))
        out = []
        for linea in datos[:ultimo].splitlines():
            try:
                out.append(json.loads(linea))
            except json.JSONDecodeError:
                pass
        return out


class Monitor:
    def __init__(self, url_fn, log_eventos: Path, etiquetas: Path, salida: Path, referencia: dict,
                 intervalo: float = 5.0, respuestas=None, ejecutor_runbooks=None, nombre_run: str = "monitor"):
        self.url_fn = url_fn if callable(url_fn) else (lambda: url_fn)
        self.lector = LectorJSONL(log_eventos)
        self.lector_etq = LectorJSONL(etiquetas)
        self.salida = Path(salida); self.salida.mkdir(parents=True, exist_ok=True)
        self.ref = referencia
        self.intervalo = intervalo
        self.respuestas, self.runbooks = respuestas, ejecutor_runbooks
        self.alertas = MotorAlertas()
        self.eventos: deque = deque(maxlen=20000)      # análisis y errores
        self.sondas: deque = deque(maxlen=5000)        # (ts, ok)
        self.etiquetas: dict = {}                      # request_id -> verdad
        self.serie: list[dict] = []                    # indicadores por ciclo (para el dashboard)
        self.marcas: list[dict] = []                   # anotaciones (inicio de incidentes, acciones)
        self.ingenuas = {k: 0 for k, _ in cfg.REGLAS_INGENUAS}
        self.paso, self.t0 = 0, time.time()
        self._detener = threading.Event()
        self.nombre_run = nombre_run
        self.run = None
        self.version_actual = None

    # ------------------------------------------------------------------ ingesta
    def _ingerir(self):
        nuevos = self.lector.nuevos()
        for e in nuevos:
            if e.get("evento") == "prediccion":
                self.eventos.append({"ts": e["ts"], "ok": True, "lat": e["latencia_ms"] / 1000,
                                     "alerta": e["alerta"], "prob": e["probabilidad"], "version": e["version_modelo"],
                                     "rid": e["request_id"], "nc": e.get("no_concluyente", False),
                                     "ood": e.get("fuera_distribucion", False), "car": e.get("caracteristicas", {}),
                                     "etapas": e.get("tiempos_ms", {}), "trace": e.get("trace_id")})
                self.version_actual = e["version_modelo"]
                if e["latencia_ms"] / 1000 > cfg.UMBRAL_LATENCIA_S:
                    self.ingenuas["latencia_individual"] += 1
            elif e.get("evento") == "prediccion_error":
                self.eventos.append({"ts": e["ts"], "ok": False, "lat": e.get("latencia_ms", 0) / 1000,
                                     "version": e.get("version_modelo"), "rid": e.get("request_id")})
                self.ingenuas["error_individual"] += 1
            elif e.get("evento") in ("cambio_de_modelo", "guardia_ood", "caos_configurado", "modelo_cargado"):
                self.marcas.append({"ts": e["ts"], "texto": e["evento"], "datos": {k: v for k, v in e.items()
                                                                                    if k not in ("ts", "nivel", "evento")}})
                if e.get("evento") == "cambio_de_modelo":
                    self.version_actual = e.get("nueva")
        for et in self.lector_etq.nuevos():
            self.etiquetas[et["request_id"]] = bool(et["verdad"])

    def _sonda(self):
        try:
            r = requests.get(self.url_fn() + "/health", timeout=6)
            ok = r.status_code == 200
        except requests.RequestException:
            ok = False
        self.sondas.append((time.time(), ok))
        return ok

    # ------------------------------------------------------------------ indicadores
    def _ventana(self, s: float, ahora: float, filtro=None):
        return [e for e in self.eventos if ahora - e["ts"] <= s and (filtro is None or filtro(e))]

    def indicadores(self, ahora: float | None = None) -> dict:
        ahora = ahora or time.time()
        ind: dict = {"ts": ahora, "t": round(ahora - self.t0, 1), "version": self.version_actual}
        # --- tasas de consumo (burn rate) por SLO y ventana
        ventanas = {r.parametros[k] for r in cfg.REGLAS if r.tipo == "burn_rate" for k in ("larga_s", "corta_s")}
        ind["burn"] = {"disponibilidad": {}, "latencia": {}}
        for w in ventanas:
            ev = self._ventana(w, ahora)
            so = [ok for t, ok in self.sondas if ahora - t <= w]
            n_d = len(ev) + len(so)
            malos_d = sum(not e["ok"] for e in ev) + sum(not ok for ok in so)
            ind["burn"]["disponibilidad"][w] = (malos_d / n_d) / cfg.SLOS["disponibilidad"].presupuesto if n_d >= 2 else None
            okk = [e for e in ev if e["ok"]]
            ind["burn"]["latencia"][w] = (sum(e["lat"] > cfg.UMBRAL_LATENCIA_S for e in okk) / len(okk)) / \
                cfg.SLOS["latencia"].presupuesto if len(okk) >= 2 else None
        # --- presupuesto restante del periodo del SLO (30 días reales) con el volumen esperado
        todos = list(self.eventos)
        if todos:
            horas = 24 * cfg.SLOS["disponibilidad"].periodo_real_dias
            esperado_d = (cfg.VOLUMEN_POR_HORA_REAL + cfg.SONDAS_POR_HORA_REAL) * horas
            esperado_l = cfg.VOLUMEN_POR_HORA_REAL * horas
            malos_d = sum(not e["ok"] for e in todos) + sum(not ok for _, ok in self.sondas)
            malos_l = sum(e["ok"] and e["lat"] > cfg.UMBRAL_LATENCIA_S for e in todos)
            ind["presupuesto_disponibilidad"] = round(1 - malos_d / (cfg.SLOS["disponibilidad"].presupuesto * esperado_d), 4)
            ind["presupuesto_latencia"] = round(1 - malos_l / (cfg.SLOS["latencia"].presupuesto * esperado_l), 4)
            ind["presupuesto_restante_min"] = min(ind["presupuesto_disponibilidad"], ind["presupuesto_latencia"])
        # --- latencia y tráfico (último minuto simulado)
        ult = self._ventana(60, ahora)
        lats = [e["lat"] for e in ult if e["ok"]]
        ind["rpm"] = len(ult)
        ind["errores_min"] = sum(not e["ok"] for e in ult)
        ind["lat_p50"] = round(float(np.percentile(lats, 50)), 3) if lats else None
        ind["lat_p95"] = round(float(np.percentile(lats, 95)), 3) if lats else None
        etapas = [e["etapas"] for e in ult if e["ok"] and e.get("etapas")]
        for k in ("segmentacion", "clasificacion", "espera"):
            v = [x.get(k, 0) / 1000 for x in etapas]
            ind[f"p95_{k}"] = round(float(np.percentile(v, 95)), 3) if v else None
        # --- deriva de predicción (versión actual, sin contar los no concluyentes)
        w = cfg.DERIVA["ventana_s"]
        pred = self._ventana(w, ahora, lambda e: e["ok"] and e.get("version") == self.version_actual and not e.get("nc"))
        if len(pred) >= cfg.DERIVA["muestras_min"]:
            ind["deriva_pred"] = deriva.deriva_prediccion(len(pred), sum(e["alerta"] for e in pred),
                                                          cfg.DERIVA["tasa_alertas_referencia"], cfg.DERIVA["p_valor"])
            ind["tasa_alertas_ventana"] = ind["deriva_pred"]["tasa"]
        # --- deriva de datos (todas las imágenes de la ventana)
        vent = self._ventana(w, ahora, lambda e: e["ok"])
        if len(vent) >= cfg.DERIVA["muestras_min"]:
            ind["deriva_datos"] = deriva.evaluar_deriva(self.ref, [e["car"] for e in vent])
            ind["psi_max"] = max(v["psi"] for v in ind["deriva_datos"].values())
        ind["no_concluyentes_ventana"] = round(np.mean([e.get("nc", False) for e in vent]), 3) if vent else None
        ind["fuera_dist_ventana"] = round(np.mean([e.get("ood", False) for e in vent]), 3) if vent else None
        # --- calidad con confirmación del médico (versión actual, últimos N casos confirmados)
        conf = [e for e in self.eventos if e["ok"] and e["rid"] in self.etiquetas and e.get("version") == self.version_actual
                and not e.get("nc")][-cfg.CALIDAD["ventana_casos"]:]
        ind["casos_confirmados"] = len(conf)
        if conf:
            y = np.array([self.etiquetas[e["rid"]] for e in conf]); p = np.array([e["alerta"] for e in conf])
            tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
            z = cfg.CALIDAD["confianza_z"]
            if y.sum() >= cfg.CALIDAD["positivos_min"]:
                ind["recall_ventana"] = round(tp / (tp + fn), 3)
                ind["recall_ic_sup"] = round(wilson_superior(tp, tp + fn, z), 3)
            if p.sum() >= 10:
                ind["precision_ventana"] = round(tp / (tp + fp), 3)
                ind["precision_ic_sup"] = round(wilson_superior(tp, tp + fp, z), 3)
        # --- reglas ingenuas (solo para medir el ruido evitado)
        if (ind.get("recall_ventana") or 1) < cfg.CALIDAD["recall_min"] or \
                (ind.get("precision_ventana") or 1) < cfg.CALIDAD["precision_min"]:
            self.ingenuas["calidad_puntual"] += 1
        u = self._ventana(60, ahora, lambda e: e["ok"] and not e.get("nc"))
        if len(u) >= 5:
            tasa = np.mean([e["alerta"] for e in u])
            lo, hi = cfg.DERIVA["tasa_alertas_rango"]
            if not lo <= tasa <= hi:
                self.ingenuas["tasa_alertas_1min"] += 1
        v30 = self._ventana(60, ahora, lambda e: e["ok"])
        if len(v30) >= 10:
            dd = deriva.evaluar_deriva(self.ref, [e["car"] for e in v30])
            if dd and max(v["psi"] for v in dd.values()) > cfg.DERIVA["psi_advertencia"]:
                self.ingenuas["psi_cualquiera"] += 1
        return ind

    # ------------------------------------------------------------------ registro
    def _metricas_planas(self, ind: dict) -> dict:
        m = {}
        for k in ("rpm", "errores_min", "lat_p50", "lat_p95", "p95_segmentacion", "p95_clasificacion", "p95_espera",
                  "tasa_alertas_ventana", "psi_max", "recall_ventana", "precision_ventana", "recall_ic_sup", "precision_ic_sup", "casos_confirmados",
                  "presupuesto_disponibilidad", "presupuesto_latencia", "no_concluyentes_ventana", "fuera_dist_ventana"):
            if ind.get(k) is not None:
                m[k] = float(ind[k])
        for slo, d in ind["burn"].items():
            for w, v in d.items():
                if v is not None:
                    m[f"burn_{slo}_{int(w)}s"] = round(float(v), 3)
        for c, v in (ind.get("deriva_datos") or {}).items():
            m[f"psi_{c}"] = v["psi"]
        act = self.alertas.activas()
        for p in ("P1", "P2", "P3", "P4"):
            m[f"alertas_disparadas_{p}"] = float(sum(a["prioridad"] == p and a["estado"] == "disparada" for a in act))
        m["notificaciones_inteligentes"] = float(len(self.alertas.notificaciones_a_personas()))
        m["notificaciones_ingenuas"] = float(sum(self.ingenuas.values()))
        return m

    def ciclo(self):
        self._ingerir()
        sonda_ok = self._sonda()
        ahora = time.time()
        ind = self.indicadores(ahora)
        ind["sonda_ok"] = sonda_ok
        nuevas = self.alertas.evaluar(ind, ahora)
        m = self._metricas_planas(ind)
        self.paso += 1
        if self.run:
            self.cliente.log_batch(self.run, metrics=[Metric(k, float(v), int(ahora * 1000), self.paso) for k, v in m.items()])
        fila = {"t": ind["t"], "ts": ahora, "version": ind["version"], **m}
        self.serie.append(fila)
        for n in nuevas:
            self._manejar(n, ind)
        self._exportar()
        return ind, nuevas

    def _manejar(self, n: dict, ind: dict):
        with (self.salida / "notificaciones.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(n, ensure_ascii=False, default=str) + "\n")
        print(f"[{n['tipo'].upper():12}] {n['prioridad']} {n['regla']:20} {n['valor']}  ({n.get('incidente')})", flush=True)
        if self.run:
            self.cliente.set_tag(self.run, f"alerta.{self.paso:04d}.{n['regla']}", f"{n['tipo']} {n['prioridad']} {n['valor']}"[:250])
        if n["tipo"] == "disparada" and n.get("accion_automatica") and self.runbooks:
            self.runbooks.lanzar(n, ind)

    def _exportar(self):
        estado = {"actualizado": time.time(), "t0": self.t0, "version": self.version_actual,
                  "serie": self.serie[-720:], "activas": self.alertas.activas(),
                  "notificaciones": self.alertas.notificaciones[-40:], "suprimidas": len(self.alertas.suprimidas),
                  "incidentes": [{"id": i.id, "componente": i.componente, "prioridad": i.prioridad, "abierto": i.abierto,
                                  "cerrado": i.cerrado, "alertas": i.alertas} for i in self.alertas.incidentes],
                  "ingenuas": self.ingenuas, "marcas": self.marcas[-60:],
                  "runbooks": self.runbooks.resumen() if self.runbooks else [],
                  "slos": {k: {"objetivo": s.objetivo, "nombre": s.nombre} for k, s in cfg.SLOS.items()}}
        tmp = self.salida / "estado.json.tmp"
        tmp.write_text(json.dumps(estado, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(self.salida / "estado.json")

    # ------------------------------------------------------------------ ejecución
    def iniciar_run(self):
        # Se usa MlflowClient con run_id explícito: el monitor corre en su propio hilo y la API "fluida"
        # de MLflow guarda la corrida activa por hilo.
        self.cliente = mlflow.MlflowClient()
        exp = self.cliente.get_experiment_by_name(EXPERIMENTO)
        exp_id = exp.experiment_id if exp else self.cliente.create_experiment(EXPERIMENTO)
        self.run = self.cliente.create_run(exp_id, run_name=self.nombre_run).info.run_id
        parametros = ({"intervalo_s": self.intervalo, "escala_tiempo": cfg.ESCALA,
                           "slo_disponibilidad": cfg.SLOS["disponibilidad"].objetivo,
                           "slo_latencia": cfg.SLOS["latencia"].objetivo, "umbral_latencia_s": cfg.UMBRAL_LATENCIA_S,
                           "psi_alerta": cfg.DERIVA["psi_alerta"], "recall_min": cfg.CALIDAD["recall_min"],
                           "precision_min": cfg.CALIDAD["precision_min"]})
        self.cliente.log_batch(self.run, params=[Param(k, str(v)) for k, v in parametros.items()])
        self.cliente.log_artifact(self.run, str(Path(cfg.__file__)), "configuracion")
        return self.run

    def bucle(self, duracion: float | None = None):
        fin = time.time() + duracion if duracion else None
        while not self._detener.is_set() and (fin is None or time.time() < fin):
            t = time.time()
            try:
                self.ciclo()
            except Exception as e:     # el monitor no debe detenerse por un ciclo fallido
                print(f"[monitor] ciclo con error: {e}", flush=True)
            self._detener.wait(max(0.0, self.intervalo - (time.time() - t)))

    def iniciar_en_hilo(self):
        h = threading.Thread(target=self.bucle, daemon=True, name="monitor")
        h.start()
        return h

    def detener(self):
        self._detener.set()

    def cerrar_run(self):
        if not self.run:
            return
        for nombre in ("notificaciones.jsonl", "estado.json", "runbooks.jsonl", "respuestas.jsonl"):
            p = self.salida / nombre
            if p.exists():
                self.cliente.log_artifact(self.run, str(p), "monitoreo")
        resumen = {"notificaciones_inteligentes": len(self.alertas.notificaciones_a_personas()),
                   "notificaciones_totales": len(self.alertas.notificaciones),
                   "suprimidas_por_inhibicion_o_silencio": len(self.alertas.suprimidas),
                   "notificaciones_ingenuas": sum(self.ingenuas.values()), "detalle_ingenuas": self.ingenuas,
                   "incidentes": len(self.alertas.incidentes)}
        self.cliente.log_dict(self.run, resumen, "monitoreo/reduccion_ruido.json")
        self.cliente.set_terminated(self.run, "FINISHED")
        self.run = None
        return resumen


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--log", type=Path, required=True, help="archivo OVARA_LOG_ARCHIVO del backend")
    ap.add_argument("--etiquetas", type=Path, default=Path("salidas/etiquetas.jsonl"))
    ap.add_argument("--salida", type=Path, default=Path("salidas"))
    ap.add_argument("--duracion", type=float, default=None)
    ap.add_argument("--intervalo", type=float, default=5.0)
    a = ap.parse_args()
    mon = Monitor(a.url, a.log, a.etiquetas, a.salida, deriva.cargar_referencia(), a.intervalo)
    mon.iniciar_run()
    try:
        mon.bucle(a.duracion)
    finally:
        print(mon.cerrar_run())
