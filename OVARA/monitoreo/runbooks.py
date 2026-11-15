"""
OVARA · Runbooks ejecutables de respuesta a incidentes.

Cada runbook es una lista de pasos (diagnóstico → acción → verificación → cierre). El ejecutor:
  - corre el runbook en un hilo (el monitor sigue observando mientras tanto),
  - registra cada paso con hora, resultado y evidencia en runbooks.jsonl,
  - crea un run en MLflow (experimento OVARA-Runbooks) con los indicadores antes/después
    y la bitácora como artefacto.

    RB-01  Degradación del modelo (deriva de predicción o caída de precisión/recall) → rollback
    RB-02  Latencia fuera de SLO                                                      → reemplazar instancia
    RB-03  Deriva de datos de entrada                                                 → guardia OOD + reentrenamiento
    RB-04  Disponibilidad (errores 5xx / sondas fallidas)                             → reemplazar instancia
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import mlflow
import requests

import config_alertas as cfg
import registrar_modelo as reg

TITULOS = {"RB-01": "Degradación del modelo", "RB-02": "Latencia fuera de SLO",
           "RB-03": "Deriva de datos de entrada", "RB-04": "Disponibilidad del servicio"}


class EjecutorRunbooks:
    def __init__(self, monitor_fn, respuestas, gestor, bitacora: Path):
        self.monitor_fn = monitor_fn             # devuelve el Monitor (para leer indicadores en vivo)
        self.r, self.g = respuestas, gestor
        self.bitacora = Path(bitacora)
        self.en_curso: dict[str, threading.Thread] = {}
        self.ejecuciones: list[dict] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ infraestructura
    def lanzar(self, notificacion: dict, ind: dict):
        rb = notificacion["runbook"]
        with self._lock:
            if rb in self.en_curso and self.en_curso[rb].is_alive():
                return                            # ya hay una ejecución del mismo runbook (deduplicación)
            h = threading.Thread(target=self._ejecutar, args=(rb, notificacion, ind), daemon=True, name=rb)
            self.en_curso[rb] = h
            h.start()

    def esperar(self, limite_s: float = 600):
        t0 = time.time()
        for h in list(self.en_curso.values()):
            h.join(max(0, limite_s - (time.time() - t0)))

    def resumen(self):
        return [{k: e[k] for k in ("id", "runbook", "titulo", "inicio", "fin", "resultado", "alerta", "incidente")}
                | {"pasos": [{"n": p["n"], "paso": p["paso"], "resultado": p["resultado"]} for p in e["pasos"]]}
                for e in self.ejecuciones]

    def _ejecutar(self, rb, n, ind):
        ej = {"id": f"{rb}-{time.strftime('%H%M%S')}", "runbook": rb, "titulo": TITULOS[rb], "inicio": time.time(),
              "fin": None, "resultado": "en curso", "alerta": n["regla"], "incidente": n.get("incidente"),
              "prioridad": n["prioridad"], "valor": n["valor"], "pasos": []}
        self.ejecuciones.append(ej)
        antes = self._foto()
        try:
            getattr(self, "_" + rb.replace("-", "_").lower())(ej, n, ind)
            ej["resultado"] = ej.get("resultado_final", "resuelto")
        except Exception as e:
            self._paso(ej, "Error en la ejecución: escalar a guardia humana", "fallido", {"error": str(e)})
            ej["resultado"] = "escalado"
        ej["fin"] = time.time()
        ej["despues"], ej["antes"] = self._foto(), antes
        with self.bitacora.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ej, ensure_ascii=False, default=str) + "\n")
        self._a_mlflow(ej)

    def _paso(self, ej, paso, resultado, evidencia=None):
        p = {"n": len(ej["pasos"]) + 1, "ts": time.time(), "paso": paso, "resultado": resultado,
             "evidencia": evidencia or {}}
        ej["pasos"].append(p)
        print(f"    [{ej['runbook']} paso {p['n']}] {paso} → {resultado}", flush=True)
        return p

    def _foto(self):
        m = self.monitor_fn()
        i = m.indicadores()
        claves = ("version", "lat_p95", "tasa_alertas_ventana", "psi_max", "precision_ventana", "recall_ventana",
                  "errores_min", "no_concluyentes_ventana")
        return {k: i.get(k) for k in claves}

    def _esperar_que(self, cond, limite_s: float, cada: float = 5.0):
        """Verificación: espera a que cond(indicadores) sea verdadero. Devuelve (ok, indicadores)."""
        t0 = time.time()
        ind = {}
        while time.time() - t0 < limite_s:
            time.sleep(cada)
            ind = self.monitor_fn().indicadores()
            if cond(ind):
                return True, ind
        return False, ind

    def _eventos_desde(self, ts, filtro=None):
        return [e for e in self.monitor_fn().eventos if e["ts"] >= ts and (filtro is None or filtro(e))]

    def _a_mlflow(self, ej):
        try:
            cliente = mlflow.MlflowClient()
            exp = mlflow.set_experiment("OVARA-Runbooks")
            run = cliente.create_run(exp.experiment_id, run_name=f"{ej['id']} {ej['titulo']}",
                                     tags={"runbook": ej["runbook"], "alerta": ej["alerta"], "resultado": ej["resultado"],
                                           "incidente": str(ej["incidente"]), "prioridad": ej["prioridad"]})
            rid = run.info.run_id
            cliente.log_param(rid, "pasos", len(ej["pasos"]))
            cliente.log_metric(rid, "duracion_s", round(ej["fin"] - ej["inicio"], 1))
            for fase in ("antes", "despues"):
                for k, v in ej[fase].items():
                    if isinstance(v, (int, float)) and v is not None:
                        cliente.log_metric(rid, f"{fase}_{k}", float(v))
            cliente.log_dict(rid, ej, "bitacora_runbook.json")
            texto = "\n".join(f"{time.strftime('%H:%M:%S', time.localtime(p['ts']))}  paso {p['n']}: {p['paso']} → "
                              f"{p['resultado']}  {json.dumps(p['evidencia'], ensure_ascii=False, default=str)}"
                              for p in ej["pasos"])
            cliente.log_text(rid, texto, "bitacora_runbook.txt")
            cliente.set_terminated(rid, "FINISHED" if ej["resultado"] == "resuelto" else "FAILED")
        except Exception as e:
            print(f"[runbooks] no se pudo registrar en MLflow: {e}", flush=True)

    # ------------------------------------------------------------------ RB-01 degradación del modelo
    def _rb_01(self, ej, n, ind):
        self._paso(ej, "Confirmar la señal con datos de la ventana", "confirmada",
                   {"alerta": n["regla"], "valor": n["valor"], "precision_ventana": ind.get("precision_ventana"),
                    "casos_confirmados": ind.get("casos_confirmados")})
        est = self.g.estado_admin()
        prod, prev = reg.alias("produccion"), reg.alias("anterior")
        self._paso(ej, "Identificar la versión en servicio y el último cambio", "identificado",
                   {"version_en_servicio": est["version_modelo"], "registro_produccion": prod.version if prod else None,
                    "registro_anterior": prev.version if prev else None})
        cambios = [mk for mk in self.monitor_fn().marcas if mk["texto"] == "cambio_de_modelo"
                   and time.time() - mk["ts"] <= cfg.POLITICA_AUTOMATICA["rollback_modelo"]["ventana_cambio_s"]]
        if not cambios or not prev:
            self._paso(ej, "No hubo un despliegue reciente: no se hace rollback, se escala al equipo de ML", "escalado")
            ej["resultado_final"] = "escalado"
            return
        self._paso(ej, "Verificar que existe una versión estable anterior", "ok",
                   {"anterior": prev.tags.get("version_ovara"), "carpeta": prev.tags.get("carpeta")})
        t_acc = time.time()
        r = self.r.ejecutar("rollback_modelo", motivo=f"{n['regla']} {n['valor']}")
        self._paso(ej, "Ejecutar rollback automático a la versión 'anterior'", "ok" if r["ok"] else "fallido", r["detalle"])
        if not r["ok"]:
            raise RuntimeError("rollback fallido")
        lo, hi = cfg.DERIVA["tasa_alertas_rango"]

        def sano(i):
            ev = self._eventos_desde(t_acc, lambda e: e["ok"] and not e.get("nc"))
            return len(ev) >= 30 and lo <= sum(e["alerta"] for e in ev) / len(ev) <= hi
        ok, i2 = self._esperar_que(sano, 240)
        ev = self._eventos_desde(t_acc, lambda e: e["ok"] and not e.get("nc"))
        tasa = round(sum(e["alerta"] for e in ev) / max(1, len(ev)), 3)
        self._paso(ej, "Verificar recuperación: tasa de alertas de la versión restaurada en rango",
                   "recuperado" if ok else "sin recuperación", {"tasa_alertas_post": tasa, "casos_post": len(ev),
                                                               "version": i2.get("version")})
        self._paso(ej, "Notificar al equipo y abrir post-mortem; la versión retirada queda bloqueada en el registro",
                   "notificado", {"canal": cfg.PRIORIDADES[n["prioridad"]]["canal"]})
        ej["resultado_final"] = "resuelto" if ok else "escalado"

    # ------------------------------------------------------------------ RB-02 latencia
    def _rb_02(self, ej, n, ind):
        self._paso(ej, "Confirmar consumo del presupuesto de latencia", "confirmada",
                   {"burn_rate": n["valor"], "lat_p95": ind.get("lat_p95")})
        etapas = {k: ind.get(f"p95_{k}") for k in ("segmentacion", "clasificacion", "espera")}
        self._paso(ej, "Localizar la etapa lenta (p95 por etapa del log y trazas)", "localizado", etapas)
        est = self.g.estado_admin()
        self._paso(ej, "Revisar estado de la instancia (versión, fallas, solicitudes en curso)", "revisado",
                   {"version": est["version_modelo"], "caos": est["caos"]})
        t_acc = time.time()
        r = self.r.ejecutar("reemplazar_instancia", motivo=f"{n['regla']} {n['valor']}")
        self._paso(ej, "Reemplazar la instancia degradada (azul/verde, sin corte)", "ok" if r["ok"] else "omitido", r["detalle"])

        def sano(i):
            ev = self._eventos_desde(t_acc + 3, lambda e: e["ok"])
            return len(ev) >= 15 and sorted(e["lat"] for e in ev)[int(0.95 * (len(ev) - 1))] <= cfg.UMBRAL_LATENCIA_S
        ok, _ = self._esperar_que(sano, 120)
        if not ok:
            r2 = self.r.ejecutar("desactivar_gradcam", motivo="latencia persiste tras reemplazo")
            self._paso(ej, "Degradación elegante: desactivar mapa de atención", "ok", r2["detalle"])
            r3 = self.r.ejecutar("escalar", motivo="latencia persiste")
            self._paso(ej, "Escalar instancias", "documentado", r3["detalle"])
            ok, _ = self._esperar_que(sano, 90)
        ev = self._eventos_desde(t_acc + 3, lambda e: e["ok"])
        p95 = round(sorted(e["lat"] for e in ev)[int(0.95 * (len(ev) - 1))], 2) if ev else None
        self._paso(ej, "Verificar p95 de latencia ≤ 3 s", "recuperado" if ok else "sin recuperación",
                   {"lat_p95_post": p95, "casos_post": len(ev)})
        ej["resultado_final"] = "resuelto" if ok else "escalado"

    # ------------------------------------------------------------------ RB-03 deriva de datos
    def _rb_03(self, ej, n, ind):
        dd = ind.get("deriva_datos") or {}
        self._paso(ej, "Confirmar deriva (PSI y prueba KS) por característica", "confirmada",
                   {c: {"psi": v["psi"], "ks_p": float(f"{v['ks_p']:.1e}"), "media": v["media"], "ref": v["media_ref"]}
                    for c, v in dd.items()})
        afectadas = [c for c, v in dd.items() if v["psi"] > cfg.DERIVA["psi_alerta"]]
        self._paso(ej, "Identificar características afectadas y posible origen (equipo, protocolo, modalidad)",
                   "identificado", {"caracteristicas": afectadas, "fuera_distribucion_ventana": ind.get("fuera_dist_ventana")})
        t_acc = time.time()
        r = self.r.ejecutar("activar_guardia_ood", motivo=f"PSI {n['valor']}")
        self._paso(ej, "Activar guardia: imágenes fuera de dominio se reportan como NO concluyentes", "ok" if r["ok"] else "fallido",
                   r["detalle"])
        r2 = self.r.ejecutar("solicitar_reentrenamiento", motivo="deriva de datos de entrada",
                             evidencia={"deriva": dd, "alerta": n})
        self._paso(ej, "Abrir solicitud de reentrenamiento con evidencia (requiere aprobación humana)",
                   "pendiente de aprobación", r2["detalle"])

        def sano(i):
            ev = self._eventos_desde(t_acc + 2, lambda e: e["ok"] and e.get("ood"))
            return len(ev) >= 15 and all(e.get("nc") for e in ev)
        ok, _ = self._esperar_que(sano, 150)
        ev_ood = self._eventos_desde(t_acc + 2, lambda e: e["ok"] and e.get("ood"))
        ev_in = self._eventos_desde(t_acc + 2, lambda e: e["ok"] and not e.get("ood"))
        self._paso(ej, "Verificar: las imágenes fuera de dominio ya no generan alertas; las del dominio siguen normales",
                   "contenido" if ok else "sin contención",
                   {"ood_post": len(ev_ood), "ood_no_concluyentes": sum(e.get("nc", False) for e in ev_ood),
                    "ood_con_alerta": sum(e.get("alerta", False) for e in ev_ood),
                    "en_dominio_post": len(ev_in),
                    "tasa_alertas_en_dominio": round(sum(e["alerta"] for e in ev_in) / max(1, len(ev_in)), 3)})
        self._paso(ej, "Notificar al equipo clínico: revisar origen de las imágenes; la alerta queda abierta hasta reentrenar",
                   "notificado")
        ej["resultado_final"] = "resuelto" if ok else "escalado"

    # ------------------------------------------------------------------ RB-04 disponibilidad
    def _rb_04(self, ej, n, ind):
        self._paso(ej, "Confirmar tasa de errores y fallas de la sonda", "confirmada",
                   {"burn_rate": n["valor"], "errores_ultimo_min": ind.get("errores_min")})
        try:
            salud = requests.get(self.g.url + "/health", timeout=3).json()
        except Exception as e:
            salud = {"error": str(e)}
        errores = [e for e in self.monitor_fn().eventos if not e["ok"]][-5:]
        self._paso(ej, "Revisar salud de la instancia y últimos errores del log", "revisado",
                   {"health": salud, "ultimos_errores": len(errores)})
        t_acc = time.time()
        r = self.r.ejecutar("reemplazar_instancia", motivo=f"{n['regla']} {n['valor']}")
        self._paso(ej, "Reemplazar la instancia (azul/verde)", "ok" if r["ok"] else "omitido", r["detalle"])
        r2 = self.r.ejecutar("escalar", motivo="proteger disponibilidad", minimo=2)
        self._paso(ej, "Escalar a mínimo 2 instancias mientras se investiga", "documentado", r2["detalle"])

        def sano(i):
            ev = self._eventos_desde(t_acc + 3)
            return len(ev) >= 20 and all(e["ok"] for e in ev[-20:])
        ok, _ = self._esperar_que(sano, 120)
        ev = self._eventos_desde(t_acc + 3)
        self._paso(ej, "Verificar: sin errores en las últimas 20 solicitudes", "recuperado" if ok else "sin recuperación",
                   {"solicitudes_post": len(ev), "errores_post": sum(not e["ok"] for e in ev),
                    "lat_p95_post": round(sorted(e["lat"] for e in ev if e["ok"])[int(0.95 * (len([e for e in ev if e['ok']]) - 1))], 2)
                    if any(e["ok"] for e in ev) else None})
        ej["resultado_final"] = "resuelto" if ok else "escalado"
