"""
OVARA · Respuestas automatizadas.

Cada acción es idempotente, deja registro (JSONL + MLflow) y respeta la política de
config_alertas.POLITICA_AUTOMATICA (límite de ejecuciones por hora para evitar bucles).

    rollback_modelo           vuelve a la versión con alias 'anterior' del Model Registry
    reemplazar_instancia      despliegue azul/verde de una instancia sana (misma versión)
    activar_guardia_ood       marca como "no concluyentes" las imágenes fuera del dominio de entrenamiento
    solicitar_reentrenamiento abre una solicitud (run de MLflow) que un humano debe aprobar
    desactivar_gradcam        degradación elegante: el frontend deja de pedir el mapa de atención
    escalar                   aumenta instancias (en Cloud Run: --min-instances/--max-instances)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow
import requests

import config_alertas as cfg
import deriva
import registrar_modelo as reg


class Respuestas:
    def __init__(self, gestor, bitacora: Path, referencia: dict | None = None):
        self.g = gestor
        self.bitacora = Path(bitacora)
        self.ref = referencia
        self.ejecuciones: list[dict] = []
        self.gradcam_habilitado = True

    # ---------------------------------------------------------------- control
    def _permitido(self, accion: str) -> tuple[bool, str]:
        pol = cfg.POLITICA_AUTOMATICA.get(accion, {})
        maximo = pol.get("max_por_hora_real")
        if maximo:
            ventana = cfg.seg(3600)
            recientes = [e for e in self.ejecuciones if e["accion"] == accion and e["ok"]
                         and time.time() - e["ts"] < ventana]
            if len(recientes) >= maximo:
                return False, f"límite de {maximo} ejecución(es) por hora alcanzado"
        return True, ""

    def _registrar(self, accion, ok, detalle, motivo):
        e = {"ts": time.time(), "accion": accion, "ok": ok, "motivo": motivo, "detalle": detalle}
        self.ejecuciones.append(e)
        with self.bitacora.open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        return e

    def ejecutar(self, accion: str, motivo: str = "", **kw) -> dict:
        ok, porque = self._permitido(accion)
        if not ok:
            return self._registrar(accion, False, {"omitida": porque}, motivo)
        try:
            detalle = getattr(self, accion)(motivo=motivo, **kw)
            return self._registrar(accion, True, detalle, motivo)
        except Exception as e:  # una acción fallida se reporta, nunca tumba al monitor
            return self._registrar(accion, False, {"error": str(e)}, motivo)

    # ---------------------------------------------------------------- acciones
    def rollback_modelo(self, motivo=""):
        r = reg.rollback(motivo)
        resp = requests.post(self.g.url + "/admin/modelo", headers=self.g.cabeceras(),
                             json={"version": r["carpeta"], "motivo": f"rollback automático: {motivo}"}, timeout=120)
        resp.raise_for_status()
        return {**r, **resp.json()}

    def reemplazar_instancia(self, motivo=""):
        return self.g.reemplazar(motivo)

    def activar_guardia_ood(self, motivo=""):
        limites = deriva.limites_ood(self.ref)
        resp = requests.post(self.g.url + "/admin/guardia", headers=self.g.cabeceras(),
                             json={"activa": True, "limites": limites, "motivo": motivo}, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def solicitar_reentrenamiento(self, motivo="", evidencia: dict | None = None):
        """No reentrena: deja una solicitud trazable con la evidencia de deriva para aprobación humana."""
        mlflow.set_experiment("OVARA-Solicitudes-Reentrenamiento")
        with mlflow.start_run(run_name=f"solicitud-{time.strftime('%Y%m%d-%H%M%S')}", nested=False) as run:
            mlflow.set_tags({"estado": "pendiente_aprobacion", "motivo": motivo, "origen": "monitor_automatico",
                             "aprobador": "responsable clínico + líder de ML"})
            if evidencia:
                mlflow.log_dict(evidencia, "evidencia_deriva.json")
                for c, v in (evidencia.get("deriva") or {}).items():
                    mlflow.log_metric(f"psi_{c}", v["psi"])
        return {"run_id": run.info.run_id, "estado": "pendiente_aprobacion"}

    def desactivar_gradcam(self, motivo=""):
        self.gradcam_habilitado = False
        return {"gradcam": False, "nota": "el frontend recibe gradcam=false hasta que la latencia se recupere"}

    def escalar(self, motivo="", minimo: int = 2, maximo: int = 6):
        comando = (f"gcloud run services update ovara-backend --region us-central1 "
                   f"--min-instances {minimo} --max-instances {maximo}")
        return {"comando": comando, "ejecutado": False, "nota": "en local se documenta; en la nube lo ejecuta el runbook"}
