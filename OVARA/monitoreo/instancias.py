"""
OVARA · Gestor de instancias del backend (equivalente local a las revisiones de Cloud Run).

- Levanta instancias del backend (uvicorn) en puertos distintos.
- Mantiene un "balanceador" mínimo: la URL activa a la que se envía el tráfico.
- reemplazar(): despliegue azul/verde. Arranca una instancia nueva con la misma versión del modelo,
  espera a que esté sana, mueve el tráfico y apaga la anterior (sin cortar el servicio).

En la nube el mismo paso se hace con:
    gcloud run services update ovara-backend --region us-central1 --update-env-vars REINICIO=$(date +%s)
    gcloud run services update-traffic ovara-backend --to-latest
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

AQUI = Path(__file__).resolve().parent
BACKEND = AQUI.parent / "backend"


class GestorInstancias:
    def __init__(self, raiz_versiones: Path, log_eventos: Path, token: str, puerto_inicial: int = 8100,
                 entorno_extra: dict | None = None, salida_dir: Path | None = None):
        self.raiz = Path(raiz_versiones)
        self.log_eventos = Path(log_eventos)
        self.token = token
        self.puerto = puerto_inicial
        self.extra = entorno_extra or {}
        self.salida_dir = Path(salida_dir or AQUI / "salidas")
        self.salida_dir.mkdir(parents=True, exist_ok=True)
        self.activa: dict | None = None          # {"url", "proc", "puerto", "inicio"}
        self.historial: list[dict] = []
        self._lock = threading.Lock()

    # -------------------------------------------------------------- utilidades
    @property
    def url(self) -> str:
        return self.activa["url"] if self.activa else ""

    def cabeceras(self) -> dict:
        return {"X-Admin-Token": self.token}

    def _arrancar(self, version: str) -> dict:
        self.puerto += 1
        env = {**os.environ, **self.extra, "OVARA_MODELOS": str(self.raiz / version),
               "OVARA_MODELOS_RAIZ": str(self.raiz), "OVARA_ADMIN_TOKEN": self.token,
               "OVARA_LOG_ARCHIVO": str(self.log_eventos), "PYTHONUNBUFFERED": "1"}
        salida = open(self.salida_dir / f"backend_{self.puerto}.log", "w")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                                 "--port", str(self.puerto), "--log-level", "warning"],
                                cwd=BACKEND, env=env, stdout=salida, stderr=subprocess.STDOUT)
        inst = {"url": f"http://127.0.0.1:{self.puerto}", "proc": proc, "puerto": self.puerto, "inicio": time.time(),
                "version": version}
        self._esperar_sana(inst)
        return inst

    @staticmethod
    def _esperar_sana(inst: dict, limite_s: float = 180):
        t0 = time.time()
        while time.time() - t0 < limite_s:
            if inst["proc"].poll() is not None:
                raise RuntimeError(f"la instancia {inst['puerto']} terminó al arrancar")
            try:
                if requests.get(inst["url"] + "/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError(f"la instancia {inst['puerto']} no quedó sana en {limite_s} s")

    # -------------------------------------------------------------- operaciones
    def iniciar(self, version: str) -> dict:
        with self._lock:
            self.activa = self._arrancar(version)
            self.historial.append({"ts": time.time(), "accion": "inicio", "puerto": self.activa["puerto"],
                                   "version": version})
            return {"url": self.activa["url"], "version": version}

    def estado_admin(self, url: str | None = None) -> dict:
        return requests.get((url or self.url) + "/admin/estado", timeout=5).json()

    def reemplazar(self, motivo: str = "") -> dict:
        """Azul/verde: nueva instancia con la misma versión y guardia; luego se mueve el tráfico."""
        with self._lock:
            vieja = self.activa
            est = self.estado_admin(vieja["url"])
            carpeta = Path(est["ruta_modelo"]).name
            t0 = time.time()
            nueva = self._arrancar(carpeta)
            if est.get("guardia_ood", {}).get("activa"):
                requests.post(nueva["url"] + "/admin/guardia", headers=self.cabeceras(),
                              json={**est["guardia_ood"], "motivo": "heredada al reemplazar instancia"}, timeout=10)
            self.activa = nueva                                  # el tráfico se mueve aquí
            time.sleep(2)                                        # drenado de solicitudes en curso
            vieja["proc"].terminate()
            try:
                vieja["proc"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                vieja["proc"].kill()
            r = {"anterior": vieja["puerto"], "nueva": nueva["puerto"], "version": carpeta,
                 "segundos": round(time.time() - t0, 1), "motivo": motivo}
            self.historial.append({"ts": time.time(), "accion": "reemplazo", **r})
            return r

    def detener(self):
        with self._lock:
            if self.activa:
                self.activa["proc"].terminate()
                try:
                    self.activa["proc"].wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.activa["proc"].kill()
                self.activa = None
