"""
OVARA · Simulador de tráfico clínico.

Envía ultrasonidos al backend como lo haría el frontend y, con retraso, publica la
"confirmación del médico" (etiqueta real) para que el monitor pueda medir la calidad.

Escenarios (se cambian en caliente con set_escenario):
    normal        imágenes en modo B del conjunto de prueba (mismo dominio que el entrenamiento)
    mixto         una fracción `fraccion_ood` de imágenes de otra modalidad (CEUS, ultrasonido con contraste),
                  equivalente a que una clínica conecte un equipo/protocolo distinto
"""
from __future__ import annotations

import json
import random
import threading
import time
import uuid
from pathlib import Path

import requests

CLASE_ENDOMETRIOMA = "0"


def cargar_lista(dir_imagenes: Path, lista: Path) -> list[tuple[Path, bool]]:
    filas = [l.split() for l in Path(lista).read_text().splitlines() if len(l.split()) == 2]
    return [(Path(dir_imagenes) / a, c == CLASE_ENDOMETRIOMA) for a, c in filas if (Path(dir_imagenes) / a).exists()]


class Trafico:
    def __init__(self, url_fn, normales, ood, etiquetas: Path, registro: Path, gradcam_fn=lambda: False,
                 retraso_etiqueta_s: float = 20.0, pausa_s: float = 0.0, semilla: int = 11):
        self.url_fn = url_fn
        self.normales, self.ood = normales, ood
        self.etiquetas, self.registro = Path(etiquetas), Path(registro)
        self.gradcam_fn = gradcam_fn
        self.retraso = retraso_etiqueta_s
        self.pausa = pausa_s
        self.rng = random.Random(semilla)
        self.escenario = {"nombre": "normal", "fraccion_ood": 0.0}
        self.pendientes: list[tuple[float, str, bool]] = []
        self.enviados = 0
        self.fallidos = 0
        self._detener = threading.Event()
        self._hilo = None

    def set_escenario(self, nombre: str, fraccion_ood: float = 0.0):
        self.escenario = {"nombre": nombre, "fraccion_ood": fraccion_ood}

    def _publicar_etiquetas(self, forzar=False):
        ahora = time.time()
        listos = [p for p in self.pendientes if forzar or ahora >= p[0]]
        if not listos:
            return
        self.pendientes = [p for p in self.pendientes if p not in listos]
        with self.etiquetas.open("a", encoding="utf-8") as f:
            for _, rid, verdad in listos:
                f.write(json.dumps({"ts": ahora, "request_id": rid, "verdad": verdad}) + "\n")

    def enviar_uno(self):
        ood = self.escenario["fraccion_ood"] > 0 and self.rng.random() < self.escenario["fraccion_ood"]
        ruta, verdad = self.rng.choice(self.ood if ood else self.normales)
        rid = uuid.uuid4().hex[:16]
        t0 = time.time()
        reg = {"ts": t0, "request_id": rid, "escenario": self.escenario["nombre"], "ood": ood}
        try:
            with ruta.open("rb") as fh:
                r = requests.post(self.url_fn() + "/predict", params={"gradcam": str(self.gradcam_fn()).lower()},
                                  files={"imagen": (ruta.name, fh, "image/jpeg")}, headers={"X-Request-ID": rid},
                                  timeout=30)
            reg.update(codigo=r.status_code, latencia_s=round(time.time() - t0, 3))
            if r.status_code == 200:
                j = r.json()
                reg.update(alerta=j["alerta"], no_concluyente=j.get("no_concluyente"), version=j.get("version_modelo"))
                if not ood:                                   # el médico confirma el diagnóstico más tarde
                    self.pendientes.append((time.time() + self.retraso, rid, verdad))
            else:
                self.fallidos += 1
        except requests.RequestException as e:
            reg.update(codigo=None, error=str(e)[:120], latencia_s=round(time.time() - t0, 3))
            self.fallidos += 1
        self.enviados += 1
        with self.registro.open("a", encoding="utf-8") as f:
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        self._publicar_etiquetas()

    def _bucle(self):
        while not self._detener.is_set():
            self.enviar_uno()
            if self.pausa:
                self._detener.wait(self.pausa * self.rng.uniform(0.5, 1.5))

    def iniciar(self):
        self._hilo = threading.Thread(target=self._bucle, daemon=True, name="trafico")
        self._hilo.start()

    def detener(self):
        self._detener.set()
        if self._hilo:
            self._hilo.join(timeout=40)
        self._publicar_etiquetas(forzar=True)
