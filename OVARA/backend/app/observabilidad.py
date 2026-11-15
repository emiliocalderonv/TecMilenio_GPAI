"""
Observabilidad de OVARA: métricas (Prometheus), logs estructurados (JSON) y trazas (MLflow Tracing).

- Métricas:  GET /metrics en formato Prometheus (contadores, histogramas, medidores).
- Logs:      un evento JSON por solicitud (stdout y, opcionalmente, archivo OVARA_LOG_ARCHIVO).
             Nunca se registra la imagen ni el nombre del archivo: solo un hash corto y características agregadas.
- Trazas:    si OVARA_TRAZAS=1 y MLflow está instalado, cada análisis genera una traza con spans por etapa
             (segmentación, clasificación) en el experimento indicado (MLFLOW_TRACKING_URI / OVARA_TRAZAS_EXPERIMENTO).
- Caos:      inyección controlada de fallas (latencia extra, tasa de errores) para simular incidentes.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import sys
import threading
import time
import uuid

import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest

# ------------------------------------------------------------------------------------------------ métricas
SOLICITUDES = Counter("ovara_solicitudes_total", "Solicitudes HTTP atendidas", ["ruta", "codigo"])
LATENCIA = Histogram("ovara_latencia_segundos", "Latencia por etapa", ["etapa"],
                     buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 8, 13, 20, 30))
PROBABILIDAD = Histogram("ovara_probabilidad_endometrioma", "Probabilidad emitida por el ensamble",
                         buckets=tuple(np.round(np.arange(0.1, 1.01, 0.1), 1)))
ALERTAS_MODELO = Counter("ovara_alertas_modelo_total", "Resultados del modelo", ["alerta"])
ACUERDO = Histogram("ovara_acuerdo_redes", "Redes que coinciden con la decisión final (0-1)",
                    buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
FUERA_DISTRIBUCION = Counter("ovara_fuera_distribucion_total", "Imágenes marcadas como fuera de distribución")
EN_CURSO = Gauge("ovara_solicitudes_en_curso", "Solicitudes en proceso")
MODELO = Info("ovara_modelo", "Versión del modelo en servicio")
CAOS = Gauge("ovara_caos_activo", "1 si hay una falla inyectada (simulación)")


def exportar_metricas():
    return generate_latest(), CONTENT_TYPE_LATEST


# ------------------------------------------------------------------------------------------------ logs JSON
class _FormatoJSON(logging.Formatter):
    def format(self, r):
        base = {"ts": round(r.created, 3), "nivel": r.levelname, "evento": r.getMessage()}
        base.update(getattr(r, "datos", {}))
        return json.dumps(base, ensure_ascii=False)


def crear_logger() -> logging.Logger:
    lg = logging.getLogger("ovara.eventos")
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO); lg.propagate = False
    h = logging.StreamHandler(sys.stdout); h.setFormatter(_FormatoJSON()); lg.addHandler(h)
    archivo = os.getenv("OVARA_LOG_ARCHIVO")
    if archivo:
        fh = logging.FileHandler(archivo, encoding="utf-8"); fh.setFormatter(_FormatoJSON()); lg.addHandler(fh)
    return lg


EVENTOS = crear_logger()


def log_evento(evento: str, nivel=logging.INFO, **datos):
    EVENTOS.log(nivel, evento, extra={"datos": datos})


def hash_corto(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()[:12]


def nuevo_id() -> str:
    return uuid.uuid4().hex[:16]


# ------------------------------------------------------------------------------------------------ características de la imagen
def caracteristicas_imagen(img) -> dict:
    """Resumen numérico de la imagen para detectar deriva (no identifica a la paciente)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    gris = a.mean(axis=2)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    gy, gx = np.gradient(gris)
    return {"brillo": round(float(gris.mean()), 4), "contraste": round(float(gris.std()), 4),
            "saturacion": round(float(sat.mean()), 4), "nitidez": round(float(np.hypot(gx, gy).mean()), 4),
            "ancho": int(img.width), "alto": int(img.height)}


# ------------------------------------------------------------------------------------------------ trazas (MLflow)
_mlflow = None
if os.getenv("OVARA_TRAZAS", "0") == "1":
    try:
        import mlflow as _mlflow  # type: ignore
        from mlflow.entities import SpanType as _SpanType  # noqa: F401
        _mlflow.set_experiment(os.getenv("OVARA_TRAZAS_EXPERIMENTO", "OVARA-Produccion-Trazas"))
    except Exception as e:  # el servicio nunca debe caerse por la observabilidad
        print(f"[observabilidad] trazas desactivadas: {e}", file=sys.stderr)
        _mlflow = None
MUESTREO = float(os.getenv("OVARA_TRAZAS_MUESTREO", "1.0"))
_local = threading.local()


@contextlib.contextmanager
def traza(nombre: str, tipo: str = "CHAIN", entradas: dict | None = None, raiz: bool = False):
    """Span de MLflow si las trazas están activas; si no, no hace nada. Devuelve el span (o None)."""
    if _mlflow is None or (raiz and random.random() > MUESTREO) or (not raiz and not getattr(_local, "activa", False)):
        yield None
        return
    with _mlflow.start_span(name=nombre, span_type=tipo) as span:
        if raiz:
            _local.activa = True
        try:
            if entradas:
                span.set_inputs(entradas)
            yield span
        finally:
            if raiz:
                _local.activa = False


def id_traza_actual():
    if _mlflow is None:
        return None
    try:
        s = _mlflow.get_current_active_span()
        return s.trace_id if s else None
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ caos (simulación de fallas)
class Caos:
    """Fallas inyectables por la API de administración, solo para simulación y pruebas de runbooks."""
    def __init__(self):
        self.latencia_ms = 0
        self.tasa_error = 0.0
        self.desde = None

    def configurar(self, latencia_ms=None, tasa_error=None):
        if latencia_ms is not None:
            self.latencia_ms = max(0, int(latencia_ms))
        if tasa_error is not None:
            self.tasa_error = min(1.0, max(0.0, float(tasa_error)))
        activo = self.latencia_ms > 0 or self.tasa_error > 0
        self.desde = time.time() if activo else None
        CAOS.set(1 if activo else 0)

    def aplicar(self):
        if self.latencia_ms:
            time.sleep(self.latencia_ms / 1000 * random.uniform(0.8, 1.2))
        if self.tasa_error and random.random() < self.tasa_error:
            raise RuntimeError("falla inyectada (simulación)")

    def estado(self):
        return {"latencia_ms": self.latencia_ms, "tasa_error": self.tasa_error, "desde": self.desde}
