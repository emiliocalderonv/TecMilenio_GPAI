"""API de inferencia OVARA (FastAPI). La consume el frontend Node.js.

Observabilidad (v1.1.0):
  GET  /metrics                 métricas Prometheus
  GET  /admin/estado            versión del modelo, guardia y caos activos
  POST /admin/modelo            cambiar versión del modelo (rollback / despliegue)     ┐ requieren cabecera
  POST /admin/guardia           activar la guardia de imágenes fuera de distribución   │ X-Admin-Token igual a
  POST /admin/caos              inyectar fallas para simular incidentes                ┘ OVARA_ADMIN_TOKEN
"""
from __future__ import annotations

import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from . import observabilidad as obs
from .inferencia import ModelosNoEncontrados, MotorOVARA

VERSION_API = "1.1.0"
MAX_BYTES = int(os.getenv("OVARA_MAX_MB", "10")) * 1024 * 1024
TIPOS = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}
DIR_MODELOS = Path(os.getenv("OVARA_MODELOS", "/modelos"))
RAIZ_VERSIONES = Path(os.getenv("OVARA_MODELOS_RAIZ", str(DIR_MODELOS.parent)))
log = logging.getLogger("ovara")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
estado: dict = {"motor": None, "error": None, "ruta_modelo": None}
caos = obs.Caos()
_cambio = threading.Lock()

AVISO = ("Demo académico (Tecmilenio · Gestión de Proyectos de IA). No es un dispositivo médico ni sustituye "
         "el juicio clínico. Modelo entrenado y evaluado solo con MMOTU (un centro); pendiente validación externa.")


def cargar_motor(ruta: Path):
    motor = MotorOVARA(ruta, modo_prueba=os.getenv("OVARA_MODO_PRUEBA", "0") == "1",
                       hilos=int(os.getenv("OVARA_HILOS", "0")) or None)
    estado.update(motor=motor, error=None, ruta_modelo=str(ruta))
    obs.MODELO.info({"version": str(motor.cfg.get("version")), "umbral": str(motor.umbral), "ruta": str(ruta)})
    obs.log_evento("modelo_cargado", version=motor.cfg.get("version"), ruta=str(ruta), redes=len(motor.clasificadores),
                   umbral=motor.umbral, segundos=round(motor.t_carga, 2))
    return motor


def iniciar_motor():
    try:
        cargar_motor(DIR_MODELOS)
    except ModelosNoEncontrados as e:
        estado.update(motor=None, error=str(e))
        obs.log_evento("modelo_no_encontrado", logging.ERROR, error=str(e))


@asynccontextmanager
async def ciclo_vida(_app: FastAPI):
    iniciar_motor()
    yield


app = FastAPI(title="OVARA · API de inferencia", version=VERSION_API, lifespan=ciclo_vida,
              description="Segmentación (U-Net) + ensamble de CNN para alerta de endometrioma en ultrasonido. " + AVISO)


@app.middleware("http")
async def medir(request: Request, call_next):
    """Cuenta solicitudes por ruta y código HTTP y mide la latencia total de la API."""
    ruta = request.url.path
    if ruta == "/metrics":
        return await call_next(request)
    t0 = time.perf_counter()
    obs.EN_CURSO.inc()
    codigo = 500
    try:
        resp = await call_next(request)
        codigo = resp.status_code
        return resp
    finally:
        obs.EN_CURSO.dec()
        obs.SOLICITUDES.labels(ruta=ruta, codigo=str(codigo)).inc()
        if ruta == "/predict":
            obs.LATENCIA.labels(etapa="total_api").observe(time.perf_counter() - t0)


def _admin(token: str | None):
    esperado = os.getenv("OVARA_ADMIN_TOKEN")
    if not esperado or token != esperado:
        raise HTTPException(403, "Administración deshabilitada o token inválido")


@app.get("/metrics")
def metricas():
    datos, tipo = obs.exportar_metricas()
    return Response(datos, media_type=tipo)


@app.get("/health")
def salud():
    m = estado["motor"]
    cuerpo = {"estado": "ok" if m else "sin_modelo", "version_api": VERSION_API, "modelo_cargado": m is not None,
              "modo_prueba": bool(m and m.info()["modo_prueba"]), "error": estado["error"],
              "version_modelo": m.cfg.get("version") if m else None}
    return JSONResponse(cuerpo, status_code=200 if m else 503)


@app.get("/info")
def info():
    m = estado["motor"]
    if not m:
        raise HTTPException(503, estado["error"] or "Modelo no cargado")
    return {**m.info(), "version_api": VERSION_API, "aviso": AVISO}


@app.post("/predict")
async def predecir(request: Request, imagen: UploadFile = File(..., description="Ultrasonido en modo B (jpg/png)"),
                   gradcam: bool = Query(True, description="Calcular mapa de atención (más lento)")):
    rid = request.headers.get("X-Request-ID") or obs.nuevo_id()
    m = estado["motor"]
    if not m:
        raise HTTPException(503, estado["error"] or "Modelo no cargado")
    if imagen.content_type not in TIPOS:
        raise HTTPException(415, f"Tipo de archivo no soportado ({imagen.content_type}). Usa JPG o PNG.")
    datos = await imagen.read(MAX_BYTES + 1)
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, f"La imagen supera {MAX_BYTES // (1024 * 1024)} MB")
    try:
        img = Image.open(io.BytesIO(datos)); img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "No se pudo leer la imagen")
    from starlette.concurrency import run_in_threadpool

    def ejecutar():
        with obs.traza("ovara_analisis", "CHAIN", {"request_id": rid, "gradcam": gradcam}, raiz=True) as sp:
            caos.aplicar()                                   # sin efecto salvo en simulaciones
            r = m.analizar(img, gradcam)
            if sp:
                sp.set_outputs({k: r[k] for k in ("probabilidad", "alerta", "no_concluyente", "version_modelo")})
            return r, obs.id_traza_actual()

    t0 = time.perf_counter()
    try:
        resultado, trace_id = await run_in_threadpool(ejecutar)
    except RuntimeError as e:
        obs.log_evento("prediccion_error", logging.ERROR, request_id=rid, error=str(e),
                       version_modelo=m.cfg.get("version"), latencia_ms=round(1000 * (time.perf_counter() - t0), 1))
        raise HTTPException(500, "Error interno al analizar la imagen")
    t = resultado["tiempos_ms"]
    for etapa in ("segmentacion", "clasificacion", "espera"):
        obs.LATENCIA.labels(etapa=etapa).observe(t[etapa] / 1000)
    obs.PROBABILIDAD.observe(resultado["probabilidad"])
    obs.ALERTAS_MODELO.labels(alerta=str(resultado["alerta"]).lower()).inc()
    ac = resultado["acuerdo"]
    obs.ACUERDO.observe(max(ac["redes_en_alerta"], ac["redes_total"] - ac["redes_en_alerta"]) / ac["redes_total"])
    if resultado["fuera_distribucion"]:
        obs.FUERA_DISTRIBUCION.inc()
    obs.log_evento("prediccion", request_id=rid, trace_id=trace_id, imagen_hash=obs.hash_corto(datos),
                   version_modelo=resultado["version_modelo"], umbral=resultado["umbral"],
                   probabilidad=resultado["probabilidad"], alerta=resultado["alerta"],
                   no_concluyente=resultado["no_concluyente"], fuera_distribucion=resultado["fuera_distribucion"],
                   redes_en_alerta=ac["redes_en_alerta"], desviacion_redes=ac["desviacion_probabilidades"],
                   regiones=resultado["lesion"]["regiones_detectadas"], gradcam=gradcam,
                   latencia_ms=round(1000 * (time.perf_counter() - t0), 1), tiempos_ms=t,
                   caracteristicas=resultado["caracteristicas"])
    return {"archivo": imagen.filename, "request_id": rid, "trace_id": trace_id, **resultado, "aviso": AVISO}


# ------------------------------------------------------------------------------------------------ administración
@app.get("/admin/estado")
def admin_estado():
    m = estado["motor"]
    return {"version_modelo": m.cfg.get("version") if m else None, "ruta_modelo": estado["ruta_modelo"],
            "umbral": m.umbral if m else None, "guardia_ood": m.guardia_ood if m else None, "caos": caos.estado()}


@app.post("/admin/modelo")
def admin_modelo(cuerpo: dict = Body(...), x_admin_token: str | None = Header(None)):
    """Cambia la versión en servicio: {"version": "v1.0.0"} → carga RAIZ_VERSIONES/v1.0.0 (rollback o despliegue)."""
    _admin(x_admin_token)
    ruta = (RAIZ_VERSIONES / str(cuerpo.get("version", ""))).resolve()
    if RAIZ_VERSIONES.resolve() not in ruta.parents or not (ruta / "modelo_ovara.json").exists():
        raise HTTPException(404, f"Versión no encontrada: {cuerpo.get('version')}")
    anterior = estado["motor"].cfg.get("version") if estado["motor"] else None
    with _cambio:
        guardia = estado["motor"].guardia_ood if estado["motor"] else None
        motor = cargar_motor(ruta)
        if guardia:
            motor.guardia_ood = guardia
    obs.log_evento("cambio_de_modelo", logging.WARNING, anterior=anterior, nueva=motor.cfg.get("version"),
                   motivo=cuerpo.get("motivo"))
    return {"anterior": anterior, "actual": motor.cfg.get("version"), "segundos_carga": round(motor.t_carga, 2)}


@app.post("/admin/guardia")
def admin_guardia(cuerpo: dict = Body(...), x_admin_token: str | None = Header(None)):
    """Activa/desactiva la guardia de imágenes fuera de distribución: {"activa": true, "limites": {...}}."""
    _admin(x_admin_token)
    m = estado["motor"]
    if not m:
        raise HTTPException(503, "Modelo no cargado")
    m.guardia_ood = {"activa": bool(cuerpo.get("activa")), "limites": cuerpo.get("limites", m.guardia_ood.get("limites", {}))}
    obs.log_evento("guardia_ood", logging.WARNING, **m.guardia_ood, motivo=cuerpo.get("motivo"))
    return m.guardia_ood


@app.post("/admin/caos")
def admin_caos(cuerpo: dict = Body(...), x_admin_token: str | None = Header(None)):
    """Inyecta fallas para simulación: {"latencia_ms": 4000, "tasa_error": 0.0}. Enviar ceros para limpiar."""
    _admin(x_admin_token)
    caos.configurar(cuerpo.get("latencia_ms"), cuerpo.get("tasa_error"))
    obs.log_evento("caos_configurado", logging.WARNING, **caos.estado())
    return caos.estado()
