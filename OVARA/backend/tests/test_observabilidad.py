"""Pruebas de observabilidad: métricas Prometheus, logs/IDs, administración protegida, caos y guardia OOD."""
import os

import pytest

os.environ.setdefault("OVARA_MODO_PRUEBA", "1")
os.environ.setdefault("OVARA_MODELOS", "/ruta/que/no/existe")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from test_api import ultrasonido_sintetico  # noqa: E402

TOKEN = {"X-Admin-Token": "prueba"}


@pytest.fixture(scope="module")
def cliente():
    os.environ["OVARA_ADMIN_TOKEN"] = "prueba"
    with TestClient(app) as c:
        yield c
    os.environ.pop("OVARA_ADMIN_TOKEN", None)


def analizar(c, **kw):
    return c.post("/predict?gradcam=false", files={"imagen": ("u.jpg", ultrasonido_sintetico(), "image/jpeg")}, **kw)


def test_metricas_y_trazabilidad(cliente):
    r = analizar(cliente, headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200
    j = r.json()
    assert j["request_id"] == "abc123" and "caracteristicas" in j and "version_modelo" in j
    m = cliente.get("/metrics").text
    for nombre in ("ovara_solicitudes_total", "ovara_latencia_segundos_bucket", "ovara_probabilidad_endometrioma",
                   "ovara_alertas_modelo_total", "ovara_modelo_info"):
        assert nombre in m


def test_admin_requiere_token(cliente):
    assert cliente.post("/admin/caos", json={"latencia_ms": 10}).status_code == 403
    assert cliente.post("/admin/caos", json={"latencia_ms": 10}, headers={"X-Admin-Token": "otro"}).status_code == 403


def test_caos_provoca_error_y_se_limpia(cliente):
    assert cliente.post("/admin/caos", json={"tasa_error": 1.0}, headers=TOKEN).json()["tasa_error"] == 1.0
    assert analizar(cliente).status_code == 500
    cliente.post("/admin/caos", json={"latencia_ms": 0, "tasa_error": 0}, headers=TOKEN)
    assert analizar(cliente).status_code == 200
    assert 'codigo="500"' in cliente.get("/metrics").text


def test_guardia_ood_marca_no_concluyente(cliente):
    limites = {"brillo": [0.9, 1.0]}                      # ninguna imagen real cumple: todo queda fuera
    r = cliente.post("/admin/guardia", json={"activa": True, "limites": limites}, headers=TOKEN)
    assert r.status_code == 200 and r.json()["activa"] is True
    j = analizar(cliente).json()
    assert j["fuera_distribucion"] is True and j["no_concluyente"] is True and j["alerta"] is False
    cliente.post("/admin/guardia", json={"activa": False}, headers=TOKEN)
    assert analizar(cliente).json()["no_concluyente"] is False


def test_cambio_de_version_inexistente(cliente):
    assert cliente.post("/admin/modelo", json={"version": "../../etc"}, headers=TOKEN).status_code == 404
