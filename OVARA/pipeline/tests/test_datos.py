"""
OVARA · Pruebas automáticas de DATOS (corren en el CI en cada cambio).

Validan que los datos que usa el sistema tengan la forma y los valores esperados:
  - Imágenes de ejemplo y sus etiquetas (ejemplos/etiquetas.csv).
  - Predicciones de referencia del modelo validado (evidencias/referencia/predicciones_validadas.csv).
  - Distribuciones de referencia para detectar deriva (monitoreo/referencia_deriva.json).
  - Que las imágenes de ejemplo estén dentro del dominio de entrenamiento (no hay deriva en los datos versionados).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "backend"))
from app.observabilidad import caracteristicas_imagen  # noqa: E402

CLASES = {0: "quiste_chocolate", 1: "cistoadenoma_seroso", 2: "teratoma", 3: "tumor_celulas_teca", 4: "quiste_simple",
          5: "ovario_normal", 6: "cistoadenoma_mucinoso", 7: "cistoadenocarcinoma_seroso_alto_grado"}
UMBRAL = 0.28


def leer_csv(ruta: Path) -> list[dict]:
    with ruta.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def etiquetas():
    return leer_csv(RAIZ / "ejemplos" / "etiquetas.csv")


@pytest.fixture(scope="module")
def referencia():
    return leer_csv(RAIZ / "evidencias" / "referencia" / "predicciones_validadas.csv")


@pytest.fixture(scope="module")
def ref_deriva():
    return json.loads((RAIZ / "monitoreo" / "referencia_deriva.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ esquema de etiquetas
def test_etiquetas_esquema(etiquetas):
    assert etiquetas, "etiquetas.csv está vacío"
    assert set(etiquetas[0]) == {"archivo", "clase", "clase_nombre", "endometrioma"}
    archivos = [e["archivo"] for e in etiquetas]
    assert len(archivos) == len(set(archivos)), "hay archivos duplicados"


def test_etiquetas_valores_consistentes(etiquetas):
    for e in etiquetas:
        clase = int(e["clase"])
        assert clase in CLASES, f"clase fuera de rango en {e['archivo']}"
        assert e["clase_nombre"].startswith(CLASES[clase].split("_")[0]), f"nombre de clase inconsistente en {e['archivo']}"
        assert int(e["endometrioma"]) == int(clase == 0), f"etiqueta binaria inconsistente en {e['archivo']}"


def test_etiquetas_balance_minimo(etiquetas):
    pos = sum(int(e["endometrioma"]) for e in etiquetas)
    assert pos >= 3 and len(etiquetas) - pos >= 3, "la galería debe tener casos con y sin endometrioma"


# ------------------------------------------------------------------------------------------ imágenes
def test_imagenes_existen_y_se_leen(etiquetas):
    for e in etiquetas:
        ruta = RAIZ / "ejemplos" / e["archivo"]
        assert ruta.exists(), f"falta la imagen {e['archivo']}"
        with Image.open(ruta) as im:
            im.verify()


def test_imagenes_tamano_y_modo(etiquetas):
    for e in etiquetas:
        with Image.open(RAIZ / "ejemplos" / e["archivo"]) as im:
            assert im.mode in ("RGB", "L"), f"modo de color inesperado en {e['archivo']}: {im.mode}"
            assert 200 <= min(im.size) and max(im.size) <= 4096, f"tamaño fuera de rango en {e['archivo']}: {im.size}"


def test_ejemplos_dentro_del_dominio(etiquetas, ref_deriva):
    """Las imágenes versionadas deben estar dentro de los límites de la guardia fuera de distribución."""
    lim = {c: ref_deriva["caracteristicas"][c]["limites_ood"] for c in ("brillo", "contraste", "saturacion", "nitidez")}
    fuera = []
    for e in etiquetas:
        with Image.open(RAIZ / "ejemplos" / e["archivo"]) as im:
            car = caracteristicas_imagen(im)
        if any(not lo <= car[c] <= hi for c, (lo, hi) in lim.items()):
            fuera.append(e["archivo"])
    assert len(fuera) <= len(etiquetas) * 0.20, f"demasiadas imágenes fuera de dominio: {fuera}"


# ------------------------------------------------------------------------------------------ referencia del modelo
def test_referencia_completa(referencia):
    assert len(referencia) == 469, "la referencia debe tener las 469 imágenes del conjunto de prueba"
    assert sum(int(r["endometrioma"]) for r in referencia) == 110


def test_referencia_valores(referencia):
    for r in referencia:
        p = float(r["prob_endometrioma"])
        assert 0.0 <= p <= 1.0
        assert int(r["alerta"]) == int(p >= UMBRAL), f"alerta inconsistente con el umbral en {r['archivo']}"


def test_referencia_metricas_minimas(referencia):
    y = np.array([int(r["endometrioma"]) for r in referencia])
    a = np.array([int(r["alerta"]) for r in referencia])
    recall = (a & y).sum() / y.sum()
    precision = (a & y).sum() / a.sum()
    assert recall >= 0.80, f"la referencia no cumple la sensibilidad mínima: {recall:.3f}"
    assert precision >= 0.70, f"la referencia no cumple la precisión mínima: {precision:.3f}"


def test_ejemplos_estan_en_referencia(etiquetas, referencia):
    ref = {r["archivo"]: r for r in referencia}
    for e in etiquetas:
        assert e["archivo"] in ref, f"{e['archivo']} no está en la referencia"
        assert int(ref[e["archivo"]]["endometrioma"]) == int(e["endometrioma"])


# ------------------------------------------------------------------------------------------ referencia de deriva
def test_referencia_deriva(ref_deriva):
    for c in ("brillo", "contraste", "saturacion", "nitidez", "area_lesion"):
        r = ref_deriva["caracteristicas"][c]
        assert len(r["deciles"]) == 9 and all(a <= b for a, b in zip(r["deciles"], r["deciles"][1:])), f"deciles inválidos: {c}"
        lo, hi = r["limites_ood"]
        assert lo < hi
        assert len(r["muestra"]) >= 100
    assert 0.05 < ref_deriva["tasa_alertas"] < 0.6
