"""OVARA · Evaluación de equidad (fairness) y sesgos por subgrupo en el conjunto de prueba MMOTU (469 imágenes)."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent / "resultados"
C = json.loads((OUT / "cache_test.json").read_text())
UMBRAL = 0.28
NOMBRES = {0: "Endometrioma (quiste de chocolate)", 1: "Cistoadenoma seroso", 2: "Teratoma", 3: "Tumor de células de la teca",
           4: "Quiste simple", 5: "Ovario normal", 6: "Cistoadenoma mucinoso", 7: "Cistoadenocarcinoma seroso de alto grado"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0, c - m), 3), round(min(1, c + m), 3))


def metricas(filas, idx=None):
    y = np.array([f["clase"] == 0 for f in filas])
    p = np.array([np.mean(f["probs"] if idx is None else [f["probs"][i] for i in idx]) for f in filas])
    a = p >= UMBRAL
    tp, fp, fn, tn = int((a & y).sum()), int((a & ~y).sum()), int((~a & y).sum()), int((~a & ~y).sum())
    r = {"n": len(filas), "positivos": int(y.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
         "recall": round(tp / (tp + fn), 3) if tp + fn else None, "recall_ic": wilson(tp, tp + fn),
         "fpr": round(fp / (fp + tn), 3) if fp + tn else None, "fpr_ic": wilson(fp, fp + tn),
         "precision": round(tp / (tp + fp), 3) if tp + fp else None,
         "tasa_alerta": round(float(a.mean()), 3)}
    if 0 < y.sum() < len(y):
        r["auc"] = round(float(roc_auc_score(y, p)), 3)
    return r


def por_grupo(clave_fn, nombre):
    grupos = {}
    for f in C:
        grupos.setdefault(clave_fn(f), []).append(f)
    return {"variable": nombre, "grupos": {str(k): metricas(v) for k, v in sorted(grupos.items(), key=lambda kv: str(kv[0]))}}


def terciles(clave):
    v = np.array([clave(f) for f in C])
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    return lambda f: ("1 bajo" if clave(f) <= q1 else "2 medio" if clave(f) <= q2 else "3 alto"), (round(q1, 3), round(q2, 3))


res = {"global": metricas(C)}
# subconjuntos del ensamble (definidos a priori, sin mirar el test)
sub = json.loads((OUT / "subconjuntos.json").read_text())
res["ensambles"] = {k: metricas(C, v) for k, v in sub.items()}
res["ensambles"]["sub20"] = res["global"]

# 1) Falsas alarmas por tipo de lesión (solo negativos) y detección por tipo
res["por_tipo"] = {NOMBRES[c]: metricas([f for f in C if f["clase"] == c]) for c in range(8)}

# 2) Subgrupos por características de la imagen (posibles sesgos de equipo/protocolo)
fb, cb = terciles(lambda f: f["car"]["brillo"])
fc, cc = terciles(lambda f: f["car"]["contraste"])
fa, ca = terciles(lambda f: f["area"])
res["brillo"] = por_grupo(fb, "brillo") | {"cortes": cb}
res["contraste"] = por_grupo(fc, "contraste") | {"cortes": cc}
res["tamano_lesion"] = por_grupo(fa, "área de la lesión segmentada") | {"cortes": ca}
res["resolucion"] = por_grupo(lambda f: "1 < 700 px" if f["w"] < 700 else "2 700–999 px" if f["w"] < 1000 else "3 ≥ 1000 px",
                              "ancho de la imagen (proxy de equipo)")
res["regiones"] = por_grupo(lambda f: "0 sin región" if f["regiones"] == 0 else "1 una región" if f["regiones"] == 1
                            else "2 varias regiones", "regiones detectadas")
res["color"] = por_grupo(lambda f: "1 gris (sat. < 0.02)" if f["car"]["saturacion"] < 0.02 else "2 con color/marcas",
                         "imagen en grises o con color")

# brechas (equal opportunity = diferencia de recall; equalized odds = máx. diferencia de recall o FPR)
brechas = {}
for k in ("brillo", "contraste", "tamano_lesion", "resolucion", "regiones", "color"):
    g = [v for v in res[k]["grupos"].values() if v["positivos"] >= 5 and v["n"] - v["positivos"] >= 5]
    rec = [v["recall"] for v in g if v["recall"] is not None]
    fpr = [v["fpr"] for v in g if v["fpr"] is not None]
    brechas[k] = {"brecha_recall": round(max(rec) - min(rec), 3) if len(rec) > 1 else None,
                  "brecha_fpr": round(max(fpr) - min(fpr), 3) if len(fpr) > 1 else None,
                  "grupos_validos": len(g)}
res["brechas"] = brechas
(OUT / "fairness.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps({"global": res["global"], "ensambles": res["ensambles"], "brechas": brechas}, indent=1, ensure_ascii=False))
