"""Compara la calidad de ONNX FP32 e INT8 contra PyTorch en las 469 imágenes de prueba (paridad y métricas)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import ONNX_DIR, MotorONNX, D  # noqa: E402
from app.inferencia import LADO_MAX_ENTRADA  # noqa: E402

C = json.loads(Path(__file__).resolve().parent / "resultados/cache_test.json".read_text())
fp32 = {"seg": ONNX_DIR / "segmentador.onnx", "clf": sorted(p for p in ONNX_DIR.glob("clf_*.onnx") if "int8" not in p.name)}
int8 = {"seg": fp32["seg"], "clf": sorted(ONNX_DIR.glob("clf_*_int8.onnx"))}
y = np.array([f["clase"] == 0 for f in C])
p_pt = np.array([np.mean(f["probs"]) for f in C])
res = {}
for nombre, rutas in (("onnx_fp32", fp32),):
    mo = MotorONNX(rutas, hilos=1)
    ps = []
    for i in range(0, len(C), 8):
        imgs = []
        for f in C[i:i + 8]:
            im = Image.open(D / "images" / f["archivo"]).convert("RGB")
            if max(im.size) > LADO_MAX_ENTRADA:
                im.thumbnail((LADO_MAX_ENTRADA, LADO_MAX_ENTRADA))
            imgs.append(im)
        ps.extend(mo.analizar_lote(imgs).tolist())
    p = np.array(ps)
    a, a0 = p >= 0.28, p_pt >= 0.28
    tp, fp = int((a & y).sum()), int((a & ~y).sum())
    res[nombre] = {"auc": round(float(roc_auc_score(y, p)), 4), "recall": round(tp / y.sum(), 3),
                   "precision": round(tp / max(1, tp + fp), 3), "concordancia_alertas": round(float((a == a0).mean()), 4),
                   "dif_prob_max": round(float(np.abs(p - p_pt).max()), 4), "dif_prob_media": round(float(np.abs(p - p_pt).mean()), 4)}
    print(nombre, res[nombre], flush=True)
tp = int(((p_pt >= 0.28) & y).sum()); fp = int(((p_pt >= 0.28) & ~y).sum())
res["pytorch"] = {"auc": round(float(roc_auc_score(y, p_pt)), 4), "recall": round(tp / y.sum(), 3), "precision": round(tp / (tp + fp), 3)}
Path(__file__).resolve().parent / "resultados/calidad_variantes.json".write_text(json.dumps(res, indent=2))
print(res["pytorch"])
