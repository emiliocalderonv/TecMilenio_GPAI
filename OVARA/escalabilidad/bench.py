"""
OVARA · Pruebas de desempeño para el rediseño de escalabilidad (Actividad 9).

Mide latencia (p50/p95), throughput y memoria de varias configuraciones de inferencia:
  actual        U-Net + 20 CNN en PyTorch, una imagen a la vez (lo que corre hoy)
  gradcam       igual que actual, pero con mapa de atención
  onnx          mismas 20 redes exportadas a ONNX Runtime (optimización de grafo)
  onnx_int8     ONNX Runtime con cuantización dinámica INT8
  sub10/sub5    ensamble reducido (10 o 5 redes) en ONNX Runtime
  lote4/lote8   agrupar 4 u 8 estudios por pasada (micro-batching) en ONNX Runtime
También mide la escalabilidad con 1 y 2 hilos y el tiempo de arranque.
"""
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from PIL import Image  # noqa: E402

from app.inferencia import TAM_CLF, TAM_SEG, TF_CLF, TF_SEG, LADO_MAX_ENTRADA, MotorOVARA, caja_recorte, componentes  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MOD = Path(os.getenv("OVARA_MODELOS", Path(__file__).resolve().parents[1] / "modelos"))
D = Path(os.getenv("MMOTU_2D", "datos/OTU_2d"))
OUT = Path(__file__).resolve().parent / "resultados"
ONNX_DIR = Path(__file__).resolve().parent / "onnx"
ONNX_DIR.mkdir(exist_ok=True)
proc = psutil.Process()


def rss_mb():
    return proc.memory_info().rss / 2**20


def cargar_imagenes(n=40, semilla=5):
    filas = [l.split() for l in open(D / "val_cls.txt") if len(l.split()) == 2]
    random.Random(semilla).shuffle(filas)
    imgs = []
    for a, _ in filas[:n]:
        im = Image.open(D / "images" / a).convert("RGB")
        if max(im.size) > LADO_MAX_ENTRADA:
            im.thumbnail((LADO_MAX_ENTRADA, LADO_MAX_ENTRADA))
        imgs.append(im)
    return imgs


def resumen(tiempos, n_img=None):
    t = np.array(tiempos)
    n_img = n_img or len(t)
    return {"p50_s": round(float(np.percentile(t, 50)), 3), "p95_s": round(float(np.percentile(t, 95)), 3),
            "media_s": round(float(t.mean()), 3), "throughput_img_por_s": round(n_img / float(t.sum()), 3)}


# ------------------------------------------------------------------------------------------ PyTorch (actual)
def medir_pytorch(motor, imgs, gradcam=False):
    motor.analizar(imgs[0], gradcam)                      # calentamiento
    ts = []
    for im in imgs:
        t0 = time.perf_counter(); motor.analizar(im, gradcam); ts.append(time.perf_counter() - t0)
    return resumen(ts)


# ------------------------------------------------------------------------------------------ ONNX Runtime
def exportar_onnx(motor):
    import onnxruntime  # noqa: F401
    rutas = {}
    seg = ONNX_DIR / "segmentador.onnx"
    if not seg.exists():
        torch.onnx.export(motor.segmentador, torch.randn(1, 3, TAM_SEG, TAM_SEG), seg, input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
    rutas["seg"] = seg
    rutas["clf"] = []
    for k, (arch, net) in enumerate(motor.clasificadores):
        r = ONNX_DIR / f"clf_{k:02d}_{arch}.onnx"
        if not r.exists():
            torch.onnx.export(net, torch.randn(1, 3, TAM_CLF, TAM_CLF), r, input_names=["x"], output_names=["y"],
                              dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
        rutas["clf"].append(r)
    return rutas


def cuantizar(rutas):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = {"seg": rutas["seg"], "clf": []}
    for r in rutas["clf"]:
        rq = r.with_name(r.stem + "_int8.onnx")
        if not rq.exists():
            quantize_dynamic(str(r), str(rq), weight_type=QuantType.QInt8)
        q["clf"].append(rq)
    return q


class MotorONNX:
    def __init__(self, rutas, idx=None, hilos=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = hilos
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.seg = ort.InferenceSession(str(rutas["seg"]), so, providers=prov)
        sel = rutas["clf"] if idx is None else [rutas["clf"][i] for i in idx]
        self.clf = [ort.InferenceSession(str(r), so, providers=prov) for r in sel]

    def recortes(self, imgs):
        xs = np.stack([TF_SEG(im).numpy() for im in imgs])
        ps = 1 / (1 + np.exp(-self.seg.run(None, {"x": xs})[0]))
        out = []
        for im, p in zip(imgs, ps):
            p = F.interpolate(torch.from_numpy(p[None]), size=(im.height, im.width), mode="bilinear",
                              align_corners=False)[0, 0].numpy()
            reg = componentes(p >= 0.5, 0.005)
            caja = caja_recorte(reg[0]) if reg else None
            out.append(TF_CLF(im.crop(caja) if caja else im).numpy())
        return np.stack(out)

    def analizar_lote(self, imgs):
        x = self.recortes(imgs)
        probs = np.stack([1 / (1 + np.exp(-s.run(None, {"x": x})[0].reshape(-1))) for s in self.clf], axis=1)
        return probs.mean(axis=1)


def medir_onnx(motor_onnx, imgs, lote=1):
    motor_onnx.analizar_lote(imgs[:lote])
    ts = []
    for i in range(0, len(imgs) - lote + 1, lote):
        t0 = time.perf_counter(); motor_onnx.analizar_lote(imgs[i:i + lote]); ts.append(time.perf_counter() - t0)
    r = resumen(ts, n_img=len(ts) * lote)
    r["lote"] = lote
    return r


def main():
    res = {"cpu": os.cpu_count(), "torch": torch.__version__}
    imgs = cargar_imagenes(40)
    base = rss_mb()
    for hilos in (2, 1):
        gc.collect()
        t0 = time.perf_counter()
        m = MotorOVARA(MOD, hilos=hilos)
        res[f"arranque_s_{hilos}h"] = round(time.perf_counter() - t0, 2)
        res[f"ram_modelo_mb_{hilos}h"] = round(rss_mb() - base, 0)
        res[f"actual_{hilos}h"] = medir_pytorch(m, imgs)
        print(hilos, res[f"actual_{hilos}h"], flush=True)
        if hilos == 2:
            res["gradcam_2h"] = medir_pytorch(m, imgs[:15], gradcam=True)
            print("gradcam", res["gradcam_2h"], flush=True)
            todas = m.clasificadores
            m.clasificadores = todas[5:8]                 # explicación bajo demanda con 3 redes
            res["gradcam3_2h"] = medir_pytorch(m, imgs[:15], gradcam=True)
            print("gradcam3", res["gradcam3_2h"], flush=True)
            m.clasificadores = todas
            rutas = exportar_onnx(m)
            rq = cuantizar(rutas)
        del m
    torch.set_num_threads(2)
    sel10 = json.loads((OUT / "subconjuntos.json").read_text())["sub10"]
    sel5 = json.loads((OUT / "subconjuntos.json").read_text())["sub5"]
    for nombre, rut, idx, lote, h in [("onnx", rutas, None, 1, 2), ("onnx_1h", rutas, None, 1, 1),
                                      ("onnx_int8", rq, None, 1, 2), ("sub10", rutas, sel10, 1, 2),
                                      ("sub5", rutas, sel5, 1, 2), ("lote4", rutas, None, 4, 2), ("lote8", rutas, None, 8, 2),
                                      ("sub10_lote4", rutas, sel10, 4, 2)]:
        gc.collect()
        b = rss_mb()
        mo = MotorONNX(rut, idx, hilos=h)
        r = medir_onnx(mo, imgs, lote)
        r["ram_mb"] = round(rss_mb() - b, 0)
        res[nombre] = r
        print(nombre, r, flush=True)
        del mo
    tam = {"pytorch_mb": round(sum(f.stat().st_size for f in MOD.glob("*.pt")) / 2**20, 1),
           "onnx_mb": round(sum(f.stat().st_size for f in ONNX_DIR.glob("*.onnx") if "int8" not in f.name) / 2**20, 1),
           "onnx_int8_mb": round((sum(f.stat().st_size for f in ONNX_DIR.glob("*_int8.onnx")) +
                                  (ONNX_DIR / "segmentador.onnx").stat().st_size) / 2**20, 1)}
    res["tamanos"] = tam
    (OUT / "bench.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
