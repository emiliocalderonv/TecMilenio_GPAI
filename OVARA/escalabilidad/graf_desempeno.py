import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent / "resultados"
B = json.loads((E / "bench.json").read_text())
M = {json.loads(l)["modo"]: json.loads(l) for l in (E / "mem.jsonl").read_text().splitlines()}
CO = json.loads((E / "costos.json").read_text())
S1, S2, S3, T2, REJ = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True, "grid.color": REJ, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": REJ, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "legend.frameon": False})

# 1) latencia p50 / p95 por configuración
confs = [("PyTorch actual + Grad‑CAM (2 vCPU)", B["gradcam_2h"]), ("PyTorch sin Grad‑CAM (2 vCPU)", B["actual_2h"]),
         ("PyTorch sin Grad‑CAM (1 vCPU)", B["actual_1h"]), ("ONNX Runtime (2 hilos)", B["onnx"]),
         ("ONNX Runtime (1 hilo)", M["onnx"]), ("ONNX INT8 dinámico (2 hilos)", B["onnx_int8"]),
         ("ONNX 10 redes (1 hilo)", M["onnx_sub10"]), ("Grad‑CAM 3 redes bajo demanda", B["gradcam3_2h"])]
fig, ax = plt.subplots(figsize=(9, 4.2))
y = np.arange(len(confs))[::-1]
p50 = [c[1]["p50_s"] for c in confs]; p95 = [c[1]["p95_s"] for c in confs]
ax.barh(y + 0.18, p50, height=0.34, color=S1, label="p50 (estudio típico)")
ax.barh(y - 0.18, p95, height=0.34, color=S2, label="p95 (95 % de los estudios)")
for yi, a, b in zip(y, p50, p95):
    ax.text(b + 0.04, yi - 0.18, f"{b:.2f} s", va="center", fontsize=7.5, color=T2)
    ax.text(a + 0.04, yi + 0.18, f"{a:.2f} s", va="center", fontsize=7.5, color=T2)
ax.axvline(3, color=T2, ls="--", lw=1); ax.text(3.03, y[0] + 0.4, "objetivo 3 s", fontsize=7.5, color=T2)
ax.set_yticks(y); ax.set_yticklabels([c[0] for c in confs]); ax.set_xlim(0, 3.4); ax.set_xlabel("segundos por estudio")
ax.set_title("Latencia por configuración (40 imágenes del conjunto de prueba)", loc="left"); ax.legend(loc="upper right", bbox_to_anchor=(0.97, 0.78))
fig.tight_layout(); fig.savefig(E.parent / "figuras/latencia.png", dpi=160); plt.close(fig)

# 2) rendimiento por vCPU y escalamiento vertical vs horizontal
par = [json.loads((E / f).read_text()) for f in ("par1.json", "par2.json")]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
ef = [("PyTorch + Grad‑CAM", B["gradcam_2h"]["throughput_img_por_s"] / 2), ("PyTorch sin Grad‑CAM", B["actual_2h"]["throughput_img_por_s"] / 2),
      ("ONNX 2 hilos", B["onnx"]["throughput_img_por_s"] / 2), ("ONNX mini‑lote de 4", B["lote4"]["throughput_img_por_s"] / 2),
      ("ONNX 1 hilo", M["onnx"]["throughput_img_por_s"]), ("ONNX 10 redes, 1 hilo", M["onnx_sub10"]["throughput_img_por_s"])]
ax = axs[0]; x = np.arange(len(ef))
ax.bar(x, [e[1] for e in ef], color=[S2, S2, S1, S1, S3, S3], width=0.6)
for xi, e in zip(x, ef):
    ax.text(xi, e[1] + 0.03, f"{e[1]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([e[0] for e in ef], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("estudios por segundo por vCPU"); ax.set_title("Eficiencia: estudios por segundo por cada vCPU pagado", loc="left")
ax.text(0.01, 0.97, "naranja: PyTorch · azul: ONNX con 2 hilos · verde: ONNX con 1 hilo", transform=ax.transAxes, fontsize=7.5, color=T2, va="top")
ax = axs[1]
v = [B["onnx"]["throughput_img_por_s"], sum(p["throughput_img_por_s"] for p in par)]
ax.bar([0, 1], v, color=[S2, S3], width=0.55)
for i, t in enumerate(v):
    ax.text(i, t + 0.04, f"{t:.2f} est./s", ha="center", fontsize=8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Vertical:\n1 copia × 2 hilos", "Horizontal:\n2 copias × 1 hilo"], fontsize=8)
ax.set_title("Mismos 2 vCPU, distinta forma de escalar", loc="left"); ax.set_ylabel("estudios por segundo (total)")
fig.tight_layout(); fig.savefig(E.parent / "figuras/eficiencia.png", dpi=160); plt.close(fig)

# 3) costo mensual por escenario
esc = CO["escenarios"]; nombres = list(esc)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]; x = np.arange(len(nombres)); w = 0.26
for i, (k, col, et) in enumerate((("A", S2, "Actual"), ("B", S1, "Optimizado"), ("C", S3, "Optimizado + 10 redes"))):
    vals = [esc[n][k]["total"] for n in nombres]
    ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=et)
    for xi, vv, n in zip(x, vals, nombres):
        if k == "A" and not esc[n]["A"]["dentro_capacidad"]:
            ax.text(xi - w - 0.05, vv - 60, "excede\ncapacidad", color="white", fontweight="bold", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([f"{n}\n{esc[n]['volumen'] / 1000:,.0f} mil/mes" if esc[n]['volumen'] < 1e6 else f"{n}\n{esc[n]['volumen'] / 1e6:.0f} M/mes" for n in nombres], fontsize=7.5)
ax.set_ylabel("USD por mes"); ax.set_title("Costo mensual total (cómputo + plataforma)", loc="left"); ax.legend(fontsize=8)
ax = axs[1]
for k, col, et in (("A", S2, "Actual"), ("B", S1, "Optimizado"), ("C", S3, "Optimizado + 10 redes")):
    ax.plot(x, [esc[n][k]["por_estudio_centavos_usd"] for n in nombres], marker="o", color=col, lw=2, label=et)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(nombres, fontsize=8)
ax.set_ylabel("centavos de dólar por estudio (escala log)"); ax.set_title("Costo por estudio", loc="left"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(E.parent / "figuras/costos.png", dpi=160); plt.close(fig)

# 4) memoria y arranque
items = [("PyTorch 20 redes\n(con Grad‑CAM)", M["pytorch"]), ("ONNX 20 redes", M["onnx"]), ("ONNX 20 redes\nmini‑lote 4", M["onnx_lote4"]),
         ("ONNX 10 redes", M["onnx_sub10"])]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, clave, et, col in ((axs[0], "rss_pico_mb", "memoria pico (MB)", S1), (axs[1], "carga_s", "tiempo de carga del modelo (s)", S3)):
    v = [i[1][clave] for i in items]
    ax.bar(range(len(items)), v, color=col, width=0.55)
    for xi, t in enumerate(v):
        ax.text(xi, t * 1.02, f"{t:,.0f}" if clave == "rss_pico_mb" else f"{t:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items], fontsize=8); ax.set_title(et[0].upper() + et[1:], loc="left")
fig.tight_layout(); fig.savefig(E.parent / "figuras/memoria.png", dpi=160); plt.close(fig)
print("ok")
