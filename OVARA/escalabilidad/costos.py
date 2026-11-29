"""OVARA · Modelo de costos FinOps (Cloud Run, Tier 1, USD) con tiempos medidos en bench.json / mem.jsonl."""
import json
import math
from pathlib import Path

E = Path(__file__).resolve().parent / "resultados"
B = json.loads((E / "bench.json").read_text())
M = {json.loads(l)["modo"]: json.loads(l) for l in (E / "mem.jsonl").read_text().splitlines()}

# Precios Cloud Run (Tier 1, USD; https://cloud.google.com/run/pricing, consultado 21-nov-2026)
P = {"cpu": 0.000024, "mem": 0.0000025, "cpu_idle": 0.0000025, "mem_idle": 0.0000025, "req_m": 0.40,
     "cpu_inst": 0.000018, "mem_inst": 0.000002, "l4": 0.0001867, "cud_cloudrun": 0.17}
MES_S = 730 * 3600                      # segundos en un mes
HORARIO_S = 12 * 26 * 3600              # 12 h × 26 días de consulta
PICO, UTIL, EN_HORARIO = 3.0, 0.7, 0.8  # pico = 3× el promedio; uso objetivo por copia 70 %; 80 % del volumen en horario
FIJO = {"Balanceador + Cloud Armor (estimado Fase II)": 25.0, "MLflow + base de datos pequeña (estimado)": 12.0,
        "Almacenamiento de imágenes y modelos": 1.0}
TC = 18.67

CONF = {
    "A": {"nombre": "Actual (Fase II)", "vcpu": 2, "gib": 4, "t": B["gradcam_2h"]["media_s"], "p95": B["gradcam_2h"]["p95_s"],
          "min_s": MES_S, "max_copias": 5, "xai": 0, "desc": "PyTorch, 20 redes, Grad‑CAM siempre, 1 copia encendida 24/7"},
    "B": {"nombre": "Optimizado (recomendado)", "vcpu": 1, "gib": 3, "t": M["onnx"]["media_s"], "p95": M["onnx"]["p95_s"],
          "min_s": HORARIO_S, "max_copias": 10, "xai": 0.3,
          "desc": "ONNX Runtime 1 hilo, 20 redes, Grad‑CAM con 3 redes en estudios con alerta y a petición (30 %), copia mínima solo en horario"},
    "C": {"nombre": "Optimizado + ensamble de 10", "vcpu": 1, "gib": 2, "t": M["onnx_sub10"]["media_s"], "p95": M["onnx_sub10"]["p95_s"],
          "min_s": HORARIO_S, "max_copias": 10, "xai": 0.3,
          "desc": "Como B, con 10 redes (requiere validación clínica y recalibrar el umbral)"},
}
XAI = {"vcpu": 2, "gib": 2, "t": B["gradcam3_2h"]["media_s"]}


def costo_estudio(c, instancia=False):
    cpu, mem = (P["cpu_inst"], P["mem_inst"]) if instancia else (P["cpu"], P["mem"])
    base = c["t"] * (c["vcpu"] * cpu + c["gib"] * mem) + P["req_m"] / 1e6
    x = c["xai"] * XAI["t"] * (XAI["vcpu"] * P["cpu"] + XAI["gib"] * P["mem"])
    return base + x


def costo_minimo(c):
    return c["min_s"] * (c["vcpu"] * P["cpu_idle"] + c["gib"] * P["mem_idle"])


def copias(c, volumen):
    pico = volumen * EN_HORARIO / HORARIO_S * PICO
    return max(1, math.ceil(pico * c["t"] / UTIL))


ESC = {"Piloto": 1_000, "Una clínica": 20_000, "Red regional": 200_000, "Escala nacional": 1_000_000, "Expansión": 3_000_000}
res = {"precios": P, "supuestos": {"pico": PICO, "util": UTIL, "en_horario": EN_HORARIO, "horario_h_mes": HORARIO_S / 3600,
                                   "fijo": FIJO, "tc": TC}, "conf": {}, "escenarios": {}}
for k, c in CONF.items():
    res["conf"][k] = {**c, "costo_estudio": costo_estudio(c), "costo_minimo_mes": costo_minimo(c),
                      "vcpu_s_estudio": c["t"] * c["vcpu"], "capacidad_copia": 1 / c["t"],
                      "capacidad_max_mes": int(c["max_copias"] * UTIL / c["t"] / PICO / EN_HORARIO * HORARIO_S)}
fijo = sum(FIJO.values())
for n, v in ESC.items():
    fila = {"volumen": v}
    for k, c in CONF.items():
        var = v * costo_estudio(c)
        if k != "A" and v >= 200_000:     # 30 % del volumen no urgente pasa a lote nocturno (facturación por instancia)
            var = 0.7 * var + 0.3 * v * costo_estudio(c, instancia=True)
        comp = var + costo_minimo(c)
        if k != "A" and v >= 1_000_000:   # descuento por compromiso sobre la base estable (50 % del cómputo)
            comp -= 0.5 * comp * P["cud_cloudrun"]
        tot = comp + fijo
        fila[k] = {"computo": round(comp, 2), "total": round(tot, 2), "total_mxn": round(tot * TC),
                   "por_estudio_centavos_usd": round(100 * tot / v, 3), "copias_pico": copias(c, v),
                   "dentro_capacidad": copias(c, v) <= c["max_copias"]}
    fila["ahorro_B_vs_A_pct"] = round(100 * (1 - fila["B"]["total"] / fila["A"]["total"]), 1)
    fila["ahorro_C_vs_A_pct"] = round(100 * (1 - fila["C"]["total"] / fila["A"]["total"]), 1)
    res["escenarios"][n] = fila
# GPU: costo por hora y punto de equilibrio contra CPU
gpu_hora = 3600 * (P["l4"] + 4 * P["cpu_inst"] + 16 * P["mem_inst"])
res["gpu"] = {"costo_hora": round(gpu_hora, 3), "costo_mes_24x7": round(gpu_hora * 730, 0),
              "estudios_por_s_para_igualar_B": round(gpu_hora / 3600 / costo_estudio(CONF["B"]), 1)}
(E / "costos.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
for n, f in res["escenarios"].items():
    print(n, {k: (f[k]["total"], f[k]["copias_pico"], f[k]["dentro_capacidad"]) for k in "ABC"}, f["ahorro_B_vs_A_pct"], f["ahorro_C_vs_A_pct"])
for k, c in res["conf"].items():
    print(k, round(c["costo_estudio"] * 1e6, 1), "µUSD/estudio", round(c["costo_minimo_mes"], 1), c["capacidad_max_mes"])
print(res["gpu"])
