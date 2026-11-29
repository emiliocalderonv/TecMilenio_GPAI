"""
OVARA · Pruebas de humo de un despliegue (staging o producción simulada).

Después de levantar los contenedores, comprueba en pocos segundos que el servicio funciona de punta a punta:
  1. El backend responde /health con el modelo cargado y la versión esperada.
  2. El frontend responde y se comunica con el backend.
  3. Tres estudios conocidos dan el resultado esperado (alerta / sin alerta).
  4. Las métricas de monitoreo (/metrics) registran los análisis.
  5. La latencia está dentro del objetivo (SLO de 3 s sin mapa de atención, con margen para el runner).
Si algo falla, termina con código 1 (el pipeline se detiene o hace rollback).

Uso:
    python pipeline/prueba_humo.py --api http://localhost:8000 --web http://localhost:3000 --version_modelo 1.0.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CASOS = [("12.JPG", True), ("948.JPG", False), ("825.JPG", True)]


def pedir(url, cuerpo=None, tipo=None, timeout=60):
    req = urllib.request.Request(url, data=cuerpo, headers={"Content-Type": tipo} if tipo else {})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read(), time.perf_counter() - t


def multipart(campo: str, nombre: str, datos: bytes):
    b = uuid.uuid4().hex
    cuerpo = (f"--{b}\r\nContent-Disposition: form-data; name=\"{campo}\"; filename=\"{nombre}\"\r\n"
              f"Content-Type: image/jpeg\r\n\r\n").encode() + datos + f"\r\n--{b}--\r\n".encode()
    return cuerpo, f"multipart/form-data; boundary={b}"


def esperar(url, limite=300):
    t0 = time.time()
    while time.time() - t0 < limite:
        try:
            if pedir(url, timeout=5)[0] == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--web", default="http://localhost:3000")
    ap.add_argument("--version_modelo", default=None)
    ap.add_argument("--entorno", default="staging")
    ap.add_argument("--latencia_max", type=float, default=6.0)
    ap.add_argument("--salida", type=Path, default=RAIZ / "prueba_humo.json")
    a = ap.parse_args()

    res = {"entorno": a.entorno, "verificaciones": []}

    def ver(nombre, ok, detalle=""):
        res["verificaciones"].append({"verificacion": nombre, "ok": bool(ok), "detalle": detalle})
        print(f"{'✅' if ok else '❌'} {nombre} {detalle}", flush=True)

    ok = esperar(a.api + "/health")
    ver("Backend sano (/health)", ok)
    if ok:
        salud = json.loads(pedir(a.api + "/health")[1])
        ver("Modelo cargado", salud.get("modelo_cargado") and not salud.get("modo_prueba"), f"versión {salud.get('version_modelo')}")
        if a.version_modelo:
            ver("Versión del modelo esperada", salud.get("version_modelo") == a.version_modelo, f"esperada {a.version_modelo}")
        ver("Frontend responde", esperar(a.web + "/api/salud", 120))
        for archivo, esperado in CASOS:
            datos = (RAIZ / "ejemplos" / archivo).read_bytes()
            cuerpo, tipo = multipart("imagen", archivo, datos)
            try:
                st, cu, t = pedir(a.web + "/api/analizar?gradcam=false", cuerpo, tipo, timeout=120)
                r = json.loads(cu)
                ver(f"Estudio {archivo}", st == 200 and r["alerta"] == esperado,
                    f"alerta={r['alerta']} (esperada {esperado}) p={r['probabilidad']} · {t:.2f} s")
                ver(f"Latencia {archivo} ≤ {a.latencia_max} s", t <= a.latencia_max, f"{t:.2f} s")
            except Exception as e:
                ver(f"Estudio {archivo}", False, str(e)[:120])
        metricas = pedir(a.api + "/metrics")[1].decode()
        ver("Monitoreo registra los análisis (/metrics)", 'ovara_solicitudes_total{codigo="200",ruta="/predict"}' in metricas)
    res["aprobado"] = all(v["ok"] for v in res["verificaciones"])
    a.salida.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(f"### Pruebas de humo · {a.entorno}\n\n| Verificación | Resultado | Detalle |\n|---|---|---|\n")
            f.writelines(f"| {v['verificacion']} | {'✅' if v['ok'] else '❌'} | {v['detalle']} |\n" for v in res["verificaciones"])
    sys.exit(0 if res["aprobado"] else 1)


if __name__ == "__main__":
    main()
