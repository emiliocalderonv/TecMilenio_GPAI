"""
Crea una versión DEGRADADA del modelo para simular un incidente de "mal despliegue / reentrenamiento defectuoso".

Toma una versión sana (p. ej. v1.0.0), perturba los pesos de los 20 clasificadores con ruido gaussiano
proporcional a su desviación en la CAPA FINAL de decisión y desplaza el sesgo de la capa final (el modelo se vuelve "alarmista").
El resultado se guarda como otra versión (p. ej. v1.1.0-candidata) con su propio modelo_ovara.json.

Uso:  python crear_version_degradada.py --origen versiones/v1.0.0 --destino versiones/v1.1.0 --ruido 8 --sesgo 2.5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", type=Path, required=True)
    ap.add_argument("--destino", type=Path, required=True)
    ap.add_argument("--ruido", type=float, default=8.0, help="ruido en la capa final, en múltiplos de su desviación")
    ap.add_argument("--sesgo", type=float, default=2.5, help="desplazamiento del sesgo final (logit)")
    ap.add_argument("--version", default="1.1.0-candidata")
    ap.add_argument("--semilla", type=int, default=7)
    a = ap.parse_args()
    torch.manual_seed(a.semilla)
    a.destino.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.origen / "modelo_ovara.json").read_text(encoding="utf-8"))
    shutil.copy2(a.origen / cfg["segmentador"], a.destino / cfg["segmentador"])
    for c in cfg["clasificadores"]:
        est = torch.load(a.origen / c["archivo"], map_location="cpu", weights_only=True)
        final = [k for k in est if k.endswith("bias")][-1]          # sesgo de la última capa lineal
        peso_final = final[:-len("bias")] + "weight"
        nuevo = {}
        for k, v in est.items():
            if v.is_floating_point() and v.ndim >= 2 and k == peso_final:   # solo la capa de decisión
                v32 = v.float(); v32 = v32 + torch.randn_like(v32) * v32.std() * a.ruido; v = v32.to(v.dtype)
            if k == final:
                v = (v.float() + a.sesgo).to(v.dtype)
            nuevo[k] = v
        torch.save(nuevo, a.destino / c["archivo"])
    cfg.update(version=a.version, descripcion=f"VERSIÓN DEGRADADA PARA SIMULACIÓN (ruido {a.ruido}, sesgo +{a.sesgo}) a partir de {cfg.get('version')}",
               metricas_validacion=None, origen_degradacion=str(a.origen))
    (a.destino / "modelo_ovara.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    sumas = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(a.destino.glob("*")) if p.suffix in (".pt", ".json"))
    (a.destino / "SHA256SUMS.txt").write_text(sumas, encoding="utf-8")
    print(f"Versión degradada creada en {a.destino} ({a.version})")


if __name__ == "__main__":
    main()
