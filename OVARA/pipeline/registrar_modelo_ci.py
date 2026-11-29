"""
OVARA · Versionado del modelo y sus artefactos en MLflow (paso del pipeline de despliegue).

Por cada ejecución del pipeline:
  - Crea un run en MLflow con la versión del modelo, el commit de git, las imágenes Docker publicadas y los
    resultados de la compuerta de calidad (validar_modelo.py).
  - Guarda como artefactos el manifiesto del modelo, las sumas SHA-256, el reporte de validación y la ficha del modelo.
  - Registra una versión en el Model Registry "OVARA-endometrioma" y le pone el alias indicado (staging / produccion).
  - Escribe la ficha del modelo (model card) en Markdown.

El almacén de MLflow es local (carpeta mlruns/ + base SQLite); el workflow lo publica como artefacto versionado.

Uso:
    python pipeline/registrar_modelo_ci.py --modelos modelos --validacion resultados_validacion.json \
        --alias staging --imagen_backend ghcr.io/usuario/ovara-backend:sha-abc1234
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parents[1]
NOMBRE = "OVARA-endometrioma"


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "desconocido"


def ficha_modelo(cfg: dict, val: dict, contexto: dict) -> str:
    m = cfg.get("metricas_validacion") or {}
    return f"""# Ficha del modelo · OVARA {cfg.get('version')}

**Fecha de registro:** {contexto['fecha']} · **Commit:** `{contexto['commit']}` · **Alias:** `{contexto['alias']}`

## Uso previsto
Apoyo al ginecólogo para señalar posibles **endometriomas** en ultrasonido transvaginal en modo B.
La decisión clínica siempre es del médico. **No es un dispositivo médico registrado**; uso académico y de demostración.

## Usos fuera de alcance
Ultrasonido con contraste (CEUS), Doppler, imágenes de otras regiones anatómicas, diagnóstico sin supervisión médica.

## Arquitectura
U‑Net (ResNet18) ubica la lesión → recorte con margen de 30 % → ensamble de {len(cfg.get('clasificadores', []))} CNN
(EfficientNet‑B0 y ResNet18). Umbral de alerta: **{cfg.get('umbral')}** (calibrado para sensibilidad ≥ 0.90 en validación cruzada).

## Datos
MMOTU (OTU_2d): 1 469 imágenes de un solo centro hospitalario; prueba con 469 imágenes (110 endometriomas).
No incluye edad, origen ni equipo de ultrasonido de las pacientes.

## Desempeño (conjunto de prueba)
| Métrica | Valor |
|---|---|
| Sensibilidad (recall) | {float(m.get('recall', 0.873)):.3f} |
| Precisión | {float(m.get('precision', 0.807)):.3f} |
| AUC | {float(m.get('auc', 0.931)):.3f} |

## Compuerta de calidad de esta ejecución
| Verificación | Resultado |
|---|---|
""" + "\n".join(f"| {k} | {'✅' if v else '❌'} |" for k, v in val.get("compuertas", {}).items()) + f"""

Aciertos en la galería de ejemplos: {val.get('aciertos')}/{val.get('casos')} · latencia p50 {val.get('latencia_p50_s')} s.

## Limitaciones y riesgos conocidos
- Menor sensibilidad en lesiones pequeñas (0.81) e imágenes muy brillantes (0.81).
- Más falsas alarmas cuando hay varias zonas sospechosas en la imagen.
- Requiere validación externa con pacientes mexicanas antes de uso clínico.

## Trazabilidad
- Huella del manifiesto de pesos (SHA‑256 de SHA256SUMS.txt): `{val.get('integridad', {}).get('huella_manifiesto', '')}`
- Imagen backend: `{contexto['imagen_backend']}`
- Imagen frontend: `{contexto['imagen_frontend']}`
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", type=Path, default=RAIZ / "modelos")
    ap.add_argument("--validacion", type=Path, required=True)
    ap.add_argument("--alias", default="staging")
    ap.add_argument("--imagen_backend", default=os.getenv("OVARA_IMAGEN_BACKEND", "local"))
    ap.add_argument("--imagen_frontend", default=os.getenv("OVARA_IMAGEN_FRONTEND", "local"))
    ap.add_argument("--almacen", type=Path, default=RAIZ / "mlflow_registro")
    ap.add_argument("--salida_ficha", type=Path, default=RAIZ / "ficha_modelo.md")
    a = ap.parse_args()

    a.almacen.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(a.almacen / 'mlflow.db').resolve()}")
    cfg = json.loads((a.modelos / "modelo_ovara.json").read_text(encoding="utf-8"))
    val = json.loads(a.validacion.read_text(encoding="utf-8"))
    ctx = {"fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "commit": os.getenv("GITHUB_SHA", git("rev-parse", "HEAD"))[:12],
           "alias": a.alias, "imagen_backend": a.imagen_backend, "imagen_frontend": a.imagen_frontend}
    ficha = ficha_modelo(cfg, val, ctx)
    a.salida_ficha.write_text(ficha, encoding="utf-8")

    if mlflow.get_experiment_by_name("OVARA-Pipeline-CD") is None:
        mlflow.create_experiment("OVARA-Pipeline-CD", artifact_location=(a.almacen / "artefactos").resolve().as_uri())
    mlflow.set_experiment("OVARA-Pipeline-CD")
    with mlflow.start_run(run_name=f"cd-{ctx['commit']}") as run:
        mlflow.set_tags({"git_commit": ctx["commit"], "git_rama": os.getenv("GITHUB_REF_NAME", git("rev-parse", "--abbrev-ref", "HEAD")),
                         "workflow_run": os.getenv("GITHUB_RUN_ID", "local"), "imagen_backend": a.imagen_backend,
                         "imagen_frontend": a.imagen_frontend, "alias_destino": a.alias})
        mlflow.log_params({"version_modelo": cfg.get("version"), "umbral": cfg.get("umbral"),
                           "redes": len(cfg.get("clasificadores", [])), "huella_manifiesto": val["integridad"]["huella_manifiesto"][:32]})
        met = {k: v for k, v in (cfg.get("metricas_validacion") or {}).items() if isinstance(v, (int, float))}
        met.update({"aciertos_galeria": val["aciertos"], "dif_prob_max": val["dif_prob_max"],
                    "latencia_p50_s": val["latencia_p50_s"], "compuerta_aprobada": int(val["aprobado"])})
        mlflow.log_metrics(met)
        for f in ("modelo_ovara.json", "SHA256SUMS.txt"):
            mlflow.log_artifact(str(a.modelos / f), "modelo")
        mlflow.log_artifact(str(a.validacion), "validacion")
        mlflow.log_artifact(str(a.salida_ficha), "ficha")
        fuente = f"{run.info.artifact_uri}/modelo"

    c = MlflowClient()
    try:
        c.create_registered_model(NOMBRE, description="U-Net + ensamble de CNN para alerta de endometrioma en ultrasonido.")
    except mlflow.exceptions.MlflowException:
        pass
    mv = c.create_model_version(NOMBRE, fuente, run_id=run.info.run_id, description=f"Commit {ctx['commit']}",
                                tags={"version_ovara": str(cfg.get("version")), "git_commit": ctx["commit"],
                                      "imagen_backend": a.imagen_backend, "compuerta": "aprobada" if val["aprobado"] else "rechazada"})
    c.set_registered_model_alias(NOMBRE, a.alias, mv.version)
    resumen = (f"### Versionado del modelo\n\nMLflow run `{run.info.run_id[:12]}` · Model Registry **{NOMBRE} v{mv.version}** "
               f"con alias **`{a.alias}`** · modelo {cfg.get('version')} · commit `{ctx['commit']}`\n")
    print(resumen)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(resumen)


if __name__ == "__main__":
    main()
