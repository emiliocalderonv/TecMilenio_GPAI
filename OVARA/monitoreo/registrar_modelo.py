"""
OVARA · Registro de versiones del modelo en MLflow Model Registry.

Cada carpeta de versión (modelo_ovara.json + pesos) se registra como versión del modelo
"OVARA-endometrioma". Los alias indican qué versión está en servicio:
    produccion  → versión que atiende a los usuarios
    anterior    → última versión estable conocida (destino del rollback)
    candidata   → versión nueva en evaluación

Los pesos (≈400 MB) no se copian a MLflow: se registra el manifiesto, las sumas SHA256 y la ruta.

Uso:
    python registrar_modelo.py --carpeta ../modelos --promover
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient

NOMBRE = "OVARA-endometrioma"
EXPERIMENTO = "OVARA-Registro-Modelos"


def registrar(carpeta: Path, descripcion: str | None = None) -> str:
    """Registra una carpeta de versión y devuelve el número de versión en el registro."""
    carpeta = Path(carpeta).resolve()
    cfg = json.loads((carpeta / "modelo_ovara.json").read_text(encoding="utf-8"))
    cliente = MlflowClient()
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"registro-{cfg.get('version')}") as run:
        mlflow.log_params({"version": cfg.get("version"), "umbral": cfg.get("umbral"), "carpeta": carpeta.name,
                           "redes": len(cfg.get("clasificadores", []))})
        met = cfg.get("metricas_validacion") or {}
        planas = {k: v for k, v in met.items() if isinstance(v, (int, float))}
        if planas:
            mlflow.log_metrics(planas)
        mlflow.log_artifact(str(carpeta / "modelo_ovara.json"), "modelo")
        if (carpeta / "SHA256SUMS").exists():
            mlflow.log_artifact(str(carpeta / "SHA256SUMS"), "modelo")
        fuente = f"{run.info.artifact_uri}/modelo"
    try:
        cliente.create_registered_model(NOMBRE, description="Ensamble de 20 CNN + U-Net para alerta de endometrioma.")
    except mlflow.exceptions.MlflowException:
        pass
    mv = cliente.create_model_version(NOMBRE, fuente, run_id=run.info.run_id,
                                      description=descripcion or cfg.get("descripcion", ""),
                                      tags={"carpeta": carpeta.name, "version_ovara": str(cfg.get("version")),
                                            "ruta_pesos": str(carpeta)})
    return mv.version


def alias(nombre_alias: str):
    try:
        return MlflowClient().get_model_version_by_alias(NOMBRE, nombre_alias)
    except mlflow.exceptions.MlflowException:
        return None


def promover(version: str, motivo: str = "") -> dict:
    """Pone `version` en producción; la que estaba pasa a 'anterior'."""
    c = MlflowClient()
    actual = alias("produccion")
    if actual and actual.version != str(version):
        c.set_registered_model_alias(NOMBRE, "anterior", actual.version)
    c.set_registered_model_alias(NOMBRE, "produccion", str(version))
    c.set_model_version_tag(NOMBRE, str(version), "ultimo_cambio", motivo or "promoción")
    return {"produccion": str(version), "anterior": actual.version if actual else None}


def rollback(motivo: str) -> dict:
    """Intercambia 'produccion' y 'anterior'. Devuelve la carpeta a cargar en el backend."""
    c = MlflowClient()
    prod, prev = alias("produccion"), alias("anterior")
    if not prev:
        raise RuntimeError("No hay versión 'anterior' registrada para hacer rollback")
    c.set_registered_model_alias(NOMBRE, "produccion", prev.version)
    c.set_registered_model_alias(NOMBRE, "retirada", prod.version)
    c.set_model_version_tag(NOMBRE, prod.version, "estado", f"retirada por rollback: {motivo}")
    return {"desde": prod.version, "hacia": prev.version, "carpeta": prev.tags.get("carpeta")}


def carpeta_de(version: str) -> str:
    return MlflowClient().get_model_version(NOMBRE, str(version)).tags.get("carpeta")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", type=Path, required=True)
    ap.add_argument("--promover", action="store_true")
    ap.add_argument("--candidata", action="store_true")
    a = ap.parse_args()
    v = registrar(a.carpeta)
    if a.promover:
        print(promover(v, "registro inicial"))
    if a.candidata:
        MlflowClient().set_registered_model_alias(NOMBRE, "candidata", v)
    print(f"Registrada {NOMBRE} v{v}")
