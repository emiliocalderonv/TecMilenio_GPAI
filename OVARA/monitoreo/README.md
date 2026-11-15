# OVARA · Monitoreo proactivo

Sistema de monitoreo del servicio OVARA en producción: métricas, logs y trazas; alertas ligadas a
SLO y presupuestos de error; detección de deriva de datos; runbooks y respuestas automáticas
(rollback, reemplazo de instancia, guardia de imágenes fuera de dominio y solicitud de reentrenamiento).
Todo queda registrado en **MLflow**.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `config_alertas.py` | SLO, presupuestos de error, reglas de alerta, prioridades P1–P4, controles anti‑ruido y políticas de respuesta automática |
| `alertas.py` | Motor de alertas: pendiente → disparada → resuelta, deduplicación, agrupación en incidentes, inhibición y silencios |
| `deriva.py` | PSI y Kolmogorov–Smirnov por característica, deriva de la tasa de alertas, límites para la guardia OOD; construye `referencia_deriva.json` |
| `monitor.py` | Lee logs y métricas, une confirmaciones del médico, calcula indicadores, evalúa alertas, registra en MLflow y escribe `estado.json` |
| `runbooks.py` | Runbooks ejecutables RB‑01 a RB‑04 con bitácora paso a paso (JSONL + MLflow) |
| `respuestas.py` | Acciones automáticas con límites de ejecución |
| `instancias.py` | Levanta instancias del backend y hace reemplazos azul/verde |
| `registrar_modelo.py` | Registro de versiones en MLflow Model Registry y alias `produccion` / `anterior` |
| `simulador_trafico.py` | Tráfico clínico simulado y confirmaciones diferidas del médico |
| `simular_incidentes.py` | Game day completo: línea base + 3 incidentes |
| `dashboard.py` | Dashboard en vivo (`--servir`) o captura PNG (`--png`) |
| `crear_version_degradada.py` | Genera la versión defectuosa usada en el incidente de modelo |

## Cómo correrlo

```bash
cd OVARA/monitoreo
pip install -r requirements.txt -r ../backend/requirements.txt torch==2.8.0 torchvision==0.23.0

# 1) Versiones del modelo: la estable (pesos del Release) y una degradada para la simulación
mkdir -p ../versiones && cp -r ../modelos ../versiones/v1.0.0
python crear_version_degradada.py --origen ../versiones/v1.0.0 --destino ../versiones/v1.1.0

# 2) Referencia de deriva (una vez por versión)
python deriva.py --referencia --modelos ../versiones/v1.0.0 --imagenes <MMOTU>/OTU_2d/images --lista <MMOTU>/OTU_2d/train_cls.txt

# 3) MLflow
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000 &
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

# 4) Simulación de incidentes (≈ 20 min) y, en otra terminal, el dashboard
python simular_incidentes.py --versiones ../versiones --datos2d <MMOTU>/OTU_2d --datos3d <MMOTU>/OTU_3d
python dashboard.py --servir --puerto 8050      # http://localhost:8050
```

Para monitorear un backend ya desplegado (por ejemplo el de `docker compose`):

```bash
python monitor.py --url http://localhost:8000 --log <archivo OVARA_LOG_ARCHIVO>
```

**Tiempo comprimido:** en la simulación 1 minuto equivale a 1 hora real (`ESCALA = 60`), así las ventanas
de 1 h y 6 h del diseño se observan en 1 y 6 minutos.
