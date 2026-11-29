# OVARA · Pipeline MLOps / GitOps

```
 cambio (PR) ──► OVARA CI ──────────────────────────► OVARA CD ───────────────────────────► OVARA GitOps
                 1 calidad de código (ruff)            1 versión y etiquetas                    1 valida estado deseado
                 2 pruebas de DATOS                    2 imágenes Docker → GHCR                 2 imágenes existen en GHCR
                 3 pruebas backend (pytest)            3 valida y VERSIONA el modelo (MLflow)  3 aplica en producción (simulada)
                 4 pruebas frontend                    4 despliega en staging + pruebas humo   4 pruebas de humo
                 5 compuerta del MODELO REAL                                                   5 rollback automático si fallan
                 6 integración Docker
```

| Workflow | Cuándo corre | Archivo |
|---|---|---|
| **OVARA CI** | Cada Pull Request y cada push a `main` que toque `OVARA/` | `.github/workflows/ovara-ci.yml` |
| **OVARA CD** | Cuando el CI termina en verde en `main` | `.github/workflows/ovara-cd.yml` |
| **OVARA GitOps** | Cuando cambia `OVARA/despliegue/produccion.env` en `main` | `.github/workflows/ovara-gitops.yml` |

## Piezas

| Archivo | Para qué |
|---|---|
| `tests/test_datos.py` | Pruebas automáticas de datos: esquema y consistencia de etiquetas, imágenes legibles, imágenes dentro del dominio, referencia de 469 predicciones, referencia de deriva |
| `validar_modelo.py` | Compuerta del modelo real: integridad SHA‑256, prueba de regresión contra `referencia_ejemplos.json` (archivo dorado), alertas iguales a las validadas y aciertos mínimos |
| `registrar_modelo_ci.py` | Versiona el modelo en MLflow (run + Model Registry con alias) y escribe la ficha del modelo |
| `prueba_humo.py` | Pruebas de humo de un despliegue: salud, versión, 3 estudios conocidos, latencia y métricas |
| `validar_estado.py` | Valida el estado deseado de un entorno (GitOps) |
| `../despliegue/produccion.env` | **Fuente de verdad de producción**: imágenes y modelo que deben correr |
| `../despliegue/staging.env` | Modelo que usa staging |
| `../docker-compose.despliegue.yml` | Despliegue con imágenes ya publicadas (no construye) |

## Versionado

| Qué | Cómo se versiona |
|---|---|
| Código | Git (commits, Pull Requests, ramas) |
| Imágenes Docker | GHCR: `ovara-backend:sha-<commit>` (inmutable) y `ovara-backend:<versión>` |
| Pesos del modelo | Release de GitHub `ovara-v1.0.0` + `SHA256SUMS.txt`; su huella SHA‑256 se fija en `despliegue/*.env` |
| Modelo registrado | MLflow Model Registry `OVARA-endometrioma` (alias `staging`) + ficha del modelo, publicados como artefacto |
| Despliegue | `despliegue/produccion.env` en Git (cada cambio = un commit = un despliegue) |

## Promover a producción o hacer rollback

1. Copia las líneas de imagen que el workflow **OVARA CD** deja en su resumen.
2. Crea una rama, pégalas en `despliegue/produccion.env` y abre un Pull Request.
3. Al fusionar, **OVARA GitOps** aplica el estado y corre las pruebas de humo (rollback automático si fallan).
4. Para regresar a la versión anterior: `git revert` del commit que cambió `produccion.env`.

## Correr las compuertas en tu computadora

```bash
cd OVARA
pip install ruff pytest numpy pillow prometheus-client
ruff check .
python -m pytest pipeline/tests -v                        # pruebas de datos
python pipeline/validar_modelo.py --modelos modelos       # compuerta del modelo (requiere los pesos)
python pipeline/prueba_humo.py                            # con el demo levantado (docker compose up)
```
