# OVARA · Escalabilidad, costos y equidad (Actividad 9)

Programas y resultados usados en el reporte técnico de rediseño integral.

| Archivo | Qué hace |
|---|---|
| `cache_test.py` | Corre el modelo sobre las 469 imágenes de prueba y guarda las probabilidades de las 20 redes |
| `bench.py` | Mide latencia, throughput y memoria: PyTorch, ONNX Runtime, INT8, ensambles de 10 y 5 redes y mini‑lotes |
| `mem.py` | Mide memoria pico y tiempo de carga en un proceso limpio (`python mem.py onnx`, `pytorch`, `onnx_sub10`…) |
| `calidad_variantes.py` | Comprueba que ONNX Runtime da los mismos resultados que PyTorch |
| `fairness.py` | Equidad por subgrupo (tipo de lesión, brillo, contraste, tamaño, resolución, color) con IC de Wilson |
| `costos.py` | Modelo de costos FinOps con precios de Cloud Run y los tiempos medidos |
| `graf_*.py` | Gráficas del anexo |
| `resultados/` | Resultados JSON de la corrida del 21‑nov‑2026 |
| `figuras/` | Gráficas generadas |

```bash
pip install onnxruntime==1.29.0 onnx psutil scikit-learn matplotlib
export OVARA_MODELOS=../modelos MMOTU_2D=<ruta>/OTU_2d
python cache_test.py && python fairness.py
python bench.py && python mem.py onnx && python mem.py onnx_sub10
python calidad_variantes.py && python costos.py && python graf_desempeno.py && python graf_fairness.py
```
