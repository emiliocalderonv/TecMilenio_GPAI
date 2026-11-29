from pathlib import Path
import sys, time, resource, json
sys.path.insert(0, str(Path(__file__).resolve().parent))
modo=sys.argv[1]
from bench import cargar_imagenes, MotorONNX, ONNX_DIR, MOD, resumen
imgs=cargar_imagenes(24)
t0=time.perf_counter()
if modo=='pytorch':
    from app.inferencia import MotorOVARA
    m=MotorOVARA(MOD,hilos=1); carga=time.perf_counter()-t0
    for im in imgs[:4]: m.analizar(im, True)
    r={}
else:
    rutas={"seg":ONNX_DIR/"segmentador.onnx","clf":sorted(p for p in ONNX_DIR.glob("clf_*.onnx") if "int8" not in p.name)}
    idx=[0,1,2,3,4,5,6,7,8,9] if 'sub10' in modo else None
    lote=4 if 'lote4' in modo else 1
    m=MotorONNX(rutas,idx,hilos=1); carga=time.perf_counter()-t0
    m.analizar_lote(imgs[:lote]); ts=[]
    for i in range(0,len(imgs)-lote+1,lote):
        a=time.perf_counter(); m.analizar_lote(imgs[i:i+lote]); ts.append(time.perf_counter()-a)
    r=resumen(ts,len(ts)*lote)
print(json.dumps({"modo":modo,"carga_s":round(carga,2),"rss_pico_mb":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),**r}))
