from pathlib import Path
"""Corre el pipeline sobre el test MMOTU y guarda por imagen: probabilidades de las 20 redes, tiempos y características."""
import os
import sys, time, json
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from PIL import Image
from app.inferencia import MotorOVARA, TF_CLF, caja_recorte, LADO_MAX_ENTRADA
from app.observabilidad import caracteristicas_imagen
D=os.getenv('MMOTU_2D', 'datos/OTU_2d')
m = MotorOVARA(os.getenv('OVARA_MODELOS', str(Path(__file__).resolve().parents[1] / 'modelos')), hilos=2)
filas=[l.split() for l in open(D+'/val_cls.txt') if len(l.split())==2]
out=[]
for k,(a,c) in enumerate(filas):
    img=Image.open(f'{D}/images/{a}').convert('RGB'); w0,h0=img.size
    if max(img.size)>LADO_MAX_ENTRADA: img.thumbnail((LADO_MAX_ENTRADA,LADO_MAX_ENTRADA), Image.LANCZOS)
    car=caracteristicas_imagen(img)
    t0=time.perf_counter(); reg=m._segmentar(img); t1=time.perf_counter()
    mask=reg[0] if reg else None; caja=caja_recorte(mask) if mask is not None else None
    rec=img.crop(caja) if caja else img
    x=TF_CLF(rec)[None]
    probs=[];tiempos=[]
    with torch.no_grad():
        for arch,net in m.clasificadores:
            ta=time.perf_counter(); probs.append(float(torch.sigmoid(net(x)).item())); tiempos.append(time.perf_counter()-ta)
    out.append(dict(archivo=a,clase=int(c),w=w0,h=h0,regiones=len(reg),area=float(mask.mean()) if mask is not None else 0.0,
                    car=car,probs=probs,t_seg=t1-t0,t_redes=tiempos,archs=[ar for ar,_ in m.clasificadores]))
    if k%50==0: print(k,flush=True)
json.dump(out,open(str(Path(__file__).resolve().parent / 'resultados/cache_test.json'),'w'))
print('listo')
