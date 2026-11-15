"""
OVARA · Dashboard operativo en tiempo real.

Lee salidas/estado.json (lo escribe el monitor en cada ciclo) y muestra:
  - Indicadores clave (versión en servicio, latencia p95, tasa de alertas, PSI, precisión, presupuesto de error).
  - Alertas activas con prioridad, incidentes abiertos y runbooks ejecutados.
  - Series de tiempo: latencia, consumo de presupuesto, deriva de predicción y de datos, calidad,
    presupuesto restante y ruido de alertamiento (ingenuo vs inteligente).

    python dashboard.py --servir --puerto 8050        # página que se refresca cada 5 s
    python dashboard.py --png salidas/dashboard.png   # captura estática
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AQUI = Path(__file__).resolve().parent
ESTADO = AQUI / "salidas" / "estado.json"

# Paleta (validada): categóricos y estado
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, REJILLA, FONDO = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
ESTADO_COLOR = {"P1": "#d03b3b", "P2": "#ec835a", "P3": "#fab219", "P4": "#52514e"}
MARCAS = {"cambio_de_modelo": "cambio de modelo", "caos_configurado": "falla inyectada", "guardia_ood": "guardia OOD"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA2,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": TINTA, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": FONDO,
                     "axes.facecolor": FONDO, "legend.frameon": False, "legend.fontsize": 8})


def _serie(est, clave):
    xs, ys = [], []
    for f in est["serie"]:                       # sin dato = hueco en la línea (no se interpola)
        xs.append(f["t"] / 60); ys.append(f[clave] if f.get(clave) is not None else float("nan"))
    return xs, ys


def _decorar(ax, est):
    """Sombrea los tramos con versión distinta a la estable y marca eventos operativos."""
    serie = est["serie"]
    if serie:
        base = next((f["version"] for f in serie if f["version"]), None)
        ini = None
        for f in serie:
            if f["version"] and f["version"] != base and ini is None:
                ini = f["t"] / 60
            if f["version"] == base and ini is not None:
                ax.axvspan(ini, f["t"] / 60, color=S2, alpha=0.08, lw=0); ini = None
        if ini is not None:
            ax.axvspan(ini, serie[-1]["t"] / 60, color=S2, alpha=0.08, lw=0)
    for m in est.get("marcas", []):
        if m["texto"] in MARCAS:
            ax.axvline((m["ts"] - est["t0"]) / 60, color=TINTA2, lw=0.8, ls=(0, (3, 3)))


def figura(est, ancho=15, alto=9.5):
    fig, axs = plt.subplots(3, 3, figsize=(ancho, alto))
    paneles = [
        ("Tiempo de respuesta (s)", [("lat_p95", "95 % de los análisis", S1), ("lat_p50", "análisis típico", S3)], [(3.0, "meta 3 s")]),
        ("Velocidad de gasto del margen de error (× lo normal)", [("burn_latencia_60s", "rapidez", S1),
                                                           ("burn_disponibilidad_60s", "disponibilidad", S2)],
         [(14.4, "límite para avisar (14×)")]),
        ("Estudios con alerta del modelo (proporción)", [("tasa_alertas_ventana", "proporción", S1)], [(0.12, ""), (0.40, "rango normal")]),
        ("Cambio en las imágenes (índice PSI)", [("psi_max", "mayor cambio", S1)], [(0.25, "límite para avisar"), (0.10, "precaución")]),
        ("Calidad confirmada por el médico", [("precision_ventana", "precisión", S1), ("recall_ventana", "sensibilidad", S2)],
         [(0.70, "precisión mín."), (0.80, "sensibilidad mín.")]),
        ("Margen de error restante del mes", [("presupuesto_latencia", "rapidez", S1),
                                           ("presupuesto_disponibilidad", "disponibilidad", S2)], [(0.25, "25 %")]),
        ("Imágenes fuera de lo normal (proporción)", [("fuera_dist_ventana", "fuera de rango", S1),
                                                    ("no_concluyentes_ventana", "no concluyentes", S2)], []),
        ("Avisos acumulados", [("notificaciones_ingenuas", "reglas sin filtros", S2),
                                       ("notificaciones_inteligentes", "alertas inteligentes", S1)], []),
        ("Análisis por hora", [("rpm", "análisis", S1)], []),
    ]
    for ax, (titulo, series, refs) in zip(axs.flat, paneles):
        _decorar(ax, est)
        for clave, nombre, color in series:
            x, y = _serie(est, clave)
            if any(v == v for v in y):
                ax.plot(x, y, color=color, lw=2, label=nombre)
        for valor, etiqueta in refs:
            ax.axhline(valor, color=TINTA2, lw=0.9, ls="--")
            if etiqueta:
                ax.text(0.01, valor, " " + etiqueta, transform=ax.get_yaxis_transform(), va="bottom", fontsize=7.5,
                        color=TINTA2)
        if "Avisos" in titulo:
            ax.set_yscale("symlog", linthresh=10)
        ax.set_title(titulo, loc="left")
        ax.set_xlabel("horas de uso (1 min de prueba = 1 h)")
        if len(series) > 1 and ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right")
    fig.tight_layout(pad=1.2)
    return fig


def png(est, ruta: Path | None = None, **kw) -> bytes:
    fig = figura(est, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    if ruta:
        Path(ruta).write_bytes(buf.getvalue())
    return buf.getvalue()


def _fmt(v, nd=2, pct=False):
    if v is None:
        return "—"
    return f"{100 * v:.0f} %" if pct else f"{v:.{nd}f}"


def pagina(est) -> str:
    ult = est["serie"][-1] if est["serie"] else {}
    tiles = [("Versión en servicio", est.get("version") or "—"), ("Tiempo de respuesta (95 %)", f"{_fmt(ult.get('lat_p95'))} s"),
             ("Estudios con alerta", _fmt(ult.get("tasa_alertas_ventana"), pct=True)), ("Cambio en imágenes (PSI)", _fmt(ult.get("psi_max"))),
             ("Precisión confirmada", _fmt(ult.get("precision_ventana"), pct=True)),
             ("Margen de rapidez", _fmt(ult.get("presupuesto_latencia"), pct=True)),
             ("Avisos (inteligentes / sin filtros)", f"{int(ult.get('notificaciones_inteligentes', 0))} / "
                                                      f"{int(ult.get('notificaciones_ingenuas', 0))}")]
    activas = "".join(
        f"<tr><td><span class='p' style='background:{ESTADO_COLOR[a['prioridad']]}'>{a['prioridad']}</span></td>"
        f"<td>{html.escape(a['titulo'])}</td><td>{a['estado']}</td><td>{html.escape(str(a['valor']))}</td>"
        f"<td>{a['incidente'] or ''}</td></tr>" for a in est["activas"]) or "<tr><td colspan=5>Sin alertas activas ✓</td></tr>"
    incid = "".join(
        f"<tr><td>{i['id']}</td><td><span class='p' style='background:{ESTADO_COLOR[i['prioridad']]}'>{i['prioridad']}</span></td>"
        f"<td>{i['componente']}</td><td>{', '.join(i['alertas'])}</td>"
        f"<td>{'cerrado' if i['cerrado'] else 'ABIERTO'}</td></tr>" for i in est["incidentes"][-8:]) or \
        "<tr><td colspan=5>Sin incidentes</td></tr>"
    rbs = "".join(
        f"<tr><td>{r['runbook']}</td><td>{html.escape(r['titulo'])}</td><td>{r['incidente']}</td><td>{r['resultado']}</td>"
        f"<td>{html.escape(r['pasos'][-1]['paso']) if r['pasos'] else ''}</td></tr>" for r in est["runbooks"][-8:]) or \
        "<tr><td colspan=5>Ningún runbook ejecutado</td></tr>"
    img = base64.b64encode(png(est)).decode()
    ts = time.strftime("%H:%M:%S", time.localtime(est["actualizado"]))
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>OVARA · Monitoreo</title><style>
body{{font-family:system-ui,Segoe UI,sans-serif;background:{FONDO};color:{TINTA};margin:16px 24px}}
h1{{font-size:20px;margin:0}} .sub{{color:{TINTA2};font-size:13px;margin-bottom:12px}}
.tiles{{display:grid;grid-template-columns:repeat(7,1fr);gap:10px;margin-bottom:12px}}
.tile{{border:1px solid {REJILLA};border-radius:8px;padding:8px 10px;background:#fff}}
.tile b{{display:block;font-size:22px;margin-top:2px}} .tile span{{font-size:11px;color:{TINTA2}}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}} table{{border-collapse:collapse;width:100%;font-size:12px}}
td,th{{border-bottom:1px solid {REJILLA};padding:4px 6px;text-align:left}} th{{color:{TINTA2};font-weight:600}}
.p{{color:#fff;border-radius:4px;padding:1px 6px;font-weight:700;font-size:11px}} h2{{font-size:14px;margin:6px 0}}
img{{width:100%;border:1px solid {REJILLA};border-radius:8px;margin-top:10px}}
</style></head><body><h1>OVARA · Monitoreo operativo en tiempo real</h1>
<div class="sub">Actualizado {ts} · refresco cada 5 s · tiempo comprimido: 1 min de prueba = 1 h real ·
fondo naranja = versión distinta a la estable · líneas punteadas = eventos operativos</div>
<div class="tiles">{''.join(f"<div class='tile'><span>{k}</span><b>{html.escape(str(v))}</b></div>" for k, v in tiles)}</div>
<div class="grid"><div><h2>Alertas activas</h2><table><tr><th>Prio.</th><th>Alerta</th><th>Estado</th><th>Valor</th><th>Incid.</th></tr>{activas}</table></div>
<div><h2>Incidentes</h2><table><tr><th>ID</th><th>Prio.</th><th>Componente</th><th>Alertas agrupadas</th><th>Estado</th></tr>{incid}</table></div>
<div><h2>Instructivos de respuesta (runbooks)</h2><table><tr><th>RB</th><th>Título</th><th>Incid.</th><th>Resultado</th><th>Último paso</th></tr>{rbs}</table></div></div>
<img src="data:image/png;base64,{img}" alt="series de tiempo del monitoreo"></body></html>"""


class _Manejador(BaseHTTPRequestHandler):
    ruta_estado = ESTADO

    def do_GET(self):
        try:
            est = json.loads(Path(self.ruta_estado).read_text(encoding="utf-8"))
            cuerpo = pagina(est).encode()
            self.send_response(200)
        except FileNotFoundError:
            cuerpo = "<meta http-equiv='refresh' content='5'>Esperando estado.json del monitor…".encode()
            self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, *a):
        pass


def servir(puerto: int, ruta_estado: Path):
    _Manejador.ruta_estado = ruta_estado
    srv = ThreadingHTTPServer(("0.0.0.0", puerto), _Manejador)
    print(f"Dashboard en http://localhost:{puerto}")
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estado", type=Path, default=ESTADO)
    ap.add_argument("--servir", action="store_true")
    ap.add_argument("--puerto", type=int, default=8050)
    ap.add_argument("--png", type=Path)
    a = ap.parse_args()
    if a.png:
        png(json.loads(a.estado.read_text(encoding="utf-8")), a.png)
        print(f"Guardado {a.png}")
    if a.servir:
        servir(a.puerto, a.estado)
