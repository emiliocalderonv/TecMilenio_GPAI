"""
OVARA · Motor de alertas inteligentes.

Ciclo de vida de cada regla:   inactiva → pendiente → DISPARADA → (sana por resolver_para_s) → resuelta
Controles anti-ruido:
  - para_s:            la condición debe sostenerse antes de notificar (evita picos aislados).
  - muestras mínimas:  sin datos suficientes la regla no evalúa (lo resuelve el monitor con None).
  - histéresis:        para resolverse debe estar sana un tiempo (evita alertas que "parpadean").
  - deduplicación:     una regla disparada no vuelve a notificar antes de renotificar_cada_s.
  - agrupación:        alertas del mismo componente dentro de agrupar_s forman UN incidente.
  - inhibición:        si la causa raíz ya alertó (p. ej. servicio caído), se suprimen sus síntomas.
  - silencios:         ventanas de mantenimiento planificadas.
"""
from __future__ import annotations

import itertools
import operator
import time
from dataclasses import dataclass, field

import config_alertas as cfg

OPS = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
_ids = itertools.count(1)


@dataclass
class EstadoRegla:
    estado: str = "inactiva"
    desde: float | None = None           # inicio de la condición (pendiente) o de la salud (resolviendo)
    disparada_en: float | None = None
    ultima_notificacion: float | None = None
    valor: object = None
    incidente: str | None = None


@dataclass
class Incidente:
    id: str
    componente: str
    prioridad: str
    abierto: float
    alertas: list = field(default_factory=list)
    cerrado: float | None = None
    acciones: list = field(default_factory=list)


def _peor(p1: str, p2: str) -> str:
    return min(p1, p2)                   # "P1" < "P2" ...


class MotorAlertas:
    def __init__(self, reglas=None):
        self.reglas = {r.clave: r for r in (reglas or cfg.REGLAS)}
        self.estados = {k: EstadoRegla() for k in self.reglas}
        self.incidentes: list[Incidente] = []
        self.notificaciones: list[dict] = []
        self.suprimidas: list[dict] = []

    # ------------------------------------------------------------------ condiciones
    def condicion(self, regla, ind: dict):
        p = regla.parametros
        if regla.tipo == "burn_rate":
            b = ind["burn"][p["slo"]]
            larga, corta = b.get(p["larga_s"]), b.get(p["corta_s"])
            if larga is None or corta is None:
                return None, None
            return (larga >= p["factor"] and corta >= p["factor"]), {"larga": round(larga, 1), "corta": round(corta, 1)}
        if regla.tipo == "umbral":
            v = ind.get(p["metrica"])
            if v is None:
                return None, None
            return OPS[p["op"]](v, p["valor"]), round(v, 3)
        if regla.tipo == "deriva" and p["metrica"] == "tasa_alertas_ventana":
            d = ind.get("deriva_pred")
            if not d or d["tasa"] is None:
                return None, None
            lo, hi = cfg.DERIVA["tasa_alertas_rango"]
            return (d["significativa"] and not lo <= d["tasa"] <= hi), {"tasa": d["tasa"], "z": d["z"]}
        if regla.tipo == "deriva" and p["metrica"] == "psi_max":
            d = ind.get("deriva_datos")
            if not d:
                return None, None
            peor = max(d.items(), key=lambda kv: kv[1]["psi"])
            c, v = peor
            return (v["psi"] > cfg.DERIVA["psi_alerta"] and v["ks_p"] < cfg.DERIVA["p_valor"]), \
                {"caracteristica": c, "psi": v["psi"], "ks_p": float(f"{v['ks_p']:.2e}")}
        return None, None

    def _inhibida(self, clave: str) -> str | None:
        for causa, sintomas in cfg.ANTI_RUIDO["inhibiciones"]:
            if clave in sintomas and self.estados[causa].estado == "disparada":
                return causa
        return None

    def _silenciada(self, clave: str, ahora: float) -> str | None:
        for regla, desde, hasta, motivo in cfg.ANTI_RUIDO["silencios"]:
            if regla == clave and desde <= ahora <= hasta:
                return motivo
        return None

    # ------------------------------------------------------------------ evaluación
    def evaluar(self, ind: dict, ahora: float | None = None) -> list[dict]:
        """Evalúa todas las reglas; devuelve las notificaciones NUEVAS (las que llegarían a una persona)."""
        ahora = ahora or time.time()
        nuevas = []
        for clave, regla in self.reglas.items():
            st = self.estados[clave]
            cond, valor = self.condicion(regla, ind)
            if valor is not None:
                st.valor = valor
            if cond is None:                         # sin datos suficientes: se conserva el estado
                continue
            if cond:
                if st.estado in ("inactiva", "resuelta"):
                    st.estado, st.desde = "pendiente", ahora
                if st.estado == "resolviendo":
                    st.estado = "disparada"
                if st.estado == "pendiente" and ahora - st.desde >= regla.para_s:
                    st.estado, st.disparada_en = "disparada", ahora
                    nuevas += self._notificar(regla, st, ahora, "disparada")
                elif st.estado == "disparada" and st.ultima_notificacion and \
                        ahora - st.ultima_notificacion >= cfg.ANTI_RUIDO["renotificar_cada_s"]:
                    nuevas += self._notificar(regla, st, ahora, "recordatorio")
            else:
                if st.estado == "pendiente":
                    st.estado = "inactiva"           # pico aislado: nunca se notificó
                elif st.estado == "disparada":
                    st.estado, st.desde = "resolviendo", ahora
                elif st.estado == "resolviendo" and ahora - st.desde >= regla.resolver_para_s:
                    st.estado = "resuelta"
                    nuevas += self._notificar(regla, st, ahora, "resuelta")
        self._cerrar_incidentes(ahora)
        return nuevas

    def _notificar(self, regla, st, ahora, tipo) -> list[dict]:
        motivo_inh = self._inhibida(regla.clave) if tipo != "resuelta" else None
        motivo_sil = self._silenciada(regla.clave, ahora)
        n = {"ts": ahora, "tipo": tipo, "regla": regla.clave, "titulo": regla.titulo, "prioridad": regla.prioridad,
             "componente": regla.componente, "valor": st.valor, "runbook": regla.runbook, "impacto": regla.impacto,
             "canal": cfg.PRIORIDADES[regla.prioridad]["canal"], "accion_automatica": regla.accion_automatica}
        if motivo_inh or motivo_sil:
            n["suprimida_por"] = f"inhibida por {motivo_inh}" if motivo_inh else f"silencio: {motivo_sil}"
            self.suprimidas.append(n)
            return []
        if tipo == "disparada":
            n["incidente"] = self._agrupar(regla, ahora)
            st.incidente = n["incidente"]
        else:
            n["incidente"] = st.incidente
        st.ultima_notificacion = ahora
        # dentro de un incidente ya abierto solo notifica a una persona la primera alerta o una de mayor prioridad
        inc = self._incidente(n["incidente"])
        if tipo == "disparada" and inc and len(inc.alertas) > 1 and regla.prioridad >= inc.prioridad_inicial:
            n["agrupada"] = True
        self.notificaciones.append(n)
        return [n]

    def _incidente(self, iid):
        return next((i for i in self.incidentes if i.id == iid), None)

    def _agrupar(self, regla, ahora) -> str:
        for inc in self.incidentes:
            if inc.cerrado is None and inc.componente == regla.componente and \
                    ahora - inc.abierto <= cfg.ANTI_RUIDO["agrupar_s"]:
                inc.alertas.append(regla.clave)
                inc.prioridad = _peor(inc.prioridad, regla.prioridad)
                return inc.id
        inc = Incidente(f"INC-{next(_ids):03d}", regla.componente, regla.prioridad, ahora, [regla.clave])
        inc.prioridad_inicial = regla.prioridad
        self.incidentes.append(inc)
        return inc.id

    def _cerrar_incidentes(self, ahora):
        for inc in self.incidentes:
            if inc.cerrado is None and all(self.estados[a].estado in ("resuelta", "inactiva") for a in inc.alertas):
                inc.cerrado = ahora

    # ------------------------------------------------------------------ resumen
    def activas(self) -> list[dict]:
        return [{"regla": k, "prioridad": self.reglas[k].prioridad, "estado": s.estado, "valor": s.valor,
                 "incidente": s.incidente, "titulo": self.reglas[k].titulo}
                for k, s in self.estados.items() if s.estado in ("pendiente", "disparada", "resolviendo")]

    def notificaciones_a_personas(self) -> list[dict]:
        return [n for n in self.notificaciones if not n.get("agrupada") and n["tipo"] != "resuelta"
                and "resumen_diario" not in n["canal"]]
