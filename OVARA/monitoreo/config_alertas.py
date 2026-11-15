"""
OVARA · Configuración de SLO, presupuestos de error y alertas inteligentes.

Todo el comportamiento del alertamiento se define aquí, como código versionado:
  - SLO y su presupuesto de error (error budget).
  - Reglas de alerta por tasa de consumo del presupuesto (burn rate) en ventanas múltiples.
  - Reglas de calidad del modelo y de deriva de datos.
  - Prioridad (P1–P4) según impacto operativo, canal de notificación y runbook asociado.
  - Controles anti-ruido: duración mínima, muestras mínimas, histéresis, deduplicación,
    agrupación, inhibición, silencios y tiempo de espera para renotificar.

ESCALA DE TIEMPO: en la simulación el tiempo se comprime. 1 minuto simulado representa 1 hora real
(ESCALA = 60). Las ventanas "reales" del diseño (5 min, 1 h, 6 h) se convierten con seg().
"""
from __future__ import annotations

from dataclasses import dataclass, field

ESCALA = 60                     # 1 min de simulación = 1 h real
def seg(real_segundos: float) -> float:
    """Convierte una ventana de tiempo real del diseño a segundos de simulación."""
    return max(10.0, real_segundos / ESCALA)


# ------------------------------------------------------------------------------------------------ SLO
@dataclass(frozen=True)
class SLO:
    clave: str
    nombre: str
    objetivo: float                # proporción de eventos "buenos" esperada (p. ej. 0.995)
    periodo_real_dias: int
    descripcion: str
    @property
    def presupuesto(self) -> float:          # proporción de eventos "malos" permitida
        return 1 - self.objetivo


SLOS = {
    "disponibilidad": SLO("disponibilidad", "Disponibilidad del análisis", 0.995, 30,
                          "Solicitudes /predict respondidas sin error de servidor (≠ 5xx) y sondas de salud exitosas."),
    "latencia": SLO("latencia", "Latencia del análisis", 0.95, 30,
                    "Solicitudes /predict resueltas en ≤ 3 s (sin mapa de atención) medidas en la API."),
}
UMBRAL_LATENCIA_S = 3.0
# Volumen esperado para medir el presupuesto del periodo (1 min simulado = 1 h real)
VOLUMEN_POR_HORA_REAL = 45          # análisis por hora en horario de consulta
SONDAS_POR_HORA_REAL = 12           # sonda sintética de /health cada 5 min

# Objetivos de calidad del modelo (se evalúan con casos confirmados por el médico; no son SLO de servicio)
# Para no alertar por azar con pocos casos se usa el límite SUPERIOR del intervalo de confianza de Wilson (90 %):
# la alerta solo dispara si, aun en el mejor caso plausible, la métrica está debajo del objetivo.
CALIDAD = {"recall_min": 0.80, "precision_min": 0.70, "ventana_casos": 120, "positivos_min": 20, "confianza_z": 1.645}

# Deriva de datos: límites de PSI (Population Stability Index) y de la tasa de alertas
DERIVA = {"psi_advertencia": 0.10, "psi_alerta": 0.25, "ventana_s": seg(3 * 3600), "muestras_min": 40,
          "caracteristicas": ["brillo", "contraste", "saturacion", "nitidez", "area_lesion"],
          "tasa_alertas_referencia": 0.254, "tasa_alertas_rango": (0.12, 0.40), "p_valor": 0.01}


# ------------------------------------------------------------------------------------------------ reglas
@dataclass
class Regla:
    clave: str
    titulo: str
    prioridad: str                 # P1 (crítico) … P4 (informativo)
    componente: str                # agrupa alertas del mismo componente en un incidente
    tipo: str                      # burn_rate | umbral | deriva
    runbook: str
    parametros: dict = field(default_factory=dict)
    para_s: float = 0.0            # debe sostenerse este tiempo antes de disparar
    resolver_para_s: float = 30.0  # debe estar sana este tiempo para resolverse (histéresis)
    impacto: str = ""
    accion_automatica: str | None = None


REGLAS: list[Regla] = [
    # --- presupuesto de error: patrón de Google SRE de ventanas múltiples (ventana larga Y ventana corta)
    Regla("disp_quema_rapida", "Disponibilidad: consumo rápido del presupuesto de error", "P1", "servicio", "burn_rate",
          "RB-04", {"slo": "disponibilidad", "factor": 14.4, "larga_s": seg(3600), "corta_s": seg(300)},
          para_s=0, impacto="Médicos sin servicio: no se pueden analizar estudios.", accion_automatica="reemplazar_instancia"),
    Regla("lat_quema_rapida", "Latencia: consumo rápido del presupuesto de error", "P2", "servicio", "burn_rate",
          "RB-02", {"slo": "latencia", "factor": 14.4, "larga_s": seg(3600), "corta_s": seg(300)},
          para_s=20, impacto="Análisis lentos: retrasa la consulta y se agotan tiempos de espera.",
          accion_automatica="reemplazar_instancia"),
    Regla("lat_quema_lenta", "Latencia: consumo sostenido del presupuesto de error", "P3", "servicio", "burn_rate",
          "RB-02", {"slo": "latencia", "factor": 6.0, "larga_s": seg(6 * 3600), "corta_s": seg(1800)},
          para_s=30, impacto="Degradación gradual; agotará el presupuesto en días."),
    # --- calidad clínica del modelo (con retroalimentación confirmada)
    Regla("calidad_precision", "Calidad: precisión del modelo por debajo del objetivo", "P2", "modelo", "umbral",
          "RB-01", {"metrica": "precision_ic_sup", "op": "<", "valor": CALIDAD["precision_min"]},
          para_s=20, impacto="Exceso de falsas alarmas: carga innecesaria al médico y pérdida de confianza.",
          accion_automatica="rollback_modelo"),
    Regla("calidad_recall", "Calidad: el modelo deja pasar endometriomas (recall bajo)", "P1", "modelo", "umbral",
          "RB-01", {"metrica": "recall_ic_sup", "op": "<", "valor": CALIDAD["recall_min"]},
          para_s=20, impacto="Riesgo clínico: casos no detectados.", accion_automatica="rollback_modelo"),
    # --- deriva (alerta temprana, antes de tener etiquetas)
    Regla("deriva_prediccion", "Deriva de predicción: la tasa de alertas cambió de forma significativa", "P2", "modelo", "deriva",
          "RB-01", {"metrica": "tasa_alertas_ventana"}, para_s=20,
          impacto="Señal temprana de modelo degradado o población distinta.", accion_automatica="rollback_modelo"),
    Regla("deriva_datos", "Deriva de datos: las imágenes de entrada son distintas a las de entrenamiento", "P3", "datos", "deriva",
          "RB-03", {"metrica": "psi_max"}, para_s=20,
          impacto="El modelo opera fuera de su dominio: resultados poco confiables.", accion_automatica="activar_guardia_ood"),
    Regla("presupuesto_bajo", "Presupuesto de error por debajo del 25 %", "P4", "servicio", "umbral", "RB-02",
          {"metrica": "presupuesto_restante_min", "op": "<", "valor": 0.25}, para_s=0,
          impacto="Congelar cambios no urgentes hasta recuperar el presupuesto."),
]

PRIORIDADES = {
    "P1": {"nombre": "Crítico", "canal": ["pager", "chat"], "respuesta_min": 5,
           "criterio": "Servicio caído o riesgo clínico directo (casos no detectados)."},
    "P2": {"nombre": "Alto", "canal": ["pager", "chat"], "respuesta_min": 15,
           "criterio": "Degradación que afecta a los usuarios ahora (lento o falsas alarmas)."},
    "P3": {"nombre": "Medio", "canal": ["ticket", "chat"], "respuesta_min": 240,
           "criterio": "Riesgo creciente sin impacto inmediato (deriva, consumo lento)."},
    "P4": {"nombre": "Informativo", "canal": ["resumen_diario"], "respuesta_min": 1440,
           "criterio": "Tendencias y avisos de gestión."},
}

# ------------------------------------------------------------------------------------------------ anti-ruido
ANTI_RUIDO = {
    "renotificar_cada_s": seg(4 * 3600),         # no repetir la misma notificación antes de este tiempo
    "agrupar_s": seg(2 * 3600),                  # alertas del mismo componente se agrupan en un incidente
    # una alerta activa del componente de la izquierda suprime las de la derecha (causa raíz común)
    "inhibiciones": [("disp_quema_rapida", ["lat_quema_rapida", "lat_quema_lenta", "deriva_prediccion", "presupuesto_bajo"]),
                     ("deriva_datos", ["deriva_prediccion"])],
    "silencios": [],                              # [(clave_regla, desde_ts, hasta_ts, motivo)] p. ej. mantenimiento
}

# Política de respuestas automáticas (guardas para evitar acciones peligrosas o en bucle)
POLITICA_AUTOMATICA = {
    "rollback_modelo": {"requiere": "cambio de modelo en las últimas 24 h reales", "ventana_cambio_s": seg(24 * 3600),
                        "max_por_hora_real": 1},
    "reemplazar_instancia": {"max_por_hora_real": 2, "requiere": "salud de la instancia degradada"},
    "activar_guardia_ood": {"max_por_hora_real": 1},
    "solicitar_reentrenamiento": {"requiere": "aprobación humana (no se reentrena automáticamente)"},
}

# Reglas "ingenuas" (sin controles) que se evalúan en paralelo solo para medir cuánto ruido se evita
REGLAS_INGENUAS = [
    ("latencia_individual", "cualquier solicitud > 3 s"),
    ("tasa_alertas_1min", "tasa de alertas del último minuto fuera de 12–40 %"),
    ("psi_cualquiera", "cualquier característica con PSI > 0.10"),
    ("error_individual", "cualquier error 5xx"),
    ("calidad_puntual", "recall o precisión puntual bajo el objetivo, sin intervalo de confianza"),
]
