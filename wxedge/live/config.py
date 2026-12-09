"""Configuración del sistema en producción.

Todo lo que depende de un servicio externo está verificado contra respuestas reales
(7-dic-2026): estructura de eventos de Gamma, etiquetas, fuente de resolución, libros del CLOB,
METAR de AWC, Open-Meteo (ensemble y previous runs) e IEM.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("WXEDGE_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
SITE = ROOT / "site"

MODEL_VERSION = "v1-mezcla"
MODEL_VERSION_RESPALDO = "v0-ens-bc"   # si una estación no tiene datos para v1

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
AWC = "https://aviationweather.gov/api/data"
OM_ENSEMBLE = "https://ensemble-api.open-meteo.com/v1/ensemble"
OM_PREVIOUS = "https://previous-runs-api.open-meteo.com/v1/forecast"
OM_FORECAST = "https://api.open-meteo.com/v1/forecast"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_MOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"

# Etiqueta 'daily-temperature' de Gamma (incluye máximas y mínimas diarias).
TAG_DAILY_TEMPERATURE = 103040

USER_AGENT = "wxedge/0.2 (investigacion personal; github)"


@dataclass(frozen=True)
class Params:
    # Universo
    max_estaciones: int = 50          # todas las ciudades con mercados de máxima (la simulación cubrió las 48)
    dias_adelante: int = 3            # eventos hasta hoy + 3 días (hora local)
    dias_seguimiento: int = 4         # días tras el cierre para esperar la resolución oficial
    # Pronósticos
    ens_modelos: tuple = ("ecmwf_ifs025", "gfs025", "icon_seamless")
    ens_refresco_h: float = 3.0
    calib_modelos: tuple = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")
    calib_dias: int = 45
    calib_refresco_h: float = 24.0
    calib_por_ciclo: int = 10         # estaciones calibradas por ciclo (IEM limita la frecuencia)
    # Modelo v1: mezcla de modelos deterministas calibrados por estación
    det_modelos: tuple = ("ncep_nbm_conus", "ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless",
                          "meteofrance_seamless", "ukmo_seamless", "jma_seamless", "gem_seamless")
    det_refresco_h: float = 2.0
    nbs_refresco_h: float = 3.0
    peso_potencia: float = 4.0        # pesos ∝ 1/error^4: los modelos que mejor le atinan a la estación mandan
    min_dias_modelo: int = 15
    inflacion_oos: float = 1.25       # el error fuera de muestra es ~25 % mayor que el de la ventana (prueba en KLGA)
    sd_min_c: float = 0.45
    # Modelo v0 (respaldo)
    rmse_prior_c: float = 1.1         # error típico a 1 día si no hay calibración (°C)
    rmse_prior_peso: float = 5.0      # días equivalentes del valor a priori
    min_dias_calibracion: int = 20    # sin esto la estación no opera en papel
    max_dif_mediana_rmse: float = 1.5 # mediana modelo vs mercado > 1,5 errores típicos -> vigilar
    tau_min_c: float = 0.4            # dispersión adicional mínima (°C)
    # Ejecución simulada
    capital_inicial: float = 1000.0   # capital simulado para la curva de capital
    stake_usd: float = 10.0
    fee_rate: float = 0.01            # Weather desde el 20-nov-2026
    n_eff_margen: float = 200.0       # margen de seguridad: q_bajo = q - 1,28·sqrt(q(1-q)/n)
    max_abiertas: int = 150           # tope de seguridad; el límite real es el capital libre
    max_por_evento: int = 99          # toda señal candidata se registra (si hay capital libre)
    # Presupuesto del ciclo
    limite_segundos: float = 480.0


PARAMS = Params()

# Ciudades conocidas -> estación, solo como respaldo si la fuente de resolución no trae el código.
ICAO_RESPALDO = {
    "nyc": "KLGA", "new york": "KLGA", "chicago": "KORD", "dallas": "KDAL", "seattle": "KSEA",
    "atlanta": "KATL", "miami": "KMIA", "london": "EGLC", "paris": "LFPG", "toronto": "CYYZ",
    "seoul": "RKSI", "munich": "EDDM",
}

MESES = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], start=1)}
