# src/qa/patterns.py
import re, unicodedata
from typing import Optional, Dict, List

def _norm(txt: str) -> str:
    # minúsculas + sin acentos + espacios simples
    t = unicodedata.normalize("NFKD", txt).encode("ascii","ignore").decode("ascii")
    t = re.sub(r"\s+", " ", t.lower()).strip()
    return t

# Meses (completos y abreviados)
MESES = {
    "enero":1,"ene":1,
    "febrero":2,"feb":2,
    "marzo":3,"mar":3,
    "abril":4,"abr":4,
    "mayo":5,"may":5,
    "junio":6,"jun":6,
    "julio":7,"jul":7,
    "agosto":8,"ago":8,
    "septiembre":9,"setiembre":9,"sep":9,"set":9,
    "octubre":10,"oct":10,
    "noviembre":11,"nov":11,
    "diciembre":12,"dic":12
}

# ------------ Variables y métricas ------------
VAR_ALIASES = {
    # Evapotranspiración / Penman
    r"\b(et0|eto|etc|penman|evapotrans?p(iracion)?)\b": ("etc_penman", "mm/d"),
    r"\b(piche|piche)\b": ("evap_piche", "mm"),
    r"\b(tanque ?a|evap(ora)?cion tanque)\b": ("evap_tanque", "mm"),
    # Meteo
    r"\b(precip(itacion)?|lluvia|pp)\b": ("precip", "mm"),
    r"\b(temp(eratura)? m(a|a)x(ima)?)\b": ("temp_max", "°C"),
    r"\b(temp(eratura)? m[ii]n(ima)?)\b": ("temp_min", "°C"),
    r"\b(temp(eratura)? media)\b": ("temp_med", "°C"),
    r"\b(hr( media)?|humedad( relativa)?( media)?)\b": ("hr_media", "%"),
    r"\b(viento|vel(ocidad)? del viento)\b": ("viento", "km/dia"),
    r"\b(rad(iacion)?( solar)?)\b": ("rad_solar", "cal/cm2·dia"),
    # Días con lluvia
    r"\b(dias con lluvia|dias lluviosos)\b": ("rain_days", "dias"),
}

METRIC_ALIASES = {
    r"\b(max(imo)?)\b": "max",
    r"\b(min(imo)?)\b": "min",
    r"\b(prom(edio)?|media)\b": "mean",
    r"\b(suma|acumulad[oa])\b": "sum",
    r"\b(dias con lluvia|dias lluviosos)\b": "count_rain_days",
}

def _find_first(pattern_map: Dict[str,str], text: str) -> Optional[str]:
    for pat, val in pattern_map.items():
        if re.search(pat, text, flags=re.I):
            return val
    return None

# ---------- Estaciones: generador de alias ----------
def build_station_resolver(station_names: List[str]):
    """Devuelve (resolver_fn, alias_map) para matchear texto -> nombre oficial."""
    alias_map = {}  # alias_norm -> nombre_oficial
    manual = {
        # atajos útiles (puedes ajustar/añadir)
        "la estanzuela": "INIA La Estanzuela",
        "estanzuela": "INIA La Estanzuela",
        "le": "INIA La Estanzuela",

        "la magnolia": "INIA La Magnolia",
        "magnolia": "INIA La Magnolia",
        "lm": "INIA La Magnolia",

        "las brujas": "INIA Las Brujas",
        "brujas": "INIA Las Brujas",
        "lb": "INIA Las Brujas",

        "paysandu": "INIA Paysandú",
        "paysandu": "INIA Paysandú",  # sin tilde
        "paysandu?": "INIA Paysandú",  # por si acaso

        "salto grande": "INIA Salto Grande",
        "sg": "INIA Salto Grande",
    }

    for full in station_names:
        n_full = _norm(full)
        alias_map[n_full] = full
        # Quitar "inia " inicial
        n_no_inia = _norm(n_full.replace("inia ", ""))
        alias_map[n_no_inia] = full
        # Palabras sin "inia"
        words = [w for w in n_no_inia.split(" ") if w not in {"inia"}]
        # alias por join
        alias_map[" ".join(words)] = full
        # primeras letras (si >=2 palabras)
        if len(words) >= 2:
            initials = "".join(w[0] for w in words)
            alias_map[initials] = full

    for k, v in manual.items():
        alias_map[_norm(k)] = v

    def resolve(text: str) -> Optional[str]:
        t = _norm(text)
        # match por substring (el más largo primero)
        for alias in sorted(alias_map.keys(), key=len, reverse=True):
            if alias and alias in t:
                return alias_map[alias]
        return None

    return resolve, alias_map

# ---------- Parser principal ----------
def parse_query(q: str, station_names: List[str]) -> dict:
    resolve_station, _ = build_station_resolver(station_names)
    qnorm = _norm(q)

    station = resolve_station(qnorm)
    metric  = _find_first(METRIC_ALIASES, qnorm)
    var_key = _find_first(VAR_ALIASES, qnorm)

    var, unit = (None, None)
    if var_key:
        if var_key == "rain_days":
            var, unit = "precip", "dias"  # se contará precip>0
        else:
            for pat, tup in VAR_ALIASES.items():
                if re.search(pat, qnorm, flags=re.I):
                    var, unit = tup
                    break

    # mes
    month = None
    for mname, mid in MESES.items():
        if re.search(rf"\b{mname}\b", qnorm):
            month = mid
            break

    # año
    year = None
    m = re.search(r"\b(19|20)\d{2}\b", qnorm)
    if m:
        year = int(m.group(0))

    climatologia = bool(re.search(r"\bclimatolog[ii]a|historico|hist[oó]rico\b", qnorm)) and (year is None)

    return {
        "station": station,
        "variable": var,
        "unit": unit,
        "metric": metric,
        "month": month,
        "year": year,
        "climatologia": climatologia,
    }
