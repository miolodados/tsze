"""Paletas oficiais, coordenadas de mapa e mini-bandeiras geométricas para UFs e partidos do Brasil.

Governança de direitos autorais:
- Bandeiras estaduais brasileiras são símbolos oficiais em domínio público (Lei nº 9.610/1998,
  art. 8º, IV). Aqui renderizamos faixas geométricas SVG minimalistas originais (zero dependência
  externa, funcionamento 100% offline).
- Logotipos de partidos políticos são marcas registradas; por isso NÃO replicamos logotipos,
  fornecendo apenas número oficial do TSE, sigla e cor primária para gráficos e badges.
"""

from __future__ import annotations

import functools
import html
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class StateVisual:
    """Metadados visuais e posição no mapa em grade das 27 UFs (+ ZZ Exterior)."""

    uf: str
    name: str
    region: str
    primary_color: str
    secondary_color: str
    accent_color: str
    grid_col: int
    grid_row: int
    flag_pattern: str  # "h3" | "v3" | "diag" | "canton" | "h2"


@dataclass(frozen=True, slots=True)
class PartyVisual:
    """Identidade cromática e código TSE de partidos políticos brasileiros (sem logos protegidos)."""

    sigla: str
    numero: int
    nome: str
    color: str
    text_color: str = "#ffffff"


# Posicionamento geográfico em grade 8x8 reproduzindo a silhueta do Brasil
BRAZIL_STATES: dict[str, StateVisual] = {
    # Norte
    "RR": StateVisual("RR", "Roraima", "Norte", "#009739", "#002776", "#FFDF00", 2, 0, "diag"),
    "AP": StateVisual("AP", "Amapá", "Norte", "#009739", "#002776", "#FFDF00", 4, 0, "h3"),
    "AM": StateVisual("AM", "Amazonas", "Norte", "#003399", "#D52B1E", "#FFFFFF", 1, 1, "canton"),
    "PA": StateVisual("PA", "Pará", "Norte", "#D52B1E", "#FFFFFF", "#003399", 3, 1, "diag"),
    "AC": StateVisual("AC", "Acre", "Norte", "#009739", "#FFDF00", "#D52B1E", 0, 2, "diag"),
    "RO": StateVisual("RO", "Rondônia", "Norte", "#009739", "#003399", "#FFDF00", 1, 2, "diag"),
    "TO": StateVisual("TO", "Tocantins", "Norte", "#0072CE", "#FFCC00", "#FFFFFF", 4, 2, "diag"),
    # Nordeste
    "MA": StateVisual("MA", "Maranhão", "Nordeste", "#C8102E", "#111827", "#003399", 5, 1, "canton"),
    "PI": StateVisual("PI", "Piauí", "Nordeste", "#009739", "#FFDF00", "#002776", 5, 2, "canton"),
    "CE": StateVisual("CE", "Ceará", "Nordeste", "#009739", "#FFDF00", "#FFFFFF", 6, 1, "h3"),
    "RN": StateVisual("RN", "Rio Grande do Norte", "Nordeste", "#009739", "#FFFFFF", "#FFDF00", 7, 1, "h2"),
    "PB": StateVisual("PB", "Paraíba", "Nordeste", "#C8102E", "#111827", "#FFFFFF", 7, 2, "v3"),
    "PE": StateVisual("PE", "Pernambuco", "Nordeste", "#005EB8", "#D52B1E", "#FFDF00", 6, 2, "h2"),
    "AL": StateVisual("AL", "Alagoas", "Nordeste", "#D52B1E", "#FFFFFF", "#005EB8", 7, 3, "v3"),
    "SE": StateVisual("SE", "Sergipe", "Nordeste", "#009739", "#FFDF00", "#002776", 6, 3, "canton"),
    "BA": StateVisual("BA", "Bahia", "Nordeste", "#003399", "#D52B1E", "#FFFFFF", 5, 3, "canton"),
    # Centro-Oeste
    "MT": StateVisual("MT", "Mato Grosso", "Centro-Oeste", "#003399", "#009739", "#FFDF00", 2, 3, "h3"),
    "GO": StateVisual("GO", "Goiás", "Centro-Oeste", "#009739", "#FFDF00", "#003399", 3, 3, "canton"),
    "DF": StateVisual("DF", "Distrito Federal", "Centro-Oeste", "#009739", "#FFDF00", "#FFFFFF", 4, 3, "h3"),
    "MS": StateVisual("MS", "Mato Grosso do Sul", "Centro-Oeste", "#0072CE", "#009739", "#FFDF00", 2, 4, "diag"),
    # Sudeste
    "MG": StateVisual("MG", "Minas Gerais", "Sudeste", "#D52B1E", "#FFFFFF", "#111827", 4, 4, "h3"),
    "ES": StateVisual("ES", "Espírito Santo", "Sudeste", "#0095D9", "#FFFFFF", "#F48FB1", 5, 4, "h3"),
    "SP": StateVisual("SP", "São Paulo", "Sudeste", "#111827", "#D52B1E", "#FFFFFF", 3, 5, "canton"),
    "RJ": StateVisual("RJ", "Rio de Janeiro", "Sudeste", "#0072CE", "#FFFFFF", "#D52B1E", 4, 5, "h2"),
    # Sul
    "PR": StateVisual("PR", "Paraná", "Sul", "#009739", "#FFFFFF", "#002776", 3, 6, "diag"),
    "SC": StateVisual("SC", "Santa Catarina", "Sul", "#D52B1E", "#FFFFFF", "#009739", 4, 6, "h3"),
    "RS": StateVisual("RS", "Rio Grande do Sul", "Sul", "#009739", "#D52B1E", "#FFDF00", 3, 7, "diag"),
    # Exterior (badge fora da grade territorial)
    "ZZ": StateVisual("ZZ", "Exterior", "Exterior", "#475569", "#94A3B8", "#E2E8F0", 7, 7, "h2"),
}


BRAZIL_PARTIES: dict[str, PartyVisual] = {
    "PT": PartyVisual("PT", 13, "Partido dos Trabalhadores", "#CC0000"),
    "PL": PartyVisual("PL", 22, "Partido Liberal", "#1D3A8A"),
    "MDB": PartyVisual("MDB", 15, "Movimento Democrático Brasileiro", "#009739"),
    "PSD": PartyVisual("PSD", 55, "Partido Social Democrático", "#F59E0B", "#111827"),
    "PP": PartyVisual("PP", 11, "Progressistas", "#0284C7"),
    "UNIÃO": PartyVisual("UNIÃO", 44, "União Brasil", "#2563EB"),
    "UNIAO": PartyVisual("UNIÃO", 44, "União Brasil", "#2563EB"),
    "REPUBLICANOS": PartyVisual("REPUBLICANOS", 10, "Republicanos", "#0F4C81"),
    "PSDB": PartyVisual("PSDB", 45, "Partido da Social Democracia Brasileira", "#005CA9"),
    "PDT": PartyVisual("PDT", 12, "Partido Democrático Trabalhista", "#E11D48"),
    "PSB": PartyVisual("PSB", 40, "Partido Socialista Brasileiro", "#EA580C"),
    "PODE": PartyVisual("PODE", 20, "Podemos", "#16A34A"),
    "PODEMOS": PartyVisual("PODE", 20, "Podemos", "#16A34A"),
    "PSOL": PartyVisual("PSOL", 50, "Partido Socialismo e Liberdade", "#7C3AED"),
    "PCDOB": PartyVisual("PCdoB", 65, "Partido Comunista do Brasil", "#B91C1C"),
    "AVANTE": PartyVisual("AVANTE", 70, "Avante", "#D97706"),
    "SOLIDARIEDADE": PartyVisual("SOLIDARIEDADE", 77, "Solidariedade", "#F97316"),
    "PRD": PartyVisual("PRD", 25, "Partido Renovação Democrática", "#1E3A8A"),
    "NOVO": PartyVisual("NOVO", 30, "Partido Novo", "#FF6B00"),
    "PV": PartyVisual("PV", 43, "Partido Verde", "#15803D"),
    "REDE": PartyVisual("REDE", 18, "Rede Sustentabilidade", "#0D9488"),
    "CIDADANIA": PartyVisual("CIDADANIA", 23, "Cidadania", "#EC4899"),
    "MOBILIZA": PartyVisual("MOBILIZA", 33, "Mobilização Nacional", "#DC2626"),
    "AGIR": PartyVisual("AGIR", 36, "Agir", "#0369A1"),
    "DC": PartyVisual("DC", 27, "Democracia Cristã", "#0284C7"),
    "PRTB": PartyVisual("PRTB", 28, "Partido Renovador Trabalhista Brasileiro", "#047857"),
    "PMB": PartyVisual("PMB", 35, "Partido da Mulher Brasileira", "#DB2777"),
    "PSTU": PartyVisual("PSTU", 16, "Partido Socialista dos Trabalhadores Unificado", "#991B1B"),
    "PCB": PartyVisual("PCB", 21, "Partido Comunista Brasileiro", "#7F1D1D"),
    "PCO": PartyVisual("PCO", 29, "Partido da Causa Operária", "#991B1B"),
    "UP": PartyVisual("UP", 80, "Unidade Popular", "#1F2937"),
    "MISSÃO": PartyVisual("MISSÃO", 14, "Partido Missão", "#FACC15", "#111827"),
    "MISSAO": PartyVisual("MISSÃO", 14, "Partido Missão", "#FACC15", "#111827"),
}


def get_state_visual(uf: str) -> StateVisual | None:
    """Retorna os metadados visuais da UF brasileira (ou None se não reconhecida)."""
    return BRAZIL_STATES.get(str(uf or "").strip().upper())


def get_party_visual(sigla: str) -> PartyVisual | None:
    """Retorna a cor e código TSE do partido brasileiro (ou None se não reconhecido)."""
    key = str(sigla or "").strip().upper()
    return BRAZIL_PARTIES.get(key)


def render_state_flag_svg(uf: str, *, width: int = 24, height: int = 16) -> str:
    """Gera uma mini-bandeira SVG geométrica minimalista (100% offline, domínio público)."""
    st = get_state_visual(uf)
    if st is None:
        return ""
    c1, c2, c3 = st.primary_color, st.secondary_color, st.accent_color
    if st.flag_pattern == "v3":
        body = (
            f"<rect width='8' height='16' fill='{c1}'/>"
            f"<rect x='8' width='8' height='16' fill='{c2}'/>"
            f"<rect x='16' width='8' height='16' fill='{c3}'/>"
        )
    elif st.flag_pattern == "h2":
        body = (
            f"<rect width='24' height='8' fill='{c1}'/>"
            f"<rect y='8' width='24' height='8' fill='{c2}'/>"
        )
    elif st.flag_pattern == "diag":
        body = (
            f"<rect width='24' height='16' fill='{c1}'/>"
            f"<polygon points='0,16 24,0 24,16' fill='{c2}'/>"
            f"<polygon points='0,13 21,0 24,0 24,3 3,16 0,16' fill='{c3}'/>"
        )
    elif st.flag_pattern == "canton":
        body = (
            f"<rect width='24' height='16' fill='{c2}'/>"
            f"<rect y='0' width='24' height='4' fill='{c1}'/>"
            f"<rect y='8' width='24' height='4' fill='{c1}'/>"
            f"<rect width='10' height='9' fill='{c3}'/>"
        )
    else:  # h3
        body = (
            f"<rect width='24' height='5.4' fill='{c1}'/>"
            f"<rect y='5.3' width='24' height='5.4' fill='{c2}'/>"
            f"<rect y='10.6' width='24' height='5.4' fill='{c3}'/>"
        )
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 24 16' aria-label='Bandeira {html.escape(st.uf)}' "
        "style='border-radius:2px;box-shadow:0 0 0 1px rgba(0,0,0,0.12);vertical-align:middle;'>"
        f"{body}</svg>"
    )


def render_party_badge_html(sigla: str) -> str:
    """Renderiza badge colorido com número oficial do TSE + sigla do partido (sem logo protegido)."""
    pv = get_party_visual(sigla)
    if pv is None:
        return ""
    return (
        f"<span style='display:inline-flex;align-items:center;gap:4px;padding:1px 7px;"
        f"border-radius:999px;background:{pv.color};color:{pv.text_color};"
        f"font-size:11px;font-weight:700;letter-spacing:0.02em;'>"
        f"<span style='opacity:0.85;font-weight:600;'>{pv.numero}</span>"
        f"<span>{html.escape(pv.sigla)}</span></span>"
    )


def infer_entity_colors(values: Iterable[object]) -> tuple[str | None, dict[str, str]]:
    """Detecta se uma lista de rótulos corresponde a UFs ou partidos e retorna `(tipo, {label: hex})`."""
    unique = [str(v).strip() for v in values if v is not None and str(v).strip()]
    if not unique:
        return (None, {})
    dedup = list(dict.fromkeys(unique))

    state_hits = {v: get_state_visual(v) for v in dedup}
    state_matched = {k: sv.primary_color for k, sv in state_hits.items() if sv is not None}
    if state_matched and len(state_matched) >= max(2, int(len(dedup) * 0.5)):
        return ("state", state_matched)

    party_hits = {v: get_party_visual(v) for v in dedup}
    party_matched = {k: pv.color for k, pv in party_hits.items() if pv is not None}
    if party_matched and len(party_matched) >= max(1, int(len(dedup) * 0.5)):
        return ("party", party_matched)

    return (None, {})


@functools.lru_cache(maxsize=1)
def load_brazil_geo() -> dict[str, object]:
    """Carrega os polígonos SVG simplificados das 27 UFs (malha oficial IBGE, domínio público)."""
    geo_path = Path(__file__).resolve().parent / "brazil_geo.json"
    return json.loads(geo_path.read_text(encoding="utf-8"))
