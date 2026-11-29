"""Registros visuais livres de direitos para estados brasileiros (27 UFs) e partidos TSE."""

from tsze.visuals.brazil import (
    BRAZIL_PARTIES,
    BRAZIL_STATES,
    PartyVisual,
    StateVisual,
    get_party_visual,
    get_state_visual,
    infer_entity_colors,
    load_brazil_geo,
    render_party_badge_html,
    render_state_flag_svg,
)

__all__ = [
    "BRAZIL_PARTIES",
    "BRAZIL_STATES",
    "PartyVisual",
    "StateVisual",
    "get_party_visual",
    "get_state_visual",
    "infer_entity_colors",
    "load_brazil_geo",
    "render_party_badge_html",
    "render_state_flag_svg",
]
