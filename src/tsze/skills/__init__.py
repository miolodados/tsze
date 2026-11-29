"""Sistema de skills sob demanda (progressive disclosure) do TS-Zé."""

from tsze.skills.loader import (
    SkillDocument,
    SkillMeta,
    SkillRegistry,
    load_default_skill_registry,
)

__all__ = [
    "SkillDocument",
    "SkillMeta",
    "SkillRegistry",
    "load_default_skill_registry",
]
