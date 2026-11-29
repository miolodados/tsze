"""Carregamento progressivo (on-demand) de skills `SKILL.md` para o agente TS-Zé.

Segue o padrão de *progressive disclosure* em 2 níveis:
1. Descoberta leve: apenas `name` e `description` (frontmatter YAML) entram no prompt de sistema.
2. Carregamento sob demanda: o agente chama `load_skill(skill_name)` e recebe o corpo completo
   do `SKILL.md` como `ToolMessage`, mantendo o contexto inicial enxuto para modelos locais.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent / "builtin"


@dataclass(frozen=True, slots=True)
class SkillMeta:
    """Metadados leves expostos no índice inicial do system prompt."""

    name: str
    description: str
    path: Path


@dataclass(frozen=True, slots=True)
class SkillDocument:
    """Conteúdo completo de uma skill carregada sob demanda."""

    meta: SkillMeta
    body: str


def _parse_skill_file(path: Path) -> SkillDocument:
    raw = path.read_text(encoding="utf-8")
    name = path.parent.name
    description = ""
    body = raw.strip()

    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            frontmatter = yaml.safe_load(parts[1]) or {}
            if isinstance(frontmatter, dict):
                if isinstance(frontmatter.get("name"), str) and frontmatter["name"].strip():
                    name = frontmatter["name"].strip()
                if isinstance(frontmatter.get("description"), str):
                    description = frontmatter["description"].strip()
            body = parts[2].strip()

    if not description:
        first_line = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), name)
        description = first_line[:160]

    return SkillDocument(meta=SkillMeta(name=name, description=description, path=path), body=body)


class SkillRegistry:
    """Registro de skills descobertas em diretórios `SKILL.md`."""

    def __init__(self, skill_dirs: Iterable[Path] = ()) -> None:
        self._skills: dict[str, SkillDocument] = {}
        for root in skill_dirs:
            self.register_dir(Path(root))

    def register_dir(self, root: Path) -> None:
        """Descobre todos os arquivos `*/SKILL.md` dentro de `root`."""
        if not root.exists() or not root.is_dir():
            return
        for skill_file in sorted(root.glob("*/SKILL.md")):
            doc = _parse_skill_file(skill_file)
            self._skills[doc.meta.name] = doc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._skills))

    def list_meta(self) -> tuple[SkillMeta, ...]:
        return tuple(self._skills[k].meta for k in sorted(self._skills))

    def get(self, name: str) -> SkillDocument | None:
        key = name.strip()
        if key in self._skills:
            return self._skills[key]
        low = key.lower()
        for k, doc in self._skills.items():
            if k.lower() == low:
                return doc
        return None

    def to_prompt_index(self) -> str:
        """Formata o índice compacto (nome + 1 linha) para o prompt de sistema."""
        if not self._skills:
            return ""
        lines = [
            f"- `{meta.name}`: {meta.description}"
            for meta in self.list_meta()
        ]
        return "\n".join(lines)


def load_default_skill_registry(extra_dirs: Iterable[Path] = ()) -> SkillRegistry:
    """Carrega as skills embutidas do TS-Zé mais diretórios extras opcionais."""
    dirs = [BUILTIN_SKILLS_DIR, *[Path(p) for p in extra_dirs]]
    return SkillRegistry(dirs)
