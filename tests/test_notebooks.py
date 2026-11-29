"""Testes estruturais, sintáticos e de segurança nos notebooks do TS-Zé (Phase 5 — #7)."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = [
    REPO_ROOT / "notebooks" / "01_core_walkthrough_and_benchmark.ipynb",
    REPO_ROOT / "notebooks" / "02_live_agent_evaluation_gemini_gemma.ipynb",
    REPO_ROOT / "notebooks" / "03_tsze_quick_demo_display.ipynb",
    REPO_ROOT / "notebooks" / "04_tsze_local_llm_tpu.ipynb",
    REPO_ROOT / "notebooks" / "tsze_mvp_kaggle.ipynb",
]


def test_notebooks_valid_compile_ptbr_and_secret_free() -> None:
    secret_pattern = re.compile(
        r"(AQ\.[0-9A-Za-z\-_]{10,}|AIza[0-9A-Za-z\-_]{10,}|KGAT_[0-9A-Za-z]+|@hotmail\.com)"
    )
    for nb_path in NOTEBOOKS:
        assert nb_path.exists(), f"Notebook ausente: {nb_path}"
        raw = nb_path.read_text(encoding="utf-8")
        assert not secret_pattern.search(raw), f"Possível segredo ou e-mail encontrado em {nb_path}"

        nb = json.loads(raw)
        assert nb.get("nbformat") == 4
        decoded = json.dumps(nb, ensure_ascii=False)
        assert not secret_pattern.search(decoded), f"Segredo decodificado em {nb_path}"
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 3
        for idx, cell in enumerate(code_cells):
            cell_src = "".join(cell.get("source", []))
            compile(cell_src, f"{nb_path.name}#cell{idx}", "exec")
            assert "tse = TSZeAgent" not in cell_src, f"Use `tsze = TSZeAgent` em {nb_path.name}"
            assert "display(tse.ask" not in cell_src, f"Use `tsze.pergunta(...)` sem display() em {nb_path.name}"

    mvp_path = REPO_ROOT / "notebooks" / "tsze_mvp_kaggle.ipynb"
    mvp_nb = json.loads(mvp_path.read_text(encoding="utf-8"))
    mvp_raw = json.dumps(mvp_nb, ensure_ascii=False)
    assert "daniellmattos/tse-eleicoes-dados-v2" in mvp_raw
    assert "Tribunal Superior Eleitoral" in mvp_raw
    assert "não oficial" in mvp_raw.lower()
    assert "free tier" in mvp_raw.lower()
