# TS-Zé (`tsze`) — Copiloto Analítico para Dados Eleitorais 2026

> **Aviso de Independência Institucional:** O **TS-Zé** é um projeto independente, aberto e **não oficial** mantido pelo coletivo **Miolo Dados**. Não possui qualquer vínculo, afiliação, endosso ou patrocínio do **Tribunal Superior Eleitoral (TSE)**, de partidos políticos ou de candidaturas. Todos os resultados derivam exclusivamente de dados públicos abertos do TSE, preservando atribuição, proveniência e rigor metodológico.

---

## 1. Visão e Propósito

O **TS-Zé** recebe perguntas em português sobre as **Eleições Gerais Brasileiras de 2026** e devolve respostas **verificáveis, reproduzíveis e metodologicamente responsáveis**, sempre acompanhadas de:

- **Conclusão objetiva** ancorada no resultado real da consulta;
- **Gráficos interativos** (`ztd-charts` em React + **mapa vetorial real das 27 UFs do Brasil** gerado da malha oficial do IBGE, com modos *Coroplético*, *Bolhas* e *Cores das UFs*, mini-bandeiras em domínio público e cores/números TSE de partidos sem logotipos protegidos);
- **Skills sob demanda (`SKILL.md` + `load_skill`)** com *progressive disclosure* para manter o prompt enxuto;
- **SQL efetivamente executado** (capturado diretamente do executor, nunca reconstruído por texto livre);
- **Fonte, versão do dataset, granularidade, metodologia e limitações** (incluindo abstenção justificada quando a base não sustenta a pergunta).

---

## 2. Arquitetura em Camadas (Diagrama ASCII)

```text
+------------------------------------------------------------------------------+
|                      USUÁRIO / COLAB / KAGGLE NOTEBOOK                       |
|       "Mostre no mapa do Brasil a taxa de abstenção por UF no 2º turno"      |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                         TS-Zé AGENT LOOP (tsze.agent)                        |
|   Limites estritos: max_iterations | max_tool_calls | max_sql_repairs | TTL  |
|                                                                              |
|  +-----------------+ +---------------+ +--------------+ +------------------+ |
|  | get_guidelines  | |  get_catalog  | |  load_skill  | | make_interactive | |
|  | Regras & Zero   | | Gold / Silver | | SKILL.md sob | | _chart / _chart  | |
|  | PII             | | / Bronze      | | demanda      | | ztd + brazil_map | |
|  +-----------------+ +---------------+ +--------------+ +------------------+ |
|                                    |                                         |
|                        +-----------+-----------+                             |
|                        |    run_query(sql)     |                             |
|                        | ÚNICA porta de SQL RO |                             |
|                        +-----------+-----------+                             |
|                                    |                                         |
|  +---------------------------------+--------------------------------------+  |
|  |            ORQUESTRAÇÃO LANGGRAPH / LANGCHAIN / LANGSMITH              |  |
|  |  StateGraph(agent_node <-> tools_node) + `@traceable` (opt-in)         |  |
|  |   ├── ChatGoogleGenerativeAI (`gemini-3.*-flash*` & `gemma-4-*-it`)    |  |
|  |   ├── _LocalReasoningChatOpenAI (vLLM / llama.cpp com reasoning)       |  |
|  |   └── ProviderChatModelAdapter + MockLLMProvider (testes offline CPU)  |  |
+--+---------------------------------+--------------------------------------+--+
                                     |
                                     v
+------------------------------------------------------------------------------+
|                            TS-Zé CORE (tsze)                                 |
|        Python puro — 100% testável em CPU, sem Kaggle, sem LLM               |
|                                                                              |
|   [1] Catálogo Semântico       [2] Validador SQL (AST)    [3] Executor DuckDB|
|   (tsze.catalog)               (tsze.sql / SQLGlot)       (tsze.execution)   |
|   - tse_2026.yml + discovery   - Exatamente 1 statement   - Views controladas|
|   - Grão, PKs, joins           - Somente SELECT / WITH    - allowed_dirs +   |
|   - Métricas e governança      - Allowlist de tabelas     - external_access  |
|   - Versão pinada do dataset   - Allowlist de funções       bloqueado fora   |
|                                - Zero DDL/DML/read_*()    - Memória/Timeout  |
|                                - Injeção segura de LIMIT  - Max rows & bytes |
+--------------------------------------+---------------------------------------+
                                       |
                                       v  (SOMENTE LEITURA)
+------------------------------------------------------------------------------+
|                DATASET PARQUET VERSIONADO (FONTE DE VERDADE)                 |
|             daniellmattos/tse-eleicoes-dados-v2  (Release v2.0.0)            |
|             Produzido por: miolodados/tse-eleicoes-dados (CC-BY-SA-4.0)      |
|   ├── gold/   (5 tabelas analíticas sub-100ms — consumo preferencial)        |
|   ├── silver/ (5 tabelas conformadas: fact_urna_event, sessions, dims)       |
|   └── bronze/ (18 tabelas oficiais TSE 1:1 com redação de PII, ex.: BU)      |
+------------------------------------------------------------------------------+
```

### Fronteira Arquitetural (Contrato de Consumidor)

O **TS-Zé é exclusivamente consumidor**. Ele **não** faz ETL, **não** corrige tabelas de negócio e **não** republica dados. A produção e modelagem das 28 tabelas pertencem ao repositório [`miolodados/tse-eleicoes-dados`](https://github.com/miolodados/tse-eleicoes-dados). Lacunas encontradas no esquema são documentadas como *gaps* e encaminhadas ao repositório de dados.

---

## 3. Instalação

### Recomendado (Gemini API + LLM Local + Gráficos, compatível com Colab)

```bash
git clone https://github.com/miolodados/tsze.git
pip install -e "./tsze[all]"
```

### Core mínimo (CPU, sem LLM e sem Kaggle)

```bash
pip install -e .
```

### Desenvolvimento e testes (`pytest`, `ruff`, `mypy`, `nbclient`)

```bash
pip install -e ".[all,dev]"
```

---

## 4. Uso Rápido — 1 Chamada (`iniciar_local`)

### Com Google AI Studio (Gemini API) + Gráficos Interativos

```python
import os
from tsze import iniciar_local

os.environ["GEMINI_API_KEY"] = "SUA_CHAVE_AI_STUDIO"

tsze = iniciar_local(
    model="gemini-3.5-flash-lite",   # ou "gemini-3.1-flash-lite" / "gemini-3.6-flash"
    backend="gemini-api",
    download_full_kaggle=False,      # False: Gold+dims (~50 MB) | True: dataset completo (28 views)
    discover_all_tables=True,
    include_thoughts=True,
    prefer_interactive_charts=True,
    enable_skills=True,
)
tsze.pergunta("Mostre no mapa do Brasil a taxa de abstenção por UF no 2º turno (excluindo ZZ).")
```

### Com LLM Local (Gemma 4 via vLLM em GPU/TPU)

```python
from tsze import iniciar_local

# Ativa logs (TS-Zé, vLLM, HTTPX, LangChain, LangSmith), descobre Gold/Silver/Bronze e sobe o Gemma 4 31B local
tsze = iniciar_local(
    model="gemma-4-31b-it",
    discover_all_tables=True,
    prefer_interactive_charts=True,
    verbose=True,
)
tsze.pergunta("Quem ganhou as eleições presidenciais de 2026 e por qual margem aproximada?")
```

---

## 5. Uso Direto do Core (sem LLM)

```python
from pathlib import Path
from tsze import DuckDBExecutor, SQLPolicy, SQLValidator, load_default_catalog

catalog = load_default_catalog()
policy = SQLPolicy.from_catalog(catalog)
validator = SQLValidator(policy)

with DuckDBExecutor(dataset_root=Path("/caminho/para/tse-eleicoes-dados-v2"), catalog=catalog) as ex:
    validated = validator.validate(
        "SELECT uf, SUM(qt_comparecimento) AS comp "
        "FROM gold_municipality_turn_summary "
        "WHERE turn = 1 GROUP BY uf ORDER BY comp DESC LIMIT 5"
    )
    result = ex.execute(validated)
    print(result.to_markdown())
```

---

## 6. Notebooks & Demos Públicas

| Notebook | Escopo & Destaques |
|---|---|
| [`notebooks/06_tsze_public_test_small.ipynb`](notebooks/06_tsze_public_test_small.ipynb) | **Demo pública gravada (dataset leve Gold+dims, ~50 MB):** 14 perguntas reais exercitando mapa vetorial do Brasil (`brazil_map`), `dumbbell`, `lollipop`, `pareto`, `waterfall`, `treemap`, `line`, `funnel`, `donut`, `heatmap`, `bubble`, `box` e `radar`. |
| [`notebooks/07_tsze_public_test_full.ipynb`](notebooks/07_tsze_public_test_full.ipynb) | **Demo pública gravada (dataset completo, 28 views Gold+Silver+Bronze):** 5 investigações profundas cruzando `fact_urna_event`, `fact_boletim_urna` e Gold (checagem empírica de votos pós-17h, `clock_drift`/troca de urna/modelos de hardware, biometria × voto, porte municipal e perfil operacional por região). |
| [`notebooks/05_tsze_interactive_charts_skills_gemma4.ipynb`](notebooks/05_tsze_interactive_charts_skills_gemma4.ipynb) | Template pronto para rodar **skills sob demanda + gráficos interativos (`ztd-charts` & `brazil_map`)** com **Gemma 4 local** (`prefer_interactive_charts=True`). |
| [`notebooks/04_tsze_local_llm_tpu.ipynb`](notebooks/04_tsze_local_llm_tpu.ipynb) | Execução 100% local (`vLLM` / `llama.cpp`) com **Gemma 4 31B**, pensamentos locais (`include_thoughts=True`), descoberta multi-camada e gráficos empilhados (`stacked_area` / `stacked_bar`). |
| [`notebooks/03_tsze_quick_demo_display.ipynb`](notebooks/03_tsze_quick_demo_display.ipynb) | Demonstração rápida com `tsze.pergunta(...)` (sem `display()`) e interface HTML minimalista inspirada no Open WebUI. |
| [`notebooks/02_live_agent_evaluation_gemini_gemma.ipynb`](notebooks/02_live_agent_evaluation_gemini_gemma.ipynb) | Avaliação ao vivo de 12 perguntas comparando modelos Gemini e Gemma. |
| [`notebooks/01_core_walkthrough_and_benchmark.ipynb`](notebooks/01_core_walkthrough_and_benchmark.ipynb) | Walkthrough didático do core (catálogo, validador AST, executor DuckDB) e benchmark em CPU. |
| [`notebooks/tsze_mvp_kaggle.ipynb`](notebooks/tsze_mvp_kaggle.ipynb) | Notebook de referência ponta a ponta para Kaggle/Colab com outputs gravados. |

---

## 7. Roadmap e Cobertura de Issues

| Fase | Issue | Entregáveis Principais | Status |
|---|---|---|---|
| **Phase 0** | `#1` | Estrutura do pacote `src/tsze/`, `pyproject.toml`, CI, governança das fontes públicas e pinagem do dataset v2.0.0 | Concluída |
| **Phase 1** | `#2` | Catálogo semântico validado (`tsze.catalog`), validador AST SQLGlot (`tsze.sql`) e executor DuckDB restrito (`tsze.execution`) | Concluída |
| **Phase 2** | `#3` | Benchmark independente com 20 perguntas pt-BR (respondíveis, ambíguas, abstenção, adversariais) e runner CPU (`tsze.benchmark`) | Concluída |
| **Phase 3** | `#4` | Contrato LLM agnóstico (`tsze.llm.protocol`), `MockLLMProvider` e `GeminiProvider` isolado com retry e redação de segredos | Concluída |
| **Phase 4** | `#5` | Loop de agente limitado (`TSZeAgent`), ferramentas `get_guidelines` / `get_catalog` / `load_skill` / `run_query` / `make_interactive_chart` / `make_chart`, auto-correção SQL e respostas reproduzíveis | Concluída |
| **Phase 5** | `#7` | Notebooks didáticos e demos públicas gravadas em pt-BR (`01` a `07` + `tsze_mvp_kaggle`) | Concluída |
| **Roadmap** | `#8` | Plano completo do MVP e documentação didática com diagramas ASCII | Concluída |

---

## 8. Documentação Didática

- [docs/architecture.md](docs/architecture.md) — Arquitetura detalhada e diagramas ASCII de cada componente.
- [docs/langgraph_langchain_langsmith_guide.md](docs/langgraph_langchain_langsmith_guide.md) — Guia didático sobre o que acontece dentro de LangChain, LangGraph e LangSmith no `TS-Zé`.
- [docs/data_governance.md](docs/data_governance.md) — Inventário das tabelas, chaves, atribuição TSE, `redistribution_allowed: true` e contrato de consumo.
- [docs/llm_privacy_and_cost.md](docs/llm_privacy_and_cost.md) — Privacidade, cotas do Gemini Free Tier e minimização de dados.
- [docs/benchmark_report.md](docs/benchmark_report.md) — Relatório reproduzível do benchmark independente sobre os dados reais de 2026.

---

## 9. Licença

Código-fonte sob licença **MIT** ([LICENSE](LICENSE)). Dados públicos do TSE consumidos sob atribuição oficial e licença **`CC-BY-SA-4.0`** do dataset `daniellmattos/tse-eleicoes-dados-v2`.
