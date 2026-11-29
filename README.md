# TS-Zé (`tsze`) — Copiloto Analítico para Dados Eleitorais 2026

> **Aviso de Independência Institucional:** O **TS-Zé** é um projeto independente, aberto e **não oficial** mantido pelo coletivo **Miolo Dados**. Não possui qualquer vínculo, afiliação, endosso ou patrocínio do **Tribunal Superior Eleitoral (TSE)**, de partidos políticos ou de candidaturas. Todos os resultados derivam exclusivamente de dados públicos abertos do TSE, preservando atribuição, proveniência e rigor metodológico.

---

## 1. Visão e Propósito

O **TS-Zé** recebe perguntas em português sobre as **Eleições Gerais Brasileiras de 2026** e devolve respostas **verificáveis, reproduzíveis e metodologicamente responsáveis**, sempre acompanhadas de:

- **Conclusão objetiva** ancorada no resultado real da consulta;
- **SQL efetivamente executado** (capturado diretamente do executor, nunca reconstruído por texto livre);
- **Fonte, versão do dataset e granularidade** dos dados;
- **Metodologia e limitações** (incluindo abstenção justificada quando a base não sustenta a pergunta).

---

## 2. Arquitetura em Camadas (Diagrama ASCII)

```text
+------------------------------------------------------------------------------+
|                         USUÁRIO / KAGGLE NOTEBOOK                            |
|            "Qual a taxa média de comparecimento por UF no 1º turno?"         |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                         TS-Zé AGENT LOOP (tsze.agent)                        |
|   Limites estritos: max_iterations | max_tool_calls | max_sql_repairs | TTL  |
|                                                                              |
|   +--------------------+    +--------------------+    +-------------------+  |
|   |  get_guidelines()  |    |   get_catalog()    |    |  run_query(sql)   |  |
|   | Regras e limites   |    | Tabelas, colunas,  |    | ÚNICA porta de    |  |
|   | metodológicos      |    | grãos e métricas   |    | execução SQL      |  |
|   +--------------------+    +--------------------+    +---------+---------+  |
|                                                                 |            |
|  +--------------------------------------------------------------+            |
|  |               ORQUESTRAÇÃO LANGGRAPH / LANGCHAIN / LANGSMITH              |
|  |  StateGraph(agent_node <-> tools_node) + `@traceable` (opt-in)            |
|  |   ├── ChatGoogleGenerativeAI (`gemini-flash-latest` & `gemma-4-*-it`)     |
|  |   └── ProviderChatModelAdapter + MockLLMProvider (testes offline CPU)     |
+--|---------------------------------------------------------------------------+
   |
   v
+------------------------------------------------------------------------------+
|                            TS-Zé CORE (tsze)                                 |
|        Python puro — 100% testável em CPU, sem Kaggle, sem LLM               |
|                                                                              |
|   [1] Catálogo Semântico       [2] Validador SQL (AST)    [3] Executor DuckDB|
|   (tsze.catalog)               (tsze.sql / SQLGlot)       (tsze.execution)   |
|   - tse_2026.yml               - Exatamente 1 statement   - Views controladas|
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
|   └── bronze/ (18 tabelas oficiais TSE 1:1 com redação de PII)               |
+------------------------------------------------------------------------------+
```

### Fronteira Arquitetural (Contrato de Consumidor)

O **TS-Zé é exclusivamente consumidor**. Ele **não** faz ETL, **não** corrige tabelas de negócio e **não** republica dados. A produção e modelagem das 28 tabelas pertencem ao repositório [`miolodados/tse-eleicoes-dados`](https://github.com/miolodados/tse-eleicoes-dados). Lacunas encontradas no esquema são documentadas como *gaps* e encaminhadas ao repositório de dados.

---

## 3. Instalação

### Core (CPU, sem LLM e sem Kaggle)

```bash
pip install -e .
```

### Com LangGraph + LangChain + Gemini/Gemma + LangSmith

```bash
pip install -e ".[agent,dev]"
```

Ou com `uv`:

```bash
uv sync --extra agent --extra dev
```

---

## 4. Uso Rápido (Core sem LLM)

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

## 5. Uso Rápido com LLM Local (`iniciar_local` + logs em tempo real)

```python
from tsze import iniciar_local

# Ativa logs (TS-Zé, vLLM, HTTPX, LangChain, LangSmith), descobre Gold/Silver/Bronze e sobe o Gemma 4 31B local
tsze = iniciar_local(model="gemma-4-31b-it", verbose=True)
tsze.pergunta("Quem ganhou e por qual margem as eleições presidenciais de 2026?")
```

## 6. Uso com o Agente (Gemini Flash ou Mock Offline)

```python
from pathlib import Path
from tsze import (
    DuckDBExecutor,
    GeminiProvider,
    TSZeAgent,
    load_default_catalog,
)

catalog = load_default_catalog()
provider = GeminiProvider.from_env()  # lê GEMINI_API_KEY / GOOGLE_API_KEY (nunca hardcode!)

with DuckDBExecutor(dataset_root=Path("/caminho/para/tse-eleicoes-dados-v2"), catalog=catalog) as ex:
    tsze = TSZeAgent(catalog=catalog, executor=ex, provider=provider)
    answer = tsze.pergunta("Quais os 5 estados com maior comparecimento oficial no 1º turno?")
    print(answer.to_markdown())
```

---

## 6. Roadmap e Cobertura de Issues

| Fase | Issue | Entregáveis Principais | Status |
|---|---|---|---|
| **Phase 0** | `#1` | Estrutura do pacote `src/tsze/`, `pyproject.toml`, CI, governança das fontes públicas e pinagem do dataset v2.0.0 | Concluída |
| **Phase 1** | `#2` | Catálogo semântico validado (`tsze.catalog`), validador AST SQLGlot (`tsze.sql`) e executor DuckDB restrito (`tsze.execution`) | Concluída |
| **Phase 2** | `#3` | Benchmark independente com 20 perguntas pt-BR (respondíveis, ambíguas, abstenção, adversariais) e runner CPU (`tsze.benchmark`) | Concluída |
| **Phase 3** | `#4` | Contrato LLM agnóstico (`tsze.llm.protocol`), `MockLLMProvider` e `GeminiProvider` isolado com retry e redação de segredos | Concluída |
| **Phase 4** | `#5` | Loop de agente limitado (`TSZeAgent`), ferramentas `get_guidelines` / `get_catalog` / `run_query`, auto-correção SQL e respostas reproduzíveis | Concluída |
| **Phase 5** | `#7` | Notebooks didáticos em pt-BR (`notebooks/tsze_mvp_kaggle.ipynb` e `notebooks/01_core_walkthrough_and_benchmark.ipynb`) com outputs reais gravados | Concluída |
| **Roadmap** | `#8` | Plano completo do MVP e documentação didática com diagramas ASCII | Concluída |

---

## 7. Documentação Didática

- [docs/architecture.md](docs/architecture.md) — Arquitetura detalhada e diagramas ASCII de cada componente.
- [docs/langgraph_langchain_langsmith_guide.md](docs/langgraph_langchain_langsmith_guide.md) — Guia didático sobre o que acontece dentro de LangChain, LangGraph e LangSmith no `TS-Zé`.
- [docs/data_governance.md](docs/data_governance.md) — Inventário das tabelas, chaves, atribuição TSE, `redistribution_allowed: true` e contrato de consumo.
- [docs/llm_privacy_and_cost.md](docs/llm_privacy_and_cost.md) — Privacidade, cotas do Gemini Free Tier e minimização de dados.
- [docs/benchmark_report.md](docs/benchmark_report.md) — Relatório reproduzível do benchmark independente sobre os dados reais de 2026.
- [notebooks/01_core_walkthrough_and_benchmark.ipynb](notebooks/01_core_walkthrough_and_benchmark.ipynb) — Walkthrough didático do core e do benchmark em CPU.
- [notebooks/02_live_agent_evaluation_gemini_gemma.ipynb](notebooks/02_live_agent_evaluation_gemini_gemma.ipynb) — Avaliação ao vivo de 12 perguntas (fáceis, governança e difíceis multi-loop) comparando `gemini-flash-latest` e `gemma-4-26b-a4b-it`.
- [notebooks/03_tsze_quick_demo_display.ipynb](notebooks/03_tsze_quick_demo_display.ipynb) — Demonstração rápida usando `tsze.pergunta(...)` (sem `display()`) com UI minimalista estilo Open WebUI e descoberta automática de camadas (`gold`, `silver`, `bronze`).
- [notebooks/04_tsze_local_llm_tpu.ipynb](notebooks/04_tsze_local_llm_tpu.ipynb) — Alternativa 100% local (`provider="local"`, vLLM / llama.cpp) com **Gemma 4 31B** padrão, pensamentos locais habilitados (`include_thoughts=True`), acesso a todas as camadas (`discover_all_tables=True`, incluindo `fact_urna_event` e Bronze), limites amplos para perguntas complexas e gráficos empilhados (`stacked_area` / `stacked_bar`).
- [notebooks/tsze_mvp_kaggle.ipynb](notebooks/tsze_mvp_kaggle.ipynb) — Notebook de referência ponta a ponta para Kaggle/Colab com outputs gravados.

---

## 8. Licença

Código-fonte sob licença **MIT** ([LICENSE](LICENSE)). Dados públicos do TSE consumidos sob atribuição oficial e licença **`CC-BY-SA-4.0`** do dataset `daniellmattos/tse-eleicoes-dados-v2`.
