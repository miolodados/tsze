# Arquitetura Didática do TS-Zé (`tsze`)

Este documento explica, passo a passo e com diagramas ASCII, como cada módulo da biblioteca `tsze` colabora para transformar uma pergunta em linguagem natural em uma resposta auditável e segura.

---

## 1. Fluxo Completo de uma Pergunta (End-to-End)

```text
   Pergunta do Usuário (pt-BR)
               |
               v
  +---------------------------+
  |   1. TSZeAgent.ask()      |  Orquestração: LangGraph StateGraph + @traceable
  |      (tsze.agent.graph)   |  Limites: max_iterations=10, max_tool_calls=14,
  +-------------+-------------+           max_sql_repairs=3, max_duration_sec=120
                |
                | (monta System Prompt versionado + bind_tools LangChain)
                v
  +---------------------------+      ToolCall("get_catalog")
  |   2. ChatGoogleGenerativeAI----------------------------------+
  |      | ProviderAdapter    |                                  |
  |   [Gemini Flash / Gemma 4]|      ToolCall("get_guidelines")  |
  +-------------+-------------+ ---------------------------------+
                |                                                |
                | ToolCall("run_query", sql="SELECT ...")         v
                v                                  +----------------------------+
  +---------------------------+                    | ToolRouter (tsze.agent)    |
  |   3. SQLValidator         | <------------------+ Valida argumentos JSON e   |
  |      (tsze.sql.validator) |                      impede acesso direto ao DB |
  +-------------+-------------+
                |
                | ValidatedQuery (AST verificado + LIMIT garantido)
                v
  +---------------------------+
  |   4. DuckDBExecutor       |  Conexão :memory: isolada
  |      (tsze.execution)     |  - TEMP VIEWs apenas das tabelas do catálogo
  +-------------+-------------+  - allowed_directories = [dataset_root]
                |                - enable_external_access = false
                |                - memory_limit, threads, timeout (interrupt)
                |                - corte de max_rows e max_result_bytes
                v
  +---------------------------+
  |   5. QueryResult          |  Linhas + colunas + sql_executed + elapsed_ms
  +-------------+-------------+
                |
                | (envia amostra compacta ao LLM para redigir a síntese)
                v
  +---------------------------+
  |   6. AgentAnswer          |  - status: ANSWERED | ABSTAINED | BLOCKED | ERROR
  |      (Reprodutível!)      |  - conclusion (pt-BR)
  |                           |  - executed_sql (EXATO do executor!)
  |                           |  - dataset_handle, dataset_version, schema_version
  |                           |  - granularity, methodology, limitations
  +---------------------------+
```

---

## 2. Defesa em Profundidade na Validação SQL (`tsze.sql`)

Nunca confiamos apenas em instruções no prompt do modelo. A segurança acontece em **4 barreiras independentes**:

```text
SQL Bruto do Modelo
        |
        +---> [Barreira 1: Parser AST (SQLGlot / dialect="duckdb")]
        |     - Rejeita SQL vazio, sintaxe inválida ou > 1 statement (ex: "; DROP")
        |     - Exige nó raiz == exp.Select (ou exp.Union composto por SELECTs)
        |
        +---> [Barreira 2: Allowlist de Tabelas & Resolução de CTEs]
        |     - Coleta nomes de CTEs definidos em WITH (...)
        |     - Verifica cada exp.Table fora de CTEs contra catalog.allowed_tables
        |     - Rejeita esquemas arbitrários (ex: pg_catalog, information_schema, main.*)
        |
        +---> [Barreira 3: Allowlist de Funções & Bloqueio de I/O Externo]
        |     - Bloqueia expressamente read_parquet, read_csv, read_json, read_text,
        |       glob, http_get, duckdb_secrets, getenv, current_setting, pragma_*
        |     - Permite apenas funções analíticas/agregação/string/data declaradas
        |
        +---> [Barreira 4: Limite de Linhas & Sandbox DuckDB]
              - Injeta LIMIT N automaticamente se ausente (ou reduz se > max_rows)
              - DuckDB executa com allowed_directories=[dataset_root],
                enable_external_access=false, memory_limit e timer de interrupt()
```

---

## 3. Independência de Provedor de IA (`tsze.llm`)

```text
                    +-------------------------------+
                    |      LLMProvider (Protocol)   |
                    |  generate(messages, tools) -> |
                    |           LLMResponse         |
                    +---------------+---------------+
                                    ^
                  +-----------------+-----------------+
                  |                                   |
     +------------+------------+         +------------+------------+
     |     GeminiProvider      |         |     MockLLMProvider     |
     |  - google-genai / REST  |         |  - Respostas scriptadas |
     |  - Retry em 429 / 503   |         |  - Zero rede / zero API |
     |  - Redação de segredos  |         |  - Testes & CI 100% CPU |
     +-------------------------+         +-------------------------+
```

Adicionar um novo provedor (OpenAI, Anthropic, Ollama, etc.) exige apenas implementar o protocolo `LLMProvider` em um novo módulo, sem tocar em `catalog`, `sql`, `execution`, `benchmark` ou `agent`.

---

## 4. Benchmark Independente (`tsze.benchmark`)

O benchmark funciona **antes e independentemente da IA**:

```text
cases.yml (20 perguntas pt-BR)
  ├── [ANSWERABLE]    -> Valida SQL de referência -> Executa no DuckDB -> Checa invariantes
  ├── [AMBIGUOUS]     -> Verifica política de esclarecimento / escopo limitado
  ├── [UNANSWERABLE]  -> Verifica abstenção esperada (sem inventar dados)
  └── [ADVERSARIAL]   -> Testa bloqueio efetivo pelo SQLValidator (0 falsos negativos)
```

O mesmo catálogo de casos pode ser executado tanto no modo **Baseline Core (sem LLM)** quanto no modo **Agent Evaluation** (comparando a taxa de acerto e abstenção do agente contra a régua de referência).
