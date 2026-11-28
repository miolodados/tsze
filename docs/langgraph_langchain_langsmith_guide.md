# Guia Didático: Como LangChain, LangGraph e LangSmith Trabalham Dentro do TS-Zé

Este guia explica, sem jargão obscuro e com diagramas ASCII, exatamente **o que acontece por dentro** das bibliotecas open source usadas no `TS-Zé` (`langchain`, `langchain-google-genai`, `langgraph` e `langsmith`) e por que o **núcleo analítico (`tsze.catalog`, `tsze.sql`, `tsze.execution`, `tsze.benchmark`) permanece 100% livre delas**.

---

## 1. Visão Geral: Separação Entre Núcleo e Orquestração

```text
+-----------------------------------------------------------------------------+
|  CAMADA DE ORQUESTRAÇÃO & IA (LangChain + LangGraph + LangSmith)            |
|  - `tsze.agent.graph` : máquina de estados `agent_node <-> tools_node`      |
|  - `tsze.agent.tools` : 3 `@tool` declaradas em LangChain                   |
|  - `tsze.llm.chat_model`: `ChatGoogleGenerativeAI` (Gemini Flash / Gemma 4) |
|  - `tsze.agent.tracing` : `@traceable` opt-in para auditoria de execuções   |
+--------------------------------------+--------------------------------------+
                                       |  (ÚNICA ponte: ToolRouter + run_query)
                                       v
+-----------------------------------------------------------------------------+
|  NÚCLEO DETERMINÍSTICO DO TS-ZÉ (Python Puro + SQLGlot + DuckDB — zero IA!) |
|  - Valida AST SQL (`SELECT`/`WITH` único, tabelas permitidas, funções)      |
|  - Executa em sandbox DuckDB `:memory:` somente leitura                     |
|  - Retorna o `executed_sql` LITERAL para auditoria                          |
+-----------------------------------------------------------------------------+
```

Por que separar assim?
- Se um modelo gerar SQL inválido ou perigoso (`DROP`, `read_csv`), **o núcleo do TS-Zé barra antes do DuckDB**, independentemente do framework de orquestração.
- Todos os testes do núcleo e o benchmark de 20 casos rodam em **CPU pura em < 3s**, sem IA nem chaves de API.

---

## 2. O Que a Biblioteca **LangChain** Faz Por Dentro (`tsze.llm.chat_model` e `tsze.agent.tools`)

No `TS-Zé`, usamos apenas duas peças enxutas e bem definidas do **LangChain**:

### A. Mensagens Padronizadas e `ChatGoogleGenerativeAI`
Em vez de manter adaptadores manuais complexos de JSON REST por provedor, o `ChatGoogleGenerativeAI` faz 4 tarefas automaticamente:

```text
Mensagens Python (SystemMessage, HumanMessage, AIMessage, ToolMessage)
        |
        v  (dentro do `langchain-google-genai`)
1. Traduz para `contents` + `systemInstruction` da API Google Gemini/Gemma v1beta
2. Converte ferramentas `@tool` em `functionDeclarations` (JSON Schema)
3. Preserva `thoughtSignature` nos modelos com raciocínio (Gemini 2.5+/Flash e Gemma 4)
4. Devolve `AIMessage` tipado com `.tool_calls` e `.usage_metadata` (tokens)
```

> **Cuidado com Thinking Models (Gemma 4 e Gemini Flash):** Modelos modernos podem devolver blocos de raciocínio interno (`{"type": "thinking", ...}` ou `thought=True`). Nossa função auxiliar `extract_visible_text()` descarta esses blocos internos para exibir somente a resposta final limpa ao usuário.

### B. Ferramentas Tipadas (`@tool`)
Ao decorar `get_guidelines()`, `get_catalog(table_name)` e `run_query(sql)` com `@tool`, o LangChain inspeciona automaticamente os tipos e docstrings Python para informar ao modelo exatamente quais argumentos JSON são válidos — enquanto a execução real continua 100% delegada ao `ToolRouter`.

---

## 3. O Que a Biblioteca **LangGraph** Faz Por Dentro (`tsze.agent.graph`)

Um loop `while` manual tende a misturar controle de histórico, saída antecipada e tratamento de erros. Com **LangGraph**, todo o comportamento vira um **grafo explícito, visualizável e auditável**:

```text
                      +-------------+
                      |  __start__  |
                      +------+------+
                             |
                             v
                  +---------------------+
                  |     agent_node      |<-------------------+
                  | 1. Verifica limites |                    |
                  |    (iter, tempo,    |                    |
                  |     tokens)         |                    |
                  | 2. Chama ChatModel  |                    |
                  +----------+----------+                    |
                             |                               |
            [route_after_agent: tem `tool_calls`?]           |
                   /                   \\                    |
                SIM                    NÃO                   |
                 /                       \\                  |
                v                         v                  |
      +------------------+           +---------+             |
      |    tools_node    |           | __end__ |             |
      | 1. Checa teto de |           +---------+             |
      |    chamadas e    |                ^                  |
      |    loops         |                |                  |
      | 2. Roda AST +    |                | [stop_status?]   |
      |    DuckDB RO     |                |                  |
      +--------+---------+                |                  |
               |                          |                  |
               +---[route_after_tools]----+------------------+
```

Em cada passo (*superstep*), o **LangGraph**:
1. Mantém o objeto de estado `TSZeGraphState` (`messages`, `iterations`, `tool_calls_used`, `sql_failures`, `blocked_hits`, `total_tokens`, `seen_signatures`, `stop_status`).
2. Usa o reducer `Annotated[list[BaseMessage], add_messages]` para anexar `AIMessage` e `ToolMessage` em ordem estrita sem perda de contexto.
3. Executa as **arestas condicionais** (`route_after_agent`, `route_after_tools`) para repetir ciclos em perguntas difíceis (ex.: `get_catalog` -> SQL 1 -> SQL 2 de verificação -> conclusão) ou interromper com `BLOCKED` / `ABSTAINED` se um limite for atingido.

---

## 4. O Que a Biblioteca **LangSmith** Faz Por Dentro (`tsze.agent.tracing`)

Ao decorar `TSZeAgent.ask` e as ferramentas com `@traceable`, o **LangSmith** monta automaticamente uma árvore hierárquica de spans (latência, entrada, saída e contagem de tokens por nó do grafo):

```text
tsze.agent.ask("Compare os modelos de urna UE2020 e UE2022...")  [chain]
  ├── agent_node (iteração 1) -> ChatGoogleGenerativeAI          [llm]
  ├── tools_node -> tsze.tool.get_catalog                        [tool]
  ├── agent_node (iteração 2) -> ChatGoogleGenerativeAI          [llm]
  ├── tools_node -> tsze.duckdb.run_query (SQL #1)               [tool]
  ├── agent_node (iteração 3) -> ChatGoogleGenerativeAI          [llm]
  ├── tools_node -> tsze.duckdb.run_query (SQL #2 verificação)   [tool]
  └── agent_node (iteração 4) -> síntese final em pt-BR          [llm]
```

**Política de Privacidade:**
- Por padrão, `LANGSMITH_TRACING` é falso (**desligado**). Nada sai da sua máquina sem você configurar `LANGSMITH_TRACING=true` e `LANGSMITH_API_KEY`.
- Chaves da Gemini API (`AQ.*`, `AIza*`) e tokens nunca entram nos atributos dos spans.
