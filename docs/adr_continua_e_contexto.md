# ADR / Documento de Arquitetura — `tsze.continua(...)` e Compactação Segura de Contexto

- **Projeto:** `miolodados/tsze` (TS-Zé)
- **Status:** Implementada
- **Escopo:** `TSZeAgent`, `ToolRouter`, `graph.py`, `Catalog.to_compact_summary()`
- **Base empírica:** Medições extraídas de `notebooks/06_tsze_public_test_small.ipynb` e `notebooks/07_tsze_public_test_full.ipynb` na branch `main`

---

## 1. Contexto e Diagnóstico Quantitativo

Hoje cada chamada `tsze.pergunta(...)` inicia um `ToolRouter` e um `TSZeGraphState` zerados. Isso garante reprodutibilidade total por célula, mas impõe duas limitações práticas em sessões exploratórias reais no Colab/Jupyter:

1. **Ausência de continuidade conversacional:** para aprofundar uma descoberta (*"agora filtra só o Nordeste"*, *"troca esse gráfico para lollipop"*, *"compara com o 1º turno"*), o usuário precisa reescrever todo o contexto e o agente precisa reexecutar consultas pesadas na Silver/Bronze.
2. **Crescimento acelerado da janela de contexto:** auditoria nos logs reais dos dois notebooks públicos da `main` revelou onde estão concentrados os tokens:

| Notebook | Views | Perguntas | Média / pergunta | Pico | Total |
|---|---:|---:|---:|---:|---:|
| `06_tsze_public_test_small.ipynb` | 8 (Gold+dims) | 15 | **34.599 tokens** | 65.294 | **518.998 tokens** |
| `07_tsze_public_test_full.ipynb` | 28 (full dataset) | 6 | **162.792 tokens** | **291.769** (Cell 12) | **976.754 tokens** |

### Os 3 principais geradores de inflação de contexto (medidos)
1. **`get_catalog()` sem filtro no full dataset (`21.825 chars` ≈ +6.800 tokens):** salta o prompt de `2.500` para `9.330` tokens já na `iter 2` e é reenviado intacto em todas as iterações seguintes. Na Célula 12 do `nb07` (16 tool calls), apenas o reenvio repetido do `get_catalog()` consumiu **~109.000 tokens** (~37% do total da pergunta).
2. **`load_skill("ztd-charts")` (`9.604 chars` ≈ +2.750 tokens):** carregada em praticamente todas as perguntas com `prefer_interactive_charts=True` e reenviada integralmente mesmo após o gráfico já ter sido gerado.
3. **Payloads `rows` grandes e erros antigos já resolvidos:** consultas de 28–35 linhas JSON e tentativas falhas (`CHART_ERROR`, `SYNTAX_ERROR`, `row_count=0`) permanecem no histórico até o fim da execução.

---

## 2. Objetivos e Não-Objetivos

### Objetivos
- Expor `tsze.continua(question)` (e alias `continue_conversation`) permitindo perguntas encadeadas que herdam o contexto factual e os `query_id`s já materializados no DuckDB.
- Manter `tsze.pergunta(question)` **100% stateless e retrocompatível** (cada nova `pergunta()` inicia uma sessão limpa e atualiza o cache local para eventuais `continua()`).
- Reduzir em **50%–70%** o consumo de tokens em perguntas complexas no full dataset **sem jamais perder evidência numérica** necessária para a síntese final.
- Manter todas as garantias de governança do TS-Zé: Zero PII, SQL read-only via AST SQLGlot, proveniência explícita e nenhuma dependência externa nova.

### Não-Objetivos
- Persistência em banco de dados externo (Postgres/Redis) ou multi-usuário concorrente — o cache é **local em memória** no objeto `TSZeAgent`.
- Sumarização via chamada extra de LLM (custa latência, tokens e pode distorcer números) — toda compactação será **100% determinística em Python**.

---

## 3. Arquitetura da Feature `tsze.continua(...)`

### 3.1 Contrato Público

```python
# 1. Inicia uma nova análise (stateless; salva snapshot ao final)
ans1 = tsze.pergunta("Mostre no mapa do Brasil a taxa de abstenção por UF no 2º turno.")

# 2. Continua a partir do contexto da última resposta + query_ids já calculados
ans2 = tsze.continua("Agora mostra só o Nordeste em um gráfico lollipop.")

# 3. Pode encadear quantos passos quiser (janela controlada de turnos)
ans3 = tsze.continua("Resume os 3 maiores destaques em 2 frases para slide.")

# 4. Limpa manualmente o cache de sessão (opcional; nova `pergunta()` também reseta)
tsze.reset()
```

Se `tsze.continua(...)` for chamado antes de qualquer `tsze.pergunta(...)` (ou logo após `tsze.reset()`), ele se comporta graciosamente como `tsze.pergunta(...)` (sem lançar exceção).

### 3.2 Estrutura de Dados do Cache Local (`SessionCache`)

```python
@dataclass(frozen=True, slots=True)
class TurnSnapshot:
    question: str
    conclusion: str
    status: AnswerStatus
    executed_sqls: tuple[str, ...]
    query_summaries: tuple[str, ...]   # ex.: "query_id=1: uf, taxa_abstencao_pct (27 linhas)"

@dataclass
class SessionCache:
    turns: list[TurnSnapshot] = field(default_factory=list)
    query_results: dict[int, QueryResult] = field(default_factory=dict)
    loaded_skills: list[str] = field(default_factory=list)
    max_turns: int = 5
    max_cached_queries: int = 12
```

### 3.3 Ciclo de Vida do Estado

```text
tsze.pergunta(Q1)
  ├── Limpa self._session
  ├── Cria ToolRouter novo (query_results={})
  ├── Executa LangGraph StateGraph
  └── Salva TurnSnapshot(Q1) + query_results + loaded_skills em self._session

tsze.continua(Q2)
  ├── Cria ToolRouter pré-populado com self._session.query_results (query_ids preservados!)
  ├── Monta mensagens iniciais compactas:
  │     [0] SystemMessage (prompt do sistema)
  │     [1] SystemMessage / bloco de memória factual dos últimos turnos (Q1 + conclusão + índice de query_ids)
  │     [2] HumanMessage(Q2)
  ├── Executa LangGraph StateGraph (novos run_query continuam a numeração: query_id = max + 1)
  └── Anexa TurnSnapshot(Q2) em self._session (aplicando janela max_turns=5 e max_cached_queries=12)
```

### 3.4 Benefício Chave: Reaproveitamento de `query_id` entre Turnos
Como `ToolRouter` herda `query_results` com os mesmos `query_id`s, pedidos como *"troca esse gráfico para lollipop"* ou *"destaca a Bahia no mesmo mapa"* podem chamar `make_interactive_chart(query_id=1, ...)` diretamente em **~1s**, sem reexecutar nenhuma SQL na Silver/Bronze.

---

## 4. Arquitetura de Otimização e Compactação Segura de Contexto

A auditoria do `nb07` (especialmente a Célula 12, com 9 SQLs distintas combinadas na conclusão) demonstrou que **compactar por idade cega ("manter só as últimas 2 tool calls") é perigoso**: consultas pequenas de 2–5 linhas (como `has_clock_drift` ou `corresp_urna_swapped`) são baratas (~100 tokens) e essenciais até a última iteração.

Por isso, a estratégia proposta combina **3 camadas complementares orientadas por tipo e tamanho**:

### Camada 1 — Enxugamento na Origem (`Catalog.to_compact_summary`)
- **Problema atual:** `get_catalog()` sem `table_name` lista até 12 colunas (Gold) e 8 colunas (Silver/Bronze) de todas as 28 tabelas → `21.825 chars` (~6.800 tokens).
- **Mudança:** no resumo geral (`table_name=None`), exibir apenas `nome [CAMADA] | grão | descrição curta` + lista de `metrics` oficiais (sem listar colunas de cada tabela — forçando o progressive disclosure via `get_catalog(table_name=...)`).
- **Ganho imediato:** `21.825 chars` → **`~3.500 chars`** (~1.100 tokens), corte de **~83%** já na `iter 2` sem nenhuma perda de informação.

### Camada 2 — Compactação Determinística Intra-Pergunta (no `agent_node`)
Executada em Python puro sobre uma cópia da lista de mensagens antes de cada `bound_model.invoke(...)` (**sem mutar o trace auditável**), guiada por **tipo e tamanho**:

| Tipo de `ToolMessage` | Quando compactar | O que é preservado |
|---|---|---|
| **`run_query` pequeno** (`<= 10 linhas` ou `<= 1.500 chars`) | **NUNCA** dentro da mesma pergunta | 100% intacto (garante todos os números exatos na conclusão) |
| **`run_query` grande** (`> 10 linhas` e `> 2.000 chars`) | Quando houver 2+ iterações posteriores | `query_id`, `executed_sql`, `columns`, `row_count` + **top 3 e bottom 2 linhas** + nota de que 100% das linhas seguem em `query_id=N` |
| **Erros já resolvidos** (`ok: false` ou `row_count: 0`) | Assim que uma chamada posterior da mesma tool retornar `ok: true` | 1 linha: `{"ok": false, "compacted": true, "note": "Erro anterior já superado."}` |
| **`get_catalog(table_name=...)` antigo** | Quando o contexto ultrapassar limiar (`> 16k tokens`) e a tabela já tiver sido consultada com sucesso em `run_query` | `"[compactado] Esquema de <tabela> já utilizado em query_id=N."` |
| **`load_skill(...)` antigo** | Quando o contexto ultrapassar limiar (`> 18k tokens`) **e** já houver `make_interactive_chart` bem-sucedido posterior | `"[compactado] Skill <nome> já aplicada."` |

### Camada 3 — Compactação Inter-Perguntas (na fronteira do `tsze.continua(...)`)
Entre um turno e o seguinte, em vez de carregar 10–20 `ToolMessage`s brutas, o histórico anterior é condensado em um único bloco estruturado (~400–800 tokens por turno):
- Pergunta original do usuário;
- Conclusão verificada entregue pelo agente (que já consolida os números auditados);
- Tabela curta dos `query_id`s ainda residentes em memória (`query_id`, colunas, `row_count`, SQL resumida).

---

## 5. Análise de Trade-offs e Alternativas Consideradas

| Decisão | Opção Escolhida | Alternativa Descartada | Trade-off Principal |
|---|---|---|---|
| **Gatilho de compactação** | **Automática determinística** no `agent_node` (middleware) | Tool explícita `compact_context` chamada pelo LLM | **Prós:** zero turnos extras, zero custo de decisão, funciona igual em modelos menores (`flash-lite`, Gemma local). **Contra:** menos "didática" no trace de tools (mitigável logando `[compactação] -X chars` no logger `tsze.agent.graph`). |
| **Critério de corte de `run_query`** | **Tipo + tamanho** (nunca corta tabelas `<= 10 linhas`; grandes mantêm top 3 + bottom 2) | Idade cega ("manter só as últimas 2 tool calls") | **Prós:** zero risco de perder números de consultas auxiliares em perguntas multi-etapa (como `nb07` Cell 12). **Contra:** economia ligeiramente menor em perguntas com 10+ tabelas minúsculas (irrelevante na prática: 10×100 = 1k tokens). |
| **Memória de sessão** | `SessionCache` leve em memória no `TSZeAgent` + `tsze.continua()` | `MemorySaver` / `thread_id` nativo do LangGraph | **Prós:** mantém `tsze.pergunta()` 100% stateless para notebooks didáticos; compartilha `router.query_results` (objetos `QueryResult` que não são serializáveis em `messages`); ~50 linhas sem acoplamento. **Contra:** não persiste se o kernel do Colab reiniciar (aceitável para o escopo de notebook). |
| **Resumo entre turnos** | Determinístico (usa a própria conclusão já validada + índice de `query_id`s) | Chamada extra ao LLM para sumarizar histórico | **Prós:** zero custo extra, zero latência adicional e **zero risco de re-alucinar números** durante a sumarização. **Contra:** se o usuário perguntar por uma linha intermediária de uma tabela de 27 UFs não citada na conclusão, o modelo precisará rodar um `run_query` filtrado (rápido na Gold). |
| **Interface de continuidade** | Método explícito `tsze.continua(...)` separado de `tsze.pergunta(...)` | Tornar `tsze.pergunta(...)` stateful por padrão | **Prós:** não quebra nenhum notebook existente (`01` a `07`) onde cada célula é independente; torna explícito para o leitor quando há dependência de contexto. **Contra:** exige lembrar de chamar `.continua()` em vez de `.pergunta()`. |

---

## 6. Riscos, Mitigações e Invariantes

1. **Risco: Alucinação de linha oculta em `tsze.continua(...)` quando o usuário pede detalhe de um estado não citado na conclusão anterior.**
   - *Mitigação:* o bloco de memória informa explicitamente quais `query_id`s existem e instrui o modelo a executar um `run_query` rápido caso precise de valores individuais não listados na conclusão anterior.
2. **Risco: Consumo excessivo de RAM em `SessionCache.query_results` após muitas chamadas `continua()`.**
   - *Mitigação:* política FIFO com `max_cached_queries = 12` (cada `QueryResult` já é limitado por `max_result_bytes`, mantendo o teto de memória baixo mesmo em sessões longas).
3. **Risco: Contaminação de estado entre perguntas independentes.**
   - *Mitigação:* `tsze.pergunta(...)` **sempre** limpa `self._session` antes de rodar; somente `tsze.continua(...)` reutiliza o cache.
4. **Risco: Quebra de auditoria/reprodutibilidade no `AgentAnswer`.**
   - *Mitigação:* `AgentAnswer` continua registrando todas as SQLs executadas naquele turno e adiciona metadado opcional `continued_from_turn: int` para deixar claro no rodapé técnico que a resposta usou contexto da pergunta anterior.

---

## 7. Plano de Implementação e Impacto Estimado

| Arquivo | Mudança planejada | Complexidade |
|---|---|---|
| `src/tsze/catalog/models.py` | Enxugar `to_compact_summary()` (nome + camada + grão + descrição + métricas, sem dump de colunas de todas as 28 tabelas) | Baixa (~15 linhas) |
| `src/tsze/agent/compaction.py` *(novo)* | Função pura `compact_messages_for_llm(messages, ...)` + `build_continuation_context(session)` | Baixa (~90 linhas) |
| `src/tsze/agent/graph.py` | Chamar `compact_messages_for_llm` antes de `bound_model.invoke(...)` com log de economia de caracteres | Baixa (~10 linhas) |
| `src/tsze/agent/tools.py` | Permitir inicializar `ToolRouter(..., initial_query_results=..., initial_loaded_skills=...)` | Baixa (~15 linhas) |
| `src/tsze/agent/loop.py` | Adicionar `SessionCache`, `tsze.continua(...)`, `tsze.reset()` e `AgentConfig(auto_compact_context=True)` | Média (~60 linhas) |
| `tests/test_session_and_compaction.py` *(novo)* | Testes cobrindo: `continua()` herdando `query_id` sem re-rodar SQL, `pergunta()` resetando sessão, preservação integral de `run_query` pequeno, corte top3+bottom2 em `run_query` grande e compactação de erros resolvidos | Média (~120 linhas) |

### Ganho Esperado
- **`07_tsze_public_test_full.ipynb` (28 views):** redução estimada de **~163k para ~55–70k tokens/pergunta** (**-55% a -65%**), reduzindo também risco de 429/TPM no Free Tier.
- **`06_tsze_public_test_small.ipynb` (8 views):** redução estimada de **~35k para ~20–24k tokens/pergunta** (**-35% a -40%**).
- **Follow-ups com `tsze.continua(...)`:** início em **~2.500–3.500 tokens** com reaproveitamento direto dos `query_id`s já calculados.
