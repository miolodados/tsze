# Privacidade, Custos e Uso da Gemini API (Free Tier)

## 1. Processamento por Serviço Externo

Quando o **TS-Zé** é executado com o `GeminiProvider`, os seguintes conteúdos são enviados à **Gemini API (Google AI Studio)**:

1. A pergunta formulada pelo usuário;
2. Um resumo compacto do catálogo semântico (`tsze.catalog`) e das diretrizes metodológicas;
3. Mensagens de erro de validação SQL (quando há tentativa de auto-correção) e uma **amostra compacta e limitada** do resultado tabular retornado pelo DuckDB (respeitando `max_rows` e `max_result_bytes`).

**O que NUNCA é enviado à API externa:**
- Arquivos Parquet brutos ou partições completas;
- Chaves de API, tokens ou variáveis de ambiente (aplicamos redação explícita em logs e exceções);
- Dados pessoais identificáveis (PII) — o dataset publicado `daniellmattos/tse-eleicoes-dados-v2` já possui garantia de Zero PII e redação `<ID_REDACTED>`.

---

## 2. Condições do Free Tier e Revisão de Termos

- O **free tier** do Google AI Studio / Gemini API possui **cotas diárias e por minuto (RPM/TPM/RPD)** sujeitas a alterações sem aviso prévio pelo Google.
- **Não é ilimitado nem possui SLA de disponibilidade garantida.**
- Antes de utilizar o free tier com perguntas ou dados sensíveis, cada usuário deve revisar os **Termos de Serviço vigentes da Gemini API** (especialmente políticas de retenção e uso de prompts no plano gratuito vs. plano pago).

---

## 3. Salvaguardas Implementadas em `tsze.llm.gemini_provider`

| Risco | Mitigação no Código |
|---|---|
| Vazamento de chave de API | Leitura exclusiva via `GEMINI_API_KEY` / `GOOGLE_API_KEY` ou Kaggle Secrets; redação automática em `__repr__`, logs e mensagens de erro. |
| Rate Limit (`HTTP 429`) ou `503` | Retry exponencial limitado (`max_retries=2`) apenas para erros transitórios; erro `LLMRateLimitError` claro e amigável ao usuário. |
| Loop infinito / estouro de tokens | Limites estritos em `AgentConfig` (`max_iterations`, `max_tool_calls`, `max_sql_repairs`, `max_duration_sec`) e teto de bytes em `ExecutionLimits`. |
| Mudança de modelo padrão | Modelo configurável via variável de ambiente `TSZE_GEMINI_MODEL` (padrão atual: `gemini-flash-latest`). |
