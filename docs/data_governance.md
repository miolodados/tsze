# Governança de Dados, Inventário e Contrato de Consumo — TS-Zé

## 1. Invariante Arquitetural (Fonte Única de Verdade)

```text
+-----------------------------------+          +-----------------------------------+
|  miolodados/tse-eleicoes-dados    |          |        miolodados/tsze            |
|  (Repositório Produtor / ETL)     |          |   (Agente Consumidor Read-Only)   |
+-----------------------------------+          +-----------------------------------+
| - Ingestão 1:1 das fontes TSE     |          | - Catálogo semântico declarativo  |
| - Redação LGPD (<ID_REDACTED>)    |  Parquet | - Validador SQL baseado em AST    |
| - Silver: eventos, sessões, dims  | =======> | - Views DuckDB temporárias        |
| - Gold: 5 tabelas analíticas      |  v2.0.0  | - Benchmark independente          |
| - Auditoria 28/28 + manifest.json |          | - Loop de agente + respostas      |
+-----------------------------------+          +-----------------------------------+
   Responsável por criar/corrigir                 NUNCA faz ETL, NUNCA muta dados
```

- **Identificador canônico pinado:** `daniellmattos/tse-eleicoes-dados-v2`
- **Versão do release pinada:** `2.0.0` (28 tabelas verificadas `PRESENT_VALID` via `09_release_pipeline.ipynb`)
- **Versão do esquema semântico do catálogo TS-Zé:** `2026.2.0`
- **Licença do dataset:** `CC-BY-SA-4.0` (Creative Commons Atribuição-CompartilhaIgual 4.0 Internacional)
- **Nota histórica:** Identificadores de rascunho citados inicialmente em `#8` (`tse-analises-eleicoes` / `miolodados/tse-eleicoes-analises`) foram consolidados no repositório `miolodados/tse-eleicoes-dados` e no handle de dataset `daniellmattos/tse-eleicoes-dados-v2`.

---

## 2. Governança das Fontes Públicas Oficiais (TSE)

Todas as tabelas do escopo derivam de **dados públicos abertos do Tribunal Superior Eleitoral (TSE)** e estão configuradas com **`redistribution_allowed: true`** em `configs/sources.yml` do repositório produtor, preservando URLs de origem, atribuição e proveniência:

| Família de Fonte TSE | Portal / Origem Oficial | `redistribution_allowed` | Observação de Governança |
|---|---|---|---|
| **Logs da Urna Eletrônica (`.jez` / `logd.dat`)** | `https://cdn.tse.jus.br/estatistica/sead/eleicoes/eleicoes2026/arqurnatot/` | `true` | Números de 5+ dígitos redigidos como `<ID_REDACTED>`; `mac_code` omitido. Zero PII. |
| **Boletim de Urna (`fact_boletim_urna`)** | `https://dadosabertos.tse.jus.br` (`resultados_boletim_urna`) | `true` | Cobertura 100% nacional (28 UFs incluindo `ZZ`) nos 1º e 2º turnos (`CD_CARGO_PERGUNTA = 1`). |
| **Resultados / Apuração por Seção** | `https://dadosabertos.tse.jus.br` (`resultados-2026`) | `true` | Inclui `fact_detalhe_votacao_secao` (`DS_MODELO_URNA`), `fact_votacao_secao`, candidatos e partidos. |
| **Perfil do Eleitorado & Locais de Votação** | `https://dadosabertos.tse.jus.br` (`eleitorado-2026`) | `true` | Dados agregados por seção/zona (biometria, deficiência, georreferenciamento de locais). |
| **Comparecimento e Abstenção (Sistema ELO)** | `https://dadosabertos.tse.jus.br` (`comparecimento-e-abstencao-2026`) | `true` | **Dado público aberto autorizado para redistribuição.** A ausência de `license_id` no metadado CKAN é omissão formal do portal e **não** impede o uso ou redistribuição no MVP. |
| **Correspondências Esperadas e Efetivadas** | `https://dadosabertos.tse.jus.br` (`correspondencias_esperadas_efetivadas`) | `true` | Mapeia urna esperada × urna efetivada e tipos de divergência. |

---

## 3. Inventário de Tabelas Consumidas no MVP (`tsze`)

O catálogo semântico (`src/tsze/catalog/tse_2026.yml`) expõe **9 views controladas de alta performance** (as 5 tabelas Gold + as 4 tabelas Silver dimensionais/sessões) e documenta as demais tabelas do lakehouse:

### 3.1 Camada Gold (Consumo Preferencial — Sub-100ms no DuckDB)

| View no TS-Zé | Caminho Parquet no Dataset | Grão | Chaves Naturais | Propósito Analítico |
|---|---|---|---|---|
| `gold_section_turn_summary` | `gold/gold_section_turn_summary.parquet` | 1 linha por seção × turno (`~998 mil` linhas) | `(election_year, turn, uf, municipio_code, zone_num, section_num)` | Fato analítico central (`section_turn`): logs Silver + BU oficial + eleitorado + local + modelo + troca de urna. |
| `gold_municipality_turn_summary` | `gold/gold_municipality_turn_summary.parquet` | 1 linha por município × turno (`~11 mil` linhas) | `(election_year, turn, uf, municipio_code)` | Consolidação municipal para rankings, mapas e comparações entre turnos. |
| `gold_event_distribution` | `gold/gold_event_distribution.parquet` | 1 linha por `(event_code, turn, uf)` | `(event_code, turn, uf)` | Distribuição absoluta, percentual e *clock drift* de cada evento da urna. |
| `gold_session_completeness` | `gold/gold_session_completeness.parquet` | 1 linha por `(turn, uf, final_state)` | `(turn, uf, final_state)` | Taxa de fechamento regular (`CLOSED`) vs `INCOMPLETE`, contingências e ciclos. |
| `gold_biometric_attempts` | `gold/gold_biometric_attempts.parquet` | 1 linha por `(turn, uf, biometric_attempt_num)` | `(turn, uf, biometric_attempt_num)` | Frequência ordinal (1ª, 2ª, 3ª, 4ª+) e curva cumulativa de tentativas biométricas. |

### 3.2 Camada Silver (Dimensões Conformadas e Sessões)

| View no TS-Zé | Caminho Parquet no Dataset | Grão | Chaves Naturais | Propósito Analítico |
|---|---|---|---|---|
| `dim_election` | `silver/dim_election/**/*.parquet` | 1 linha por `(election_year, turn)` (`2` linhas) | `(election_year, turn)` | Rótulos oficiais e datas dos 1º e 2º turnos de 2026. |
| `dim_cargo` | `silver/dim_cargo/**/*.parquet` | 1 linha por cargo (`6` linhas) | `(cd_cargo)` | Catálogo conformado de cargos eletivos. |
| `dim_partido` | `silver/dim_partido/**/*.parquet` | 1 linha por partido (`30` linhas) | `(cd_partido)` | Catálogo conformado de partidos políticos. |
| `fact_voting_session` | `silver/fact_voting_session/**/*.parquet` | 1 linha por urna × seção × turno (`998.355` linhas) | `(election_year, turn, uf, municipio_code, zone_num, section_num, urna_serial)` | Sessões reconstruídas pela máquina de estados v1.0.0. |

### 3.3 Tabelas Massivas Não Expostas por Padrão no Agente Livre

- `silver/fact_urna_event` (`4,95 bilhões` de linhas, `13,39 GB`) e `fact_urna_logs` (`7,98 bilhões` de linhas) são propositalmente resumidas na camada Gold (`gold_event_distribution`, `gold_biometric_attempts`, `gold_section_turn_summary`) para evitar timeouts ou OOM em sessões Kaggle Free Tier.

---

## 4. Procedimento de Acesso ao Dataset

1. **No Kaggle Notebook:** anexe o dataset `daniellmattos/tse-eleicoes-dados-v2` (versão `v2`) como Input em `/kaggle/input/tse-eleicoes-dados-v2`.
2. **No Google Colab / Ambiente Local:** aponte `TSZE_DATASET_ROOT` para o diretório que contém `gold/`, `silver/` e `manifest.json` (ex.: `/content/drive/MyDrive/tse-eleicoes-dados/data`).
3. **Verificação automática:** o `DuckDBExecutor` valida a existência física dos arquivos Parquet declarados no catálogo e registra apenas views temporárias controladas em modo somente leitura.

---

## 5. Limites Metodológicos e Lacunas Conhecidas

- **Sem identificação individual:** nenhuma tabela permite identificar eleitores ou reconstruir votos individuais.
- **Não confundir eventos operacionais com irregularidade:** habilitação manual (`manual_enable_events`), alertas de inatividade de 45s (`inactivity_timeout_events`), tecla indevida (`invalid_key_events`) ou troca de urna (`corresp_urna_swapped`) são ocorrências operacionais normais ou técnicas documentadas pelo TSE — nunca prova automática de fraude.
- **Guarda de *clock drift* de BIOS:** seções com `has_clock_drift = TRUE` têm `observed_duration_sec = NULL` para evitar distorção causada por relógios reiniciados em `1970`.
- **Cobertura de modelo de urna (`urna_model_desc`):** derivada de `fact_detalhe_votacao_secao` (cargos estaduais); seções exclusivas do exterior (`ZZ`) que votam apenas para Presidente podem apresentar `urna_model_desc = NULL`.
- **Lacuna registrada para versões futuras:** consultas nominais por candidato/partido em nível de seção existem na Bronze (`fact_votacao_secao`), mas ainda não possuem resumo Gold dedicado — perguntas sobre votação nominal de candidatos específicos devem resultar em abstenção justificada na v2.0.0 do MVP.
