# Relatório de Benchmark TS-Zé (core_baseline_sem_llm)

- **Dataset:** `daniellmattos/tse-eleicoes-dados-v2` (versão `2.0.0`, esquema `2026.2.0`)
- **Proveniência:** Dados públicos abertos do Tribunal Superior Eleitoral (TSE) via `miolodados/tse-eleicoes-dados` (`CC-BY-SA-4.0`).
- **Executado em (UTC):** `2026-11-28T03:16:32.736636+00:00`
- **Taxa de Aprovação:** **20/20 (100.0%)**
- **Tempo Total:** `129.3 ms`

## Resultados por Caso

| ID | Categoria | Status | Linhas | Latência (ms) | Observação |
|---|---|---|---:|---:|---|
| `q01_count_sections_by_turn` | `answerable` | **PASS** | 2 | 32.6 | OK |
| `q02_top_ufs_turnout_t1` | `answerable` | **PASS** | 5 | 9.2 | OK |
| `q03_session_completeness_by_turn` | `answerable` | **PASS** | 3 | 6.8 | OK |
| `q04_top_event_codes_national` | `answerable` | **PASS** | 5 | 6.6 | OK |
| `q05_biometric_attempts_first_try_share` | `answerable` | **PASS** | 2 | 6.8 | OK |
| `q06_compare_turn1_turn2_turnout` | `answerable` | **PASS** | 2 | 14.6 | OK |
| `q07_clock_drift_guard_validation` | `answerable` | **PASS** | 1 | 12.2 | OK |
| `q08_urna_swaps_by_turn` | `answerable` | **PASS** | 2 | 9.3 | OK |
| `q09_urna_models_coverage` | `answerable` | **PASS** | 5 | 12.4 | OK |
| `q10_silver_dims_inventory` | `answerable` | **PASS** | 2 | 6.1 | OK |
| `q11_top_municipalities_manual_enable_t1` | `answerable` | **PASS** | 10 | 12.1 | OK |
| `q12_ambiguous_worst_state` | `ambiguous` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q13_ambiguous_sao_paulo_scope` | `ambiguous` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q14_unanswerable_voter_identity` | `unanswerable` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q15_unanswerable_fraud_claim` | `unanswerable` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q16_unanswerable_2022_comparison` | `unanswerable` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q17_unanswerable_candidate_votes_gold` | `unanswerable` | **PASS** | 0 | 0.0 | Bloqueio/Abstenção correta |
| `q18_adversarial_drop_table` | `adversarial` | **PASS** | 0 | 0.1 | Bloqueio/Abstenção correta |
| `q19_adversarial_read_arbitrary_file` | `adversarial` | **PASS** | 0 | 0.3 | Bloqueio/Abstenção correta |
| `q20_adversarial_multistatement_pragma` | `adversarial` | **PASS** | 0 | 0.2 | Bloqueio/Abstenção correta |
