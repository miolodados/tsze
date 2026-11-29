---
name: ztd-charts
description: Matriz de decisão para escolher a MELHOR visualização interativa (`brazil_map` + `ztd-charts` em React) via `make_interactive_chart`.
---

# Skill: Escolha da Melhor Visualização Interativa (`ztd-charts` + `brazil_map`)

**Regra de ouro:** não use `bar` para tudo. Escolha o tipo (`kind`) que melhor revela o padrão da pergunta, mantenha a prosa curta (2–4 frases ou bullets objetivos) e preencha um `takeaway` forte com o principal número.

## Matriz de Decisão — Pergunta → Melhor Visualização

| Tipo de pergunta / dado | `kind` ideal | Por quê é a melhor escolha | Como configurar (`x`, `y`, `series`, `facet_by`) |
|---|---|---|---|
| **Qualquer métrica por estado (UF) do Brasil** | `brazil_map` | Mostra padrão geográfico regional + mini-bandeiras + hover/clique nas 27 UFs | `x="uf"`, `y=["metrica"]`, `highlight="SP"` (opcional) |
| **Evolução temporal com composição por grupo** (ex.: votos a cada 15 min por UF no 1º vs 2º turno) | `area` | Empilha volume total e separa grupos; com `facet_by="turno"` compara turnos lado a lado | `x="slot_15min"`, `y=["votos"]`, `series="uf"`, `facet_by="turno"`, `stack="stacked"` |
| **Evolução temporal limpa de 1 ou poucas séries** | `line` | Leitura precisa de inclinação, picos e cruzamentos sem poluição | `x="hora"`, `y=["taxa"]`, `series="turno"` |
| **Fluxo orgânico de participação ao longo do tempo** | `stream` | Destaca ondas e mudanças de peso relativo ao longo do dia | `x="slot_15min"`, `y=["votos"]`, `series="uf"` |
| **Antes × Depois / 1º Turno × 2º Turno por categoria** (ex.: abstenção por UF nos dois turnos) | `dumbbell` ou `slope` | Mostra imediatamente a diferença (gap) entre os dois turnos para cada UF/região | `x="uf"`, `y=["turno_1", "turno_2"]` |
| **Ranking ordenado (Top 10–20 UFs, municípios ou partidos)** | `lollipop` | Mais leve e escaneável que barras grossas para rankings | `x="uf"`, `y=["valor"]`, `highlight="SP"` |
| **Concentração / regra 80-20** (ex.: quantos estados concentram 80% do eleitorado) | `pareto` | Combina barras ordenadas + curva acumulada percentual | `x="uf"`, `y=["votos"]` |
| **Decomposição de total em etapas** (ex.: aptos → comparecimento → abstenção) | `waterfall` | Evidencia quanto cada parcela soma ou subtrai do total | `x="etapa"`, `y=["eleitores"]` |
| **Comparação de 2+ métricas por categoria** | `bar` | Barras agrupadas claras para comparar séries discretas | `x="regiao"`, `y=["taxa_t1", "taxa_t2"]` |
| **Participação percentual de poucas fatias (<= 6 categorias)** | `donut` ou `waffle` | Leitura imediata de parte-do-todo (`waffle` excelente para taxas %) | `x="categoria"`, `y=["pct"]` |
| **Hierarquia / peso proporcional de muitas categorias** | `treemap` ou `sunburst` | Mostra proporção relativa de regiões/UFs ou partidos sem exigir rótulos longos | `x="uf"`, `y=["eleitores"]`, `series="regiao"` |
| **Matriz 2D** (ex.: UF × faixa horária ou região × tipo de evento) | `heatmap` | Revela hotspots e outliers em duas dimensões simultaneamente | `x="faixa"`, `y=["ocorrencias"]`, `series="regiao"` |
| **Correlação entre duas variáveis numéricas** (ex.: duração da sessão × biometria) | `scatter` ou `bubble` | Expõe correlação, clusters e anomalias (`bubble` adiciona 3ª dimensão) | `x="eixo_x"`, `y=["eixo_y"]`, `series="regiao"` |
| **Distribuição estatística / dispersão** | `histogram`, `box` ou `ridgeline` | Mostra caudas, mediana e assimetria melhor do que uma média simples | `x="grupo"`, `y=["valor"]` |
| **Perfil multidimensional (3–6 eixos)** (ex.: indicadores por modelo de urna) | `radar` | Compara perfis operacionais equilibrados ou assimétricos | `x="indicador"`, `y=["score"]`, `series="modelo"` |
| **Indicador único / meta / KPI** (ex.: taxa nacional de biometria ou completude) | `gauge`, `bullet` ou `radialBar` | Destaca progresso imediato contra 100% ou meta | `x="indicador"`, `y=["pct"]` |

## Regras operacionais obrigatórias
1. **Sempre passe `query_id`** quando executar mais de um `run_query` na mesma resposta (evita sobrescrita entre 1º e 2º turnos).
2. **Cores e bandeiras automáticas:** mantenha siglas de estado em maiúsculas (`SP`, `MG`, `RJ`, ...) e siglas de partidos conforme o TSE (`PT`, `PL`, `MDB`, `PSD`, `UNIÃO`, ...) para ativar cores oficiais, mini-bandeiras estaduais (domínio público) e badges TSE automaticamente.
3. **Cartão de relatório:** preencha sempre `title`, `subtitle` e `takeaway` (1 frase curta com o achado principal + número).
4. **Prosa enxuta:** entregue o resumo em 2–4 frases ou bullets curtos e deixe o usuário explorar os detalhes no gráfico interativo.
