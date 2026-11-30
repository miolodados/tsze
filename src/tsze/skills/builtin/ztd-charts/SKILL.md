---
name: ztd-charts
description: Matriz de decisão completa dos 30 tipos de visualização interativa (`brazil_map` vetorial IBGE + 29 gráficos `ztd-charts` em React) via `make_interactive_chart`.
---

# Skill: Matriz de Decisão — 30 Visualizações Interativas (`brazil_map` + `ztd-charts`)

**Regra de ouro:** não use `bar` para tudo. Escolha o `kind` mais fiel ao padrão analítico da pergunta, mantenha a prosa curta (2–4 frases ou bullets objetivos) e preencha sempre `title`, `subtitle` e `takeaway` (1 frase com o número principal).

## Matriz Completa — 1 linha por tipo disponível (30 tipos)

### Geográfico (Brasil)
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `brazil_map` | Qualquer métrica por estado (UF) do Brasil (`SP`, `MG`, `RJ`, ..., `RS`, + `ZZ`) | Mapa vetorial real das 27 UFs (malha IBGE) com modos **Coroplético**, **Bolhas** e **Cores das UFs**, mini-bandeiras e painel de detalhe no hover/clique | `x="uf"`, `y=["metrica"]`, `highlight="SP"` |

### Tendência & Tempo
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `area` | Evolução temporal com composição por grupo (ex.: votos/15 min por UF no 1º vs 2º turno) | Empilha volume total e separa grupos; combine com `facet_by="turno"` | `x="slot_15min"`, `y=["votos"]`, `series="uf"`, `facet_by="turno"`, `stack="stacked"` |
| `line` | Evolução temporal limpa de 1 a 5 séries contínuas | Destaca inclinação, picos e cruzamentos sem poluição visual | `x="hora"`, `y=["taxa"]`, `series="turno"` |
| `stream` | Ondas de participação relativa ao longo do tempo | Mostra deslocamento orgânico de participação entre grupos | `x="slot_15min"`, `y=["votos"]`, `series="uf"` |
| `horizon` | Muitas séries temporais compactadas verticalmente (ex.: 10+ UFs ao longo do dia) | Permite comparar dezenas de séries temporais sem sobrepor linhas | `x="slot_15min"`, `y=["votos"]`, `series="uf"` |

### Comparação & Ranking
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `bar` | Comparação direta de poucas categorias ou barras agrupadas de 2+ métricas | Leitura imediata de magnitude discreta | `x="regiao"`, `y=["taxa_t1", "taxa_t2"]` |
| `barRace` | Corrida animada de ranking ao longo do tempo (ex.: votos acumulados por UF a cada 15 min) | Mostra ultrapassagens e liderança dinâmica quadro a quadro | `x="uf"`, `y=["votos_acum"]`, `series="slot_15min"` |
| `dumbbell` | Comparação direta Antes × Depois / 1º × 2º turno por UF ou grupo | Evidencia o tamanho exato do gap entre dois pontos na mesma linha | `x="uf"`, `y=["turno_1", "turno_2"]` |
| `slope` | Mudança de posição/tendência entre exatamente dois momentos (1º → 2º turno) | Mostra quem subiu, quem caiu e quem inverteu posição | `x="uf"`, `y=["turno_1", "turno_2"]` |
| `lollipop` | Ranking limpo de 6 a 20 itens (ex.: Top 15 UFs por biometria) | Muito mais leve e escaneável que barras espessas | `x="uf"`, `y=["taxa_bio"]`, `highlight="SP"` |
| `pareto` | Concentração / regra 80-20 (ex.: quantos estados concentram 80% dos votos) | Combina barras ordenadas + curva acumulada percentual | `x="uf"`, `y=["votos"]` |
| `waterfall` | Decomposição de um total em parcelas positivas/negativas (ex.: Aptos `+158M` → Abstenções `-30M` → Comparecimento `=128M`) | Mostra quanto cada etapa soma ou subtrai (use valor **negativo** para deduções/abstenções e coluna `series="tipo"` com `'start'`, `'delta'`, `'total'`) | `x="etapa"`, `y=["valor"]`, `series="tipo"` |
| `radar` | Perfil multidimensional (3 a 6 indicadores por modelo de urna ou região) | Revela equilíbrio ou assimetria entre múltiplas métricas simultâneas | `x="indicador"`, `y=["score"]`, `series="modelo"` |

### Proporção & Hierarquia
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `donut` | Parte-do-todo de poucas fatias (2 a 6 categorias) com total no centro | Leitura imediata de participação percentual simples | `x="categoria"`, `y=["pct"]` |
| `waffle` | Taxa percentual ou proporção em grade de 100 células (ex.: % de biometria) | Traduz porcentagem abstrata em contagem visual intuitiva | `x="categoria"`, `y=["pct"]` |
| `segmented` | Barra 100% segmentada horizontal para composição compacta | Compara participação percentual sem ocupar área circular | `x="categoria"`, `y=["pct"]` |
| `treemap` | Hierarquia ou peso proporcional de muitas categorias (ex.: eleitorado por Região → UF) | Acomoda 27 UFs ou dezenas de partidos proporcionais à área | `x="uf"`, `y=["eleitores"]`, `series="regiao"` |
| `sunburst` | Hierarquia multinível em anéis concêntricos (Região → UF → Turno) | Mostra composição aninhada do centro para as bordas | `x="uf"`, `y=["eleitores"]`, `series="regiao"` |

### Fluxo & Conversão
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `funnel` | Funil sequencial de perda/retenção (Aptos → Comparecimento → Votos Válidos → Biometria OK) | Destaca taxas de conversão e quedas entre etapas ordenadas | `x="etapa"`, `y=["quantidade"]` |
| `sankey` | Fluxo de origem para destino (ex.: Região → Status da Sessão ou Tipo de Evento) | Mostra espessura proporcional dos fluxos entre dois grupos | `x="origem"`, `y=["quantidade"]`, `series="destino"` |

### Relacionamento & Distribuição
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `heatmap` | Matriz 2D cruzando duas dimensões categóricas (Região × Tipo de Evento ou UF × Hora) | Expõe hotspots, concentração e outliers de imediato | `x="faixa"`, `y=["ocorrencias"]`, `series="regiao"` |
| `scatter` | Correlação entre duas variáveis numéricas (duração da sessão × taxa de biometria) | Revela tendência linear, clusters e anomalias | `x="duracao_min"`, `y=["taxa_bio"]`, `series="regiao"` |
| `bubble` | Correlação entre duas métricas + tamanho proporcional a uma 3ª variável (ex.: eleitorado) | Adiciona peso populacional sem perder a leitura de dispersão | `x="duracao_min"`, `y=["taxa_bio", "eleitores"]`, `series="regiao"` |
| `histogram` | Distribuição de frequências de uma variável contínua | Mostra moda, assimetria e caudas longas | `x="faixa"`, `y=["contagem"]` |
| `box` | Comparação de mediana, quartis e outliers entre grupos (ex.: duração por modelo de urna) | Evita a ilusão de médias simples em distribuições assimétricas | `x="modelo"`, `y=["duracao_min"]` |
| `ridgeline` | Comparação de curvas de densidade empilhadas entre vários grupos (ex.: horários por região) | Visualização limpa para comparar formatos de distribuição lado a lado | `x="faixa"`, `y=["densidade"]`, `series="regiao"` |

### KPIs & Resumos Executivos
| `kind` | Quando usar (melhor pergunta) | Por quê | Encoding recomendado |
|---|---|---|---|
| `gauge` | Indicador único percentual de 0% a 100% (ex.: completude nacional das sessões) | Comunica nível atingido em um olhar | `x="indicador"`, `y=["pct"]` |
| `bullet` | Indicador atual comparado contra meta ou referência (1º turno vs 2º turno) | Compacto e preciso para metas operacionais | `x="indicador"`, `y=["atual", "referencia"]` |
| `radialBar` | Comparação visual de 3 a 6 taxas percentuais em arcos concêntricos | Alternativa compacta para múltiplas taxas % (ex.: biometria por região) | `x="regiao"`, `y=["taxa_bio"]` |
| `sparkTable` | Tabela executiva com mini-gráficos de tendência embutidos por linha (ex.: resumo das 5 regiões) | Une números exatos e mini-tendência no mesmo cartão | `x="regiao"`, `y=["taxa_t1", "taxa_t2"]` |

## Regras operacionais obrigatórias
1. **Sempre passe `query_id`** quando executar mais de um `run_query` na mesma resposta (evita sobrescrita entre 1º e 2º turnos).
2. **Cores e bandeiras automáticas:** mantenha siglas de estado em maiúsculas (`SP`, `MG`, `RJ`, ...) e siglas de partidos conforme o TSE (`PT`, `PL`, `MDB`, `PSD`, `UNIÃO`, ...) para ativar cores oficiais, mini-bandeiras estaduais (domínio público) e badges TSE automaticamente.
3. **Cartão de relatório:** preencha sempre `title`, `subtitle` e `takeaway` (1 frase curta com o achado principal + número).
4. **Prosa enxuta:** entregue o resumo em 2–4 frases ou bullets curtos (nunca escreva `{interactive_chart_id: ...}` no texto) e filtre `uf <> 'ZZ'` quando a pergunta se referir especificamente aos 27 estados brasileiros.
5. **Recuperação de erro (`CHART_ERROR`):** se `make_interactive_chart` falhar, **nunca repita a mesma chamada com os mesmos argumentos**; ajuste as colunas/`series` ou converta a consulta para formato longo (`grupo`, `indicador`, `valor`) antes de chamar novamente.
