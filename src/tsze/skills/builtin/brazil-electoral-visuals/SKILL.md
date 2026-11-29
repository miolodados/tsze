---
name: brazil-electoral-visuals
description: Referência de regiões do Brasil, siglas das 27 UFs (+ ZZ Exterior), paleta oficial de estados e cores/números TSE dos partidos políticos.
---

# Skill: Referência Visual Eleitoral do Brasil (UFs e Partidos)

## Regiões e UFs (27 estados + Exterior)
- **Norte (7):** `AC`, `AM`, `AP`, `PA`, `RO`, `RR`, `TO`
- **Nordeste (9):** `AL`, `BA`, `CE`, `MA`, `PB`, `PE`, `PI`, `RN`, `SE`
- **Centro-Oeste (4):** `DF`, `GO`, `MS`, `MT`
- **Sudeste (4):** `ES`, `MG`, `RJ`, `SP`
- **Sul (3):** `PR`, `RS`, `SC`
- **Exterior:** `ZZ` (eleitores no exterior — inclua à parte ao comparar UFs territoriais)

## Direitos autorais e padronização visual no TS-Zé
- **Estados:** as bandeiras estaduais brasileiras são símbolos oficiais em domínio público (Lei nº 9.610/1998, art. 8º, IV). O TS-Zé embute faixas geométricas SVG minimalistas e cores oficiais para todas as 27 UFs sem depender de servidores externos.
- **Partidos políticos:** logotipos partidários são marcas registradas de cada legenda; por isso o TS-Zé **não replica logotipos** e utiliza apenas **sigla, número oficial do TSE e cor primária da legenda** (ex.: `13 PT`, `22 PL`, `15 MDB`, `55 PSD`, `11 PP`, `44 UNIÃO`, `10 REPUBLICANOS`, `45 PSDB`, `12 PDT`, `40 PSB`, `20 PODE`, `50 PSOL`, `30 NOVO`, `65 PCdoB`).

## Dica para SQL + Gráficos
- Para ativar o mapa do Brasil (`kind="brazil_map"`) e colorização automática por estado, mantenha a coluna de UF em maiúsculas com 2 letras (`uf`).
- Para ativar badges e cores oficiais de partidos, mantenha a sigla do partido (`sg_partido` ou alias `partido`) conforme registrada no TSE (ex.: `PT`, `PL`, `MDB`, `UNIÃO`, `PSDB`).
