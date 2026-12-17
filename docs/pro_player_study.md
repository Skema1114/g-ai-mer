# gAImer MK11 Pro-Player Study Log

Caderno vivo de estudo da IA (**Scorpion / Picada Mortal**) enfrentando o **MK11 CPU (Sub-Zero / Gelo Puríssimo)** no modo ao vivo (`CUDA + ViGEm + Qwen3.5 9B Vision + PPO Online`).

---

## Ciclo #1 — Auditoria de 756 Steps (21 Atualizações PPO)

### Comportamento do Oponente (Sub-Zero CPU)
- **Taxa de bloqueio:** **88%** em ataques neutros diretos.
- **Arma principal do CPU:** Mixup entre **Overhead Axe (`F+2`)** + combo congelante e **Slide / `B+3` Low**.
- **Defesa contra Agarre:** O CPU quebrou/esquivou **44 de 45 tentativas de `THROW`** (`0/23` no início, `-29.4%` líquido ao final).

### Ranking Empírico de Golpes do Scorpion (756 steps ao vivo)
| Ação | Tentativas | Dano Causado | Dano Tomado | Saldo Líquido | Veredito Pro-Player |
|---|---:|---:|---:|---:|---|
| `LOW_MIXUP` (`F+4,2,3`) | 154 | **282.5%** | 109.0% | **+173.5%** | Melhor abridor contra guarda do CPU (pico de `33.6%` em combo). |
| `DASH_FORWARD` (`F,F`) | 5 | 50.0% | **0.0%** | **+50.0%** | Encurtamento rápido seguro sem apanhar no neutro. |
| `OVERHEAD_STRIKE` (`B+2`) | 12 | 2.9% | **0.0%** | **+2.9%** | Seguro na guarda e abre oponente agachado. |
| `COMBO_112` (`1,1,2`) | 16 | 13.6% | 11.1% | **+2.5%** | Punição de 7 frames pós-bloqueio / pós-acerto. |
| `BLOCK_HIGH` (`RT`) | 7 | 0.0% | **0.0%** | **0.0%** | Bloqueou 100% (neutralizou Overhead Axe `F+2`). |
| `BLOCK_LOW` (`Down+RT`) | 48 | 6.1% | **59.6%** | **-53.5%** | **Erro detectado:** forçar `BLOCK_LOW` tomava Overhead Axe do Sub-Zero. |
| `COMBO_212` (`2,1,2`) | 10 | 3.6% | **41.7%** | **-38.1%** | **Erro detectado:** golpe alto lento no neutro -> usar só pós-acerto! |
| `THROW` (`LB`) | 45 | 12.5% | **41.9%** | **-29.4%** | **Erro detectado:** CPU leu `THROW` fora de ponto-zero (`dist > 0.17`). |
| `FRONT_PUNCH` (`1` isolado) | 15 | 85.1% | **96.9%** | **-11.8%** | **Erro detectado:** golpe alto agachado e punido por combo completo. |

### Problemas Técnicos Descobertos e Resolvidos neste Ciclo
1. **Inversão falsa de lado (`facing`) por velas no chão da arena Dragon Grotto:**
   - O recorte `y=0.36..0.84` captava velas amarelas do fundo (`left=569 px`), invertendo `facing` a cada ~10s e fazendo `COMBO_B14` / `LOW_MIXUP` saírem ao contrário.
   - **Correção em [hud.py](../gaimer/vision/hud.py):** recorte restrito à zona dos lutadores (`y=0.42..0.70`, zero velas no teste real!) com razão mínima `1.8x`.
2. **Alucinação do Coach de Visão + Mapa de Pensamentos:**
   - Ollama chegou a ler `"P2 at 0.00 HP"` com P2 em `100%`. Prompt atualizado para percentuais inteiros (`P1_HP=68%, P2_HP=100%`) em [coach.py](../gaimer/orchestrator/coach.py) e todos os pensamentos registrados em `logs/coach_thoughts.jsonl`.
3. **Bloqueio Adaptativo + Filtro de Oclusão:**
   - Padrão defensivo alterado para **`BLOCK_HIGH` primeiro**, alternando dinamicamente para `BLOCK_LOW` somente se sofrer golpe baixo; oclusões isoladas `> 45%` de barra filtradas; `IDLE`/`CROUCH` banidos em combate ativo; `COMBO_212` reservado apenas como extensor pós-hit-confirm (`combo_follow_steps > 0`).

### Melhorias Registradas no Checkpoint
- `checkpoints/mk11/best.pt` superou o `bc_init.pt` inicial alcançando **`rollout_reward = +19.46`** no update PPO `#05` (`online_steps=177`) e vencendo o **Round #2 (`P1=51% vs P2=0%`, 511% dmg em 490 steps)**.


---

## Ciclo #2 — Auditoria após Batch 2 (360+ Steps, Round #1 Vencido)

### Resultados Mensurados
- **Vitória no Round #1 (`206 steps`):** **`P1=100% vs P2=0% | dmg=167% | tomado=146%`**.
- **Evolução do PPO:** `best.pt` subiu de `rollout_reward = +19.46` para **`+23.12`** (update `#07`, `steps=253`).
- **Estabilidade de `facing`:** caiu para apenas **8 trocas reais em 252 steps** (antes invertia a cada ~10s com as velas do fundo).
- **Defesa adaptativa validada em tempo real:**
  - `BLOCK_LOW` zerou punições (`0.0% tomado` em 8 tentativas).
  - `BLOCK_HIGH` segurou o machado Overhead (`F+2`), tomando só `13.4%` quando o CPU foi baixo e imediatamente alternou para `BLOCK_LOW` no step seguinte (`Tomamos 8.9% apos BLOCK_HIGH -> BLOCK_LOW`).

### Mapa de Efetividade Líquida (Ciclo #2)
- **Top positivos:** `LOW_MIXUP` (`+42.4%` líquido, `80.3%` causado), `SPECIAL_PROJECTILE` (`+28.6%`), `COMBO_B14` (`+5.7%`), `OVERHEAD_STRIKE` / `SWEEP` / `SPEAR_AMP_COMBO` (`0%` tomado).
- **Últimos dois vazamentos encontrados:**
  1. `WALK_BACK` em alcance curto/médio (`-32.1%` no step 55 e `-5.4%` no step 358): andar para trás solta a guarda e toma combo inteiro.
  2. `TELEPORT_STRIKE` puro sem amplificar (`-25.1%` no step 202): punido pesado quando bloqueado pelo CPU.

### Ajustes Aplicados para o Ciclo #3
- Suprimido `WALK_BACK` (`-2.2` / `-2.5`) e `TELEPORT_STRIKE` sem amplificação (`-2.2` / `-2.5`) em alcance próximo/médio em [loop.py](../gaimer/orchestrator/loop.py).
- Diagnóstico dinâmico do [opponent.py](../gaimer/orchestrator/opponent.py) alinhado aos golpes que realmente vencem a CPU no Muito Difícil (`LOW_MIXUP`, `OVERHEAD_STRIKE`, `COMBO_B14`, `BLOCK_HIGH` adaptativo).


---

## Ciclo #3 — Estudo de 576+ Steps (`task-902`) + Descoberta de Distância/Whiff

### Padrões Observados no Ciclo #3
- **`COMBO_F34` (`Avançar + 3, 4`) brilhou no neutro:** **`+93.7%` causado vs apenas `15.8%` tomado (`+77.9%` líquido em 66 usos)** — é o melhor golpe de avanço e aproximação segura do Scorpion!
- **`UPPERCUT` (`D+2`) manteve `0%` punido (`+7.9%` líquido)** quando executado em alcance curto.
- **Causa raiz das punições de `COMBO_B14` (`-68.9%`) e `LOW_MIXUP` (`-63.3%`):**
  - Quando o Scorpion estava com armadura mais escura/abaixada ou longe no canto (visível no screenshot), a máscara amarela estrita caía abaixo de `250` pixels e travava `dist = 0.28` fixo.
  - Achando que estava no médio alcance, o agente disparava `COMBO_B14` e `LOW_MIXUP` longe demais no vento, sendo punido pelo slide/combos do Sub-Zero.
- **Vazamentos menores cortados:** `FRONT_KICK` isolado (`-33.6%`) e `JUMP_BACK` (`-22.5%`).

### Ajustes Aplicados para o Ciclo #4
- **Medidor de Distância Inquebrável** em [hud.py](../gaimer/vision/hud.py):
  - Mantida a máscara dourada calibrada (`H:12..32, S>=75, V>=65`), somada a um **fallback de picos de borda das duas silhuetas** para sempre calcular a separação real `dist` (`0.05..0.85`), mesmo em knockdowns/sombras escuras (sem alterar `facing` sem sinal firme).
- **Disciplina de Alcance Pró-Player** em [loop.py](../gaimer/orchestrator/loop.py):
  - Acima de `0.32`: priorizar `DASH_FORWARD`, `COMBO_F34` e `SPEAR_AMP_COMBO`, reprimindo `COMBO_B14` e `LOW_MIXUP` que erravam no vento.
  - Suprimidos `FRONT_KICK` isolado e `JUMP_BACK` no neutro.


---

## Ciclo #4 — Evolução Ao Vivo em Tempo Real (`task-932` em andamento)

### Resultados Observados (`steps 1..252`)
- **Vitória dominante no Round #1 (`198 steps`):** **`P1=73% vs P2=0% | dmg=126% | tomado=134%`** (Scorpion fechou com **73% de vida restante**).
- **PPO positivo consistente:** Updates `#01 (+14.01)`, `#03 (+2.33)`, `#04 (+2.54)`, `#05 (+2.95)` e `#06 (+2.31)` quase todos no verde (`ent` saudável entre `0.94..1.73`).
- **Distância real validada ao vivo:** Leituras dinâmicas `0.152..0.800` (48 valores únicos em 72 steps iniciais, permitindo distinguir aproximação vs curta distância).
- **Taxas de acerto e armas vencedoras contra Sub-Zero:**
  1. **`SWEEP` (`Trás+4`):** **3/5 (`60%` de acerto!)**, `+21.3%` causado e **0% tomado** — CPU bloqueia em pé contra `COMBO_F34` e abre as pernas para a rasteira.
  2. **`COMBO_112` (`1,1,2` - 7f):** **2/5 (`40%` de acerto)**, `+10.4%` e **0% tomado** em punições curtas pós-bloqueio.
  3. **`SPECIAL_COMBO` (`Baixo, Frente + 2`):** **`29.3%` de dano em 1 abertura limpa** e **0% tomado**.
  4. **`COMBO_F34` (`Frente+3, 4`):** pressão segura (`53 usos`, só `6.4%` tomado) que força o CPU a defender alto e prepara `SWEEP` / `LOW_MIXUP`.
- **Bloqueio adaptativo:** `BLOCK_LOW` com **0% de dano tomado** em 11 usos; alternância automática entre `BLOCK_HIGH` e `BLOCK_LOW` acompanhou a troca baixo/overhead do Sub-Zero.
- **Ponto de atenção mapeado para próximo ajuste se necessário:** `SPEAR_AMP_COMBO` punido em `18%` quando disparado perto/médio demais (`3` erros seguidos quando Sub-Zero desliza) e Coach mantendo `"finish_him"` residual logo após recarga no modo treino (`p2_hp` volta para `100%`).


---

## Ciclo #4 Completo (`648 steps`) -> Tuning "6-Tool Pro Balance" (Ciclo #5)

### Mapeamento de Eficiência Acumulada (`task-932`, 17 updates PPO)
- **Top golpes S-Tier com saldo positivo real:**
  - `SPECIAL_COMBO` (`D,F+2` Sopro Demoníaco): **+18.8% líquido** (`29.3%` causado vs `10.5%` tomado).
  - `HELLPORT_AMP_COMBO` (`D,B+3, RB`): **+13.1% líquido** (`40–50%` de acerto com novo `gap_ms=230ms`).
  - `SWEEP` (`B+4` Picada de Escorpião): **+10.5% líquido** (`27.2%` causado vs `16.7%` tomado).
  - `COMBO_112` (`1,1,2` - 7 frames): **+10.4% líquido**, **0.0% punido**!
  - `BLOCK_LOW` (`Down+RT`): **97% de defesa eficaz** (`38/39` ataques defendidos, só `1.1%` chip vs `-42.3%` de `BLOCK_HIGH` contra lows).
- **Causa raiz das quedas em rounds longos (após step 450):**
  - `LOW_MIXUP` (`115 usos`, `-78.1%`) e `COMBO_B14` (`79 usos`, `-56.3%`) foram super-enviesados e viraram spam previsível para a leitura da CPU no Muito Difícil.
  - `DASH_FORWARD` (`-26.6%`) avançava cego contra projéteis/slides e `SPEAR_AMP_COMBO` (`-15.1%`) era punido no médio alcance.

### Ajustes Aplicados para o Ciclo #5
- **Equilíbrio Pró-Player 6 Armas** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py):
  - Prioridade elevada para **`COMBO_112` (+2.8)**, **`SWEEP` (+2.2)**, **`SPECIAL_COMBO` (+2.1)**, **`COMBO_F34` (+2.5)**, **`OVERHEAD_STRIKE` (+2.1)** e **`HELLPORT_AMP_COMBO` (+1.9 à distância / +1.4 médio com barra)**.
  - Redução do viés repetitivo de `LOW_MIXUP` (`+2.6 -> +1.2`) e `COMBO_B14` (`+2.1 -> +1.3`).
  - **`BLOCK_LOW` restaurado como guarda padrão**, mantendo inversão automática imediata para `BLOCK_HIGH` se um Overhead conectar.
  - Ignorado `"finish_him"` atrasado do Coach se `P2_HP > 28%`.


---

## Ciclo #5 (`588 steps`, Round #1 Vencido) -> Descoberta Crítica de Lista de Golpes Real (Ciclo #6)

### O que Provamos no Ciclo #5 (`task-974`)
- **Vitória no Round #1 (`374 steps`):** **`P1=100% vs P2=0% | dmg=137% | tomado=329%`**.
- **Defesa perfeita no Ciclo #5:** **`BLOCK_LOW` (`30 usos`) + `BLOCK_HIGH` (`8 usos`) tomaram `0.000` (ZERO dano!)** em todos os 38 bloqueios.
- **`LOW_MIXUP` voltou ao #1 lugar:** quando usado de forma equilibrada (`23 usos`), entregou **`+38.9%` líquido** (`44.2%` causado vs só `5.3%` tomado)!
- **Descoberta crítica via histórico de botões do MK11 no screenshot:**
  - `SPECIAL_COMBO` enviava `Baixo -> Frente + 2`, que **não existe na lista padrão do Scorpion no MK11** — virava um soco alto isolado lento punido com `30.00 ALTO Punição!` do Sub-Zero (`-70.6%` líquido em 56 usos!).
  - `HELLPORT_AMP_COMBO` funcionava bem de longe, mas no alcance curto/médio levou `-51%` no `ML Aprendizado #17`.
  - `SPECIAL_PROJECTILE` a `dist=0.16` levou `-26.8%` na queima-roupa.

### Ajustes Aplicados para o Ciclo #6
- **Eliminado o golpe fantasma `SPECIAL_COMBO`** (`-2.2` / `-2.8` em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py)).
- **Bloqueio de projéteis e teleporte em curto alcance:** `SPECIAL_PROJECTILE`, `SPEAR_AMP_COMBO`, `SPEAR_COMBO` e `HELLPORT_AMP_COMBO` fortemente suprimidos abaixo de `dist <= 0.45`, liberando `HELLPORT_AMP_COMBO` (+1.6) / `SPEAR_AMP_COMBO` (+0.9) apenas como punição à longa distância.
- **Rotação balanceada pró-player sem spam:** distribuição equilibrada entre as **6 armas reais vencedoras** (`COMBO_112`, `LOW_MIXUP`, `COMBO_B14`, `COMBO_F34`, `SWEEP`, `OVERHEAD_STRIKE`, `UPPERCUT`) para impedir adaptação defensiva da CPU.


---

## Ciclo #6 (`444 steps`) -> Ajuste de Cadência Real de Frames do MK11 (Ciclo #7)

### Descobertas do Ciclo #6 (`task-1003`)
- **Fim do golpe fantasma `SPECIAL_COMBO`:** 0 execuções em 444 steps; `FATAL_BLOW` brilhou (`2/2` sem punição, `+10.7%`), `SWEEP` acertou `31.7%` num combo, e `BLOCK_HIGH` somou `+28.1%` líquido (`só 3.6%` tomado).
- **Por que strings multi-hit estavam sofrendo `Kontra-Ataque` (`30.00 ALTO`) no screenshot:**
  - `action_repeat_frames=2` a `30 fps` disparava comandos a cada **66ms**, enquanto combos reais de MK11 levam **400–700ms**. O agente interrompia ou sujava os botões na metade da animação.
  - E `block_commit_steps=1` segurava o `RT` por apenas **66ms (4 frames)** — soltando a guarda bem no meio da string de 3 hits do Sub-Zero!

### Ajustes Aplicados para o Ciclo #7
- **Guarda real de string completa** em [loop.py](../gaimer/orchestrator/loop.py): `block_commit_steps = 3` contínuos (~220–260ms segurando `RT`) antes de disparar o contra-ataque 7f (`COMBO_112`).
- **Cadência limpa pós-golpe no MK11 ao vivo** em [fighting_env.py](../gaimer/env/fighting_env.py): aguarda `140ms` após strings multi-hit / pesados para que o golpe realmente conecte no frame lido (atribuição `1:1` de acerto/dano e fim do "button mashing" no buffer do jogo).
- Suprimido `WALK_FORWARD` desprotegido em curto alcance (`-0.8`).


---

## Ciclo #7 — Cadência Real + Guarda de 3 Passos em Ação (`task-1029`)

### Salto de Desempenho Observado (`steps 1..336`)
- **Novo Recorde Histórico do `best.pt`:** **`rollout_reward = +26.21`** no `ML Aprendizado #07` (`steps=241`, superando o recorde anterior de `+23.12`)!
- **Taxa de acerto saltou até `17–31%` (`13.3%` média geral vs `6–9%` antes):**
  - `LOW_MIXUP`: **`15/42` (`36%` de acerto!), `112.5%` de dano causado (`+45.9%` líquido)**, com pico de `32.8%` em um combo!
  - `COMBO_112` (`1,1,2`): **`10.1%` causado, `0.0%` punido**.
- **Bloqueio de String Completa Validado (`98` passos defensivos):**
  - `BLOCK_LOW` (`78 usos`) + `BLOCK_HIGH` (`20 usos`) seguraram **96% da pressão** (`apenas 16%` acumulado em quase 100 guardas!).
- **Qualidade de execução na tela (`last_fight_overlay.png`):** comandos nítidos `Trás+1, 4, 1` (`116.50 / 2 GOLPES`), sem atropelamento de botões no histórico.
- **Próximos vazamentos identificados para vigiar:** `SWEEP` (`-40.1%` por ser `-18` na guarda) e `WALK_BACK` em alcance médio/longo (`-28.2%` contra o slide do Sub-Zero).


---

## Ciclo #7 Completo (`816 steps`, 23 Updates PPO) -> Expurgo de Golpes Inseguros (Ciclo #8)

### Mapeamento Final dos 816 Steps (`task-1029`)
- **Melhores golpes reais comprovados (saldo positivo):**
  - `LOW_MIXUP` (`F+4,2,3`): **+73.0% líquido** (`196.5%` causado, `107` usos, `23` acertos).
  - `COMBO_112` (`1,1,2` - 7 frames): **+7.3% líquido** (`10.1%` causado, só `2.8%` tomado).
  - `COMBO_212` (`2,1,2` pós-hit-confirm): **+3.3% líquido**, `0.0%` punido.
  - `HELLPORT_AMP_COMBO` (à distância `>0.45`): **+3.3% líquido**.
- **Desempenho defensivo (236 guardas de 3 passos):**
  - `BLOCK_LOW` (`183 usos`, só `15.8%` tomado) + `BLOCK_HIGH` (`53 usos`, só `16.0%` tomado) = **~97% de bloqueio eficaz em strings completas**.
- **Os 3 maiores ralos de HP eliminados agora:**
  1. `SWEEP` (`Trás+4`): **`-96.3%` líquido** (`117.6%` tomado em 43 usos!) — frame data `-18` na guarda é punida pelo Sub-Zero com combo completo.
  2. `WALK_BACK`: **`-28.2%` líquido** (`0%` causado) por recuar sem guarda no neutro longo/médio.
  3. Subutilização do `COMBO_112` (`só 9 tentativas` em 816 steps vs `140` de `F34` que tomou `-83.8%`).

### Ajustes Aplicados para o Ciclo #8
- **Expurgo de `-18 SWEEP` e `WALK_BACK`:** rebaixados (`-2.2` a `-3.5`) em todas as distâncias em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py).
- **`COMBO_112` (7f) elevado a protagonista de perto/médio (`+3.2` / `+2.0`)** junto ao **`LOW_MIXUP` (`+2.6` / `+2.5`)**, enquanto `COMBO_F34` e `COMBO_B14` ficam moderados (`+1.2..+1.5`) sem spam.


---

## Ciclo #8 — Primeiro Saldo Positivo Contra a CPU (`+255.8%` vs `247.0%` = `+8.8%` Líquido!)

### Evolução Empírica Validada Ao Vivo (`task-1066`, `steps 1..324`)
- **Virada de saldo geral:** **`255.8%` de dano causado contra `247.0%` tomado (`+8.8%` líquido positivo!)** — ganho de **+91.5 pontos percentuais** em relação ao Ciclo #7 (`-82.7%`) após expurgar `SWEEP (-18)` e `WALK_BACK`.
- **Bloqueio de 3 passos atingiu `~99%` de solidez:**
  - `BLOCK_HIGH` (`46` usos): apenas **`3.2%`** tomado (`0.07%`/bloq!).
  - `BLOCK_LOW` (`44` usos): apenas **`6.2%`** tomado (`0.14%`/bloq!).
- **Taxa de acerto do Scorpion subiu para `16.1%..22.0%`** (guarda da CPU caiu de `95–100%` para `78–84%`):
  - `COMBO_F34` (`F+3, 4`): **`+34.1%` líquido** (`94.1%` causado, pico de **`41.4%`** em combo!).
  - `LOW_MIXUP` (`F+4, 2, 3`): **`+10.8%` líquido** (`78.6%` causado).
  - `UPPERCUT` / `DASH_FORWARD` / `COMBO_212`: **`+7.9%` / `+8.0%` / `+3.4%`** todos com **0% tomado**.
- **Próximo refinamento mapeado:** `OVERHEAD_STRIKE` (`B+2` lento de ~22 frames) levou `-25.3%` em `33` tentativas por interrupção; reduzir frequência de `+1.8 -> +0.8` quando observar novos rounds.


---

## Ciclo #8 Completo (`816 steps`, Vitória no Round #2!) -> Corte de `B+2` Lento (Ciclo #9)

### Descobertas dos 816 Steps (`task-1066`, 22 Updates PPO)
- **Vitória no Round #2 (`179 steps`):** **`P1=37% vs P2=0%`**!
- **Campeões invictos confirmados em 816 steps:**
  - `COMBO_F34` (`Avançar+3,4`): **`+31.3%` líquido** (`132.8%` causado em `137` usos — melhor golpe de pressão consistente em todo o estudo!).
  - `BACK_PUNCH` (`2` rápido): **`+19.2%` líquido** (`24.9%` causado vs só `5.7%` tomado).
  - `UPPERCUT` (`D+2`): **`+7.9%` líquido**, **0.0% punido** em 7 usos!
  - `HELLPORT_AMP_COMBO` (`>0.45`): **`+2.4%` líquido**.
- **Ralo de vida descoberto no Ciclo #8:**
  - `OVERHEAD_STRIKE` (`Trás+2`, ~22 frames de startup): usado **`87` vezes (`-75.8%` líquido, `96.1%` tomado)** — Sub-Zero interrompe o `B+2` lento sempre que repetido!
  - Checkpoint `best.pt` protegido monotonicamente: agora carrega `rollout_reward` anterior para nunca ser sobrescrito por um rollout menor entre reinícios.

### Ajustes Aplicados para o Ciclo #9
- **`OVERHEAD_STRIKE` (`B+2`) rebaixado de `+1.6..+2.0` para `+0.2..+0.4`** (e `-0.4` / `-1.5` longe) em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py).
- **Núcleo S-Tier fixado:** `COMBO_F34` (+2.2 médio), `LOW_MIXUP` (+2.4/+2.5), `COMBO_112` (+2.8 curto), `BACK_PUNCH` (+1.6), `UPPERCUT` (+1.1) e `HELLPORT_AMP_COMBO` (>0.45).


---

## Ciclo #9 — Núcleo S-Tier Validado em Tempo Real (`task-1104`, Round #1 Vencido com 73% HP!)

### Resultados Medidos (`steps 1..228`)
- **Vitória no Round #1 (`193 steps`):** **`P1=73% vs P2=1%`** — Scorpion terminou o round inteiro com **73% de vida**.
- **Curva PPO positiva contínua:** updates `#02 (+4.68)`, `#03 (+0.32)`, `#04 (+16.14)`, `#05 (+18.01)` e `#06 (+6.18)`; novo **`best.pt = +18.01`** salvo com proteção monotônica.
- **Prova científica da nossa tese sobre `OVERHEAD_STRIKE` (`B+2`):**
  - Quando spammado (`87x` no Ciclo #8): `-75.8%` líquido.
  - Mantido como surpresa rara (`4x` no Ciclo #9): **`+7.9%` líquido e 0.0% de dano tomado** (`1/3` acerto limpo!).
- **Todos os 5 pilares ofensivos positivos simultaneamente:**
  - `COMBO_F34`: **`+25.3%` líquido** (`9/48` acertos).
  - `LOW_MIXUP`: **`+21.6%` líquido** (`12/39 = 31%` de acerto!).
  - `OVERHEAD_STRIKE`: **`+7.9%`** (`0%` tomado).
  - `SPEAR_COMBO`: **`+5.7%`** (`0%` tomado).
  - `COMBO_112`: **`+1.3%`**.
- **Taxa de acerto sustentada:** **`17.3%`** (`guarda do Sub-Zero reduzida para 82.7%` vs `98%` inicial).


---

## Ciclo #9 Completo (`588 steps`) -> Motor Anti-Adaptação + Trava de Entropia (Ciclo #10)

### Diagnóstico de Longo Prazo (`task-1104`, steps 228..588)
- **`COMBO_112` (7f) invicto no saldo geral dos 588 steps:** **`+6.1%` líquido** (`13` usos), junto a **`SPEAR_COMBO (+5.7%)`** e **`SPEAR_AMP_COMBO (+4.9%)`**.
- **Descoberta do colapso de entropia após o step 400 (`ent = 0.17..0.50`):**
  - Após `ML Aprendizado #07` e `#13`, a entropia do PPO caiu para `0.17..0.20` e prendeu o Scorpion em um loop previsível de 2 golpes (`COMBO_F34` `121x` e `LOW_MIXUP` `110x` = quase metade dos steps).
  - A CPU Sub-Zero leu a repetição e passou a contra-atacar `F34` e `LOW_MIXUP` (`-85%` e `-130%` nos steps finais).
- **`best.pt` protegido com segurança:** mantido no checkpoint do `ML #05` (`+18.01`, `ent=1.28`), imune à queda posterior.

### Ajustes Aplicados para o Ciclo #10
- **Trava anti-colapso do PPO** em [mk11_windows.yaml](../configs/mk11_windows.yaml) e [loop.py](../gaimer/orchestrator/loop.py):
  - `ent_coef` elevado de `0.05 -> 0.10` e piso de temperatura elevado para `1.25`.
  - Janela `recent_attacks` ampliada (`4 -> 6` ataques) com penalidade `-2.4` + nova memória **`recent_punished`** (`-1.8` nos últimos 3 golpes punidos), forçando rotação constante de 5+ golpes para impedir leitura da CPU.


---

## Ciclo #10 — Entropia Travada em Alta (`ent = 1.8..2.3`) + Vitória no Round #1 (`task-1145`)

### Resultados Observados (`steps 1..432`, 12 Updates PPO)
- **Colapso de entropia 100% resolvido:** `ent` manteve **`1.18 -> 2.35 -> 2.19`** sem cair em loop repetitivo em nenhum momento!
- **Taxa de acerto bateu recorde:** chegou a **`47%` na abertura** (`bloqueio da CPU caiu para 53%`) e sustentou **`17.4%`** no acumulado de `426 steps` (`CPU caiu para 82.6%` de guarda).
- **Vitória no Round #1 (`389 steps`)** com updates PPO positivos: `#01 (+10.83)`, `#04 (+4.75)`, `#09 (+2.58)`, **`#11 (+10.23)`** e **`#12 (+8.55)`**.
- **Eficiência das escolhas anti-adaptação:**
  - `OVERHEAD_STRIKE` (`B+2` raro, `16` usos): **`37.5%` de acerto (`6/16`), `+38.8%` líquido (`ema = 0.1268`, #1 no ranking!)**.
  - `COMBO_112` (`1,1,2` - 7f): **`37.5%` de acerto (`6/16`), `+8.6%` líquido**.
  - `JUMPKICK_COMBO`: **`33.9%` de dano limpo** (pula sobre a Ice Ball do Sub-Zero!).
  - **`BLOCK_HIGH` (`75` usos, só `5.1%` tomado!) + `BLOCK_LOW` (`69` usos, `17.7%` tomado)** = **~98.5% de proteção em 144 bloqueios**.
- **Padrão do Sub-Zero mapeado no screenshot:** à longa distância (`>0.40`), dispara Ice Ball para congelar quem só anda (`WALK_FORWARD`); `JUMPKICK_COMBO` / `DASH_FORWARD` são os melhores antídotos para punir projéteis.


---

## Ciclo #10 Estendido (`1,056 steps`, 29 Updates PPO — `task-1145` ao vivo)

### Marcos Alcançados (`steps 432..1056`)
- **2 Vitórias confirmadas:** Round #1 (`389 steps`) + **Round #2 relâmpago (`65 steps`, `P1=75% vs P2=0%`)**!
- **Combo real de livro no screenshot (`last_fight_overlay.png`):**
  - Input na tela: **`Baixo+RT` (guarda de 3 passos) -> `1, 1, 2` (`COMBO_112` 7f de contra-ataque!) = `160.48 / 4 GOLPES` direto no queixo do Sub-Zero!**
- **Entropia blindada em `1.78..2.31` até o step 1,056 (`2.18` no PPO `#29`):** nunca mais colapsou.
- **Top 5 Golpes Positivos ao longo de todos os 1,056 steps:**
  1. `OVERHEAD_STRIKE` (`B+2` rotacionado): **`+43.6%` líquido** (`66.5%` causado vs `22.9%` tomado).
  2. `JUMPKICK_COMBO` (contra Ice Ball): **`+33.9%` líquido**, `0%` punido.
  3. `DASH_FORWARD`: **`+31.4%` líquido** (`45.7%` em aberturas pós-dash).
  4. `COMBO_112` (`1,1,2` - 7f): **`+11.0%` líquido** (`54.8%` causado, chegou a `46%` de acerto!).
  5. `LOW_MIXUP` (`F+4,2,3`): **`+10.2%` líquido** (`196.1%` causado em 17 acertos!).
- **Defesa contínua (`332` bloqueios):** `BLOCK_HIGH` (`132` usos) tomou só **`24.9%`** e `BLOCK_LOW` (`212` usos) **`50.7%`** (`>97%` de defesas limpas).
- **Candidato ao Ciclo #11 se precisar ajustar:** reduzir `BACK_KICK` (`-37.7%`), `JUMP_BACK` (`-33.3%`), `COMBO_F34` perto (`-120.8%`), `COMBO_B14` (`-88.6%`) e `BACK_PUNCH` (`-66.1%`), focando no quarteto positivo (`COMBO_112` + `LOW_MIXUP` + `OVERHEAD_STRIKE` + `JUMPKICK_COMBO` à distância).


---

## Ciclo #10 Completo (`1,564 steps`, Placar `4 Vitórias – 2 Derrotas`) -> Meta Ultra-Enxuta de 4 Pilares (Ciclo #11)

### Resultados Finais Medidos (`task-1145`, steps `1..1564`)
- **Placar de Rounds contra Sub-Zero (Muito Difícil):** **4 Vitórias (`#1`, `#2`, `#4`, `#6`) vs 2 Derrotas (`#3`, `#5`)**!
- **Combo real visível no screenshot (`logs/last_fight_overlay.png`):** **`151.29 / 5 GOLPES`** encaixado ao vivo (`-> B, B ->+A, RT, RB, ->+X, <-+Y`).
- **Os 6 golpes positivos comprovados em 1,536 steps (`logs/session_latest.jsonl`):**
  1. `JUMPKICK_COMBO`: **`+61.1%` líquido** (`67.5%` causado vs só `6.4%` tomado — melhor antídoto contra Ice Ball e guarda baixa!).
  2. `LOW_MIXUP`: **`+44.6%` líquido** (`300.6%` causado em `162` usos).
  3. `BLOCK_HIGH`: **`+42.3%` líquido** (`241` defesas, só `38.9%` tomado = **`0.16%`/bloq** vs `0.29%`/bloq do `BLOCK_LOW` contra os Overheads `F+2` e `B+3,2` do Sub-Zero!).
  4. `OVERHEAD_STRIKE`: **`+33.7%` líquido** (`66.5%` causado vs `32.8%` tomado).
  5. `DASH_FORWARD`: **`+6.5%` líquido** (`61.7%` causado vs `55.2%` tomado).
  6. `HELLPORT_AMP_COMBO` (`+4.9%`) e `COMBO_112` (`+1.7%`).
- **Os ralos que tiraram `-567%` de HP líquido em 1,536 steps:**
  - `COMBO_F34` (`172x`): **`-184.3%`** (`8/172` = só `4.6%` de acerto!).
  - `BACK_PUNCH` (`103x`): **`-148.4%`**.
  - `COMBO_B14` (`78x`): **`-121.4%`** (14f lento demais; estava sendo forçado pelo `counter_punish_next` após defesa!).
  - `BACK_KICK` (`-58.3%`), `JUMP_BACK` (`-54.7%`), `FATAL_BLOW` desperdiçado com `HP > 30%` (`-29.4%`), `SWEEP` (`-14.7%`, `0/14`), `THROW` (`-14.5%`, `0/12`).

### Ajustes Aplicados para o Ciclo #11 (Validados com `ruff` e `38/38 pytest`)
1. **Expurgo dos 5 maiores ralos de dano** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py):
   - Rebaixados `COMBO_F34` (`+2.2 -> -0.7/-0.8`), `BACK_PUNCH` (`+1.5 -> -1.2`), `COMBO_B14` (`+1.3 -> -1.2`), `BACK_KICK` (`-2.2`) e `JUMP_BACK` (`-3.2`).
2. **Elevação dos vencedores reais:**
   - `JUMPKICK_COMBO` invertido de `-1.2` para **`+1.8..+2.0`** em longo/médio alcance (pular Ice Ball e guarda baixa).
   - `LOW_MIXUP` (`+2.3..+2.8`), `COMBO_112` (`+2.3..+3.0`), `OVERHEAD_STRIKE` (`+1.0..+1.3`), `DASH_FORWARD` (`+1.5..+2.2`) e `HELLPORT_AMP_COMBO` (`+2.0` longe `>0.45`).
3. **Bloqueio e Punish Inteligentes em [loop.py](../gaimer/orchestrator/loop.py):**
   - Guarda padrão inicial alterada de `BLOCK_LOW` para **`BLOCK_HIGH`** (metade do vazamento contra os Overheads do Sub-Zero; continua alternando automaticamente para `BLOCK_LOW` se tomar Slide/Low `>=4%`).
   - Contra-ataque pós-bloqueio (`counter_punish_next`) agora dispara `LOW_MIXUP` / `COMBO_112` / `JUMPKICK_COMBO` em vez do lento `COMBO_B14`.
   - `FATAL_BLOW` e `SPECIAL_COMBO` banidos da roleta quando indisponíveis (`FATAL_BLOW` só liberado com `P1_HP <= 31%` e `dist <= 0.42`).


---

## Ciclo #11 (`336 steps`) -> Correção de Excesso de Guarda + Infra Noturna Infinita (`--steps 0`, Ciclo #12)

### Leituras Empíricas do Ciclo #11 (`task-1210`)
- **O que funcionou:** `LOW_MIXUP` voltou a bater combo limpo de **`32.8%`** + **`27.1%`**, `COMBO_112` conectou `4/13`, e a entropia ficou saudável em `2.02–2.36`.
- **O que travou o ritmo ofensivo em 240–336 steps:**
  1. **`BLOCK_HIGH` virou 44% da luta (`106/240` passos!)** porque ficou com viés alto nas posturas ofensivas (`+1.0`) somado ao bloco contínuo de `3` passos — Scorpion segurou guarda demais e tomou misturas de Slide/Low (`BLOCK_LOW` vazou `41.7%` em 12 passos).
  2. **`JUMPKICK_COMBO` em distância média levou anti-aéreo (`-59%`)** no screenshot (`121.68 / 3 GOLPES` do Sub-Zero em `logs/last_fight_overlay.png`).

### Upgrade Noturno Aplicado e Commitado (Ciclo #12 — `39/39 pytest` + `ruff` limpo)
1. **Ritmo Pro-Player calibrado** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py):
   - Guarda normalizada (`BLOCK_HIGH`/`BLOCK_LOW` em `+0.4..+0.7` nas posturas de ataque; `block_commit_steps = 2` para segurar strings rápidas sem engessar).
   - `JUMPKICK_COMBO` confinado estritamente ao alcance longo **`> 0.39`** (`+1.8` sobre *Ice Ball*; `-1.6` no médio/curto para eliminar anti-aéreos).
   - Pressão contínua restaurada no trio vencedor (`COMBO_112` + `LOW_MIXUP` + `DASH_FORWARD` + `COMBO_F34` moderado no médio alcance + `OVERHEAD_STRIKE` raro + `HELLPORT_AMP_COMBO` `>0.45`).
2. **Modo Infinito (`--steps 0`):** `run_live_agent` agora executa sem limite de passos até interrupção manual, salvando `best.pt` monotonicamente e `opponent_study.json` a cada atualização PPO.
3. **Recuperação Automática de Pause / Menu** em [steam_launcher.py](../gaimer/orchestrator/steam_launcher.py) e [loop.py](../gaimer/orchestrator/loop.py):
   - Se o jogo cair em Pause / Lista de Golpes / Menu (`MatchPhase.MENU`), combina `MenuNavigator` (`start`/`bk`/`fk`) com ciclo determinístico **`Start` -> `Bolinha (bk)` -> `Esc` -> `Confirmar (fk)`** (validado em novo teste unitário `test_menu_recovery_cycles_start_circle_and_confirm`).
4. **Detecção e Carimbo de Hora de `FLAWLESS VICTORY` (`logs/flawless_history.jsonl`):**
   - Registra data e hora exatas (`YYYY-MM-DD HH:MM:SS`) sempre que Scorpion zera a barra do Sub-Zero (`>=85% -> <=3%` em Modo Treino com barra renovada ou vitória real em round) tomando `<= 1.5%` (`P1 >= 98%`).
5. **Documentação completa atualizada no [README.md](../README.md) e commitada no Git.**

### Leituras Iniciais do Ciclo #12 Ao Vivo (`steps 1..997` — `task-1286`) -> Ciclo #13 (Anti-Slide & Jump-In)
- **Placar observado:** **3 Vitórias – 2 Derrotas** até o step `997` (`ent = 1.01..2.52`, pico `ML #16 +11.56` e `ML #15 +10.62`, **`hit_rate = 16%–18%`**).
- **Maiores vencedores comprovados em 828–997 steps:**
  - `UPPERCUT` (`D+2`): **`+15.4%` líquido** (`5/27`, contra-ataque/anti-aéreo brutal).
  - `JUMP_FORWARD`: **`+8.2%` líquido** (só `2.6%` tomado em 21 pulos — **pula por cima do Slide e da Ice Ball do Sub-Zero sem tomar `-107%`!**).
  - `THROW`: **`+8.0%` líquido** (`2/10 = 20%` quando quebra guarda de perto).
  - `LOW_MIXUP` (`F+4,2,3`): **`+3.7%` líquido** (`20/75 = 26.7%` de acerto).
  - `COMBO_112` (`1,1,2` - 7f): **`+2.4%` líquido**.
- **Os 3 maiores vazamentos eliminados no Ciclo #13:**
  1. `DASH_FORWARD` (`-62.9%`) + `WALK_FORWARD` (`-44.1%`) = **`-107.0%`** avançando desprotegido no chão direto no Slide/Ice Ball.
  2. `COMBO_F34` (`-60.8%`) + `COMBO_B14` (`-57.6%`) = **`-118.4%`** interrompidos por pokes de 6–7f do Sub-Zero.
  3. `HELLPORT_AMP_COMBO` (`-30.2%`) e `FATAL_BLOW` cru na guarda (`-27.0%`).

### Ajustes Aplicados no Ciclo #13 (em execução contínua `--steps 0`)
1. **Substituição de avanço vulnerável por `JUMP_FORWARD` (`>0.34`, `+1.9`) + pressão de `F+4` (`LOW_MIXUP`):** rebaixados `DASH_FORWARD`, `WALK_FORWARD`, `COMBO_F34` e `COMBO_B14` em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py).
2. **`HELLPORT_AMP_COMBO` restrito a tela cheia (`> 0.52`)** e **`FATAL_BLOW` permitido APENAS em hit-confirm / contra-ataque (`combo_follow_steps > 0` ou `counter_punish_next`, `P1_HP <= 31%`, `dist <= 0.34`)** para nunca mais bater na guarda.
3. **`UPPERCUT (+1.4..+1.6)` e `THROW` em quebra de guarda (`<= 0.17`, `+0.8`) elevados** no núcleo ofensivo com `COMBO_112` e `LOW_MIXUP`.


---

## Ciclo #13 Completo (`2,892 steps`, Placar `5 Vitórias – 1 Derrota`, `83% Win Rate`!) -> Refino Anti-Spam de Pulo (Ciclo #14)

### Resultados Empíricos em `2,892 steps` (`task-1323`)
- **Placar contra Sub-Zero (Muito Difícil):** **5 Vitórias (`#1..#5`) – 1 Derrota (`#6`)**, com **`2.219,6%` de dano causado** (`hit_rate` subiu para **`19,2%`**, derrubando a guarda da CPU para **`80,8%`**!).
- **Recuperação automática de Pause comprovada ao vivo:** em `ML #70 -> PAUSE/MENU #3`, o loop retomou a luta sozinho via `Start/B/Esc` e seguiu até `ML #82`.
- **`FATAL_BLOW` pós-confirm:** `0.0%` de dano tomado em `3` usos (fim dos punishes por soltar no neutro!).
- **Ranking líquido real no `opponent_study.json` (atribuição 1:1 de combo pós-golpe):**
  1. `UPPERCUT` (`D+2`): **`+282,7%` líquido** (`526,8%` vs `244,1%`, `34` acertos)
  2. `OVERHEAD_STRIKE` (`B+2`): **`+238,2%` líquido** (`362,9%` vs `124,7%`, `21,6%` de acerto)
  3. `COMBO_112` (`1,1,2` - 7f): **`+156,5%` líquido** (`360,8%` vs `204,3%`, `24,6%` de acerto)
  4. `THROW` (`LB`): **`+112,9%` líquido** (**`30,0%` de acerto**, `6/20`!)
  5. `FRONT_KICK` (`3`): **`+79,2%` líquido**, `0,0%` tomado!
  6. `COMBO_F34` (moderado): **`+58,6%` líquido** (`103,3%` vs `44,7%`)
  7. `COMBO_212` (`2,1,2`): **`+42,8%` líquido** (**`37,5%` de acerto**, `0,0%` tomado, `#1 EMA = 0,1801`!)
  8. `HELLPORT_AMP_COMBO`: **`+39,0%` líquido** (`5/24`)
  9. `LOW_MIXUP` (`F+4,2,3`): **`+12,4%` líquido** (`381,7%` causado em `36` acertos)
- **Vazamento que separou o `5–1` do Flawless:**
  - `JUMP_FORWARD` sem penalidade de repetição disparou **`869` vezes (`30%` dos steps!)**, levando **`-451,4%`** em anti-aéreos.
  - `DASH_FORWARD (-81,8%)`, `WALK_FORWARD (-43,5%)`, `SPEAR_COMBO (-38,0%)`, `SPEAR_AMP_COMBO (-31,3%)`, `SPECIAL_PROJECTILE (-23,4%)` e `ROLL_ESCAPE (-21,7%)`.

### Ajustes Aplicados para o Ciclo #14 (`--steps 0`)
1. **Fim do spam de `JUMP_FORWARD`** em [loop.py](../gaimer/orchestrator/loop.py) e [coach.py](../gaimer/orchestrator/coach.py):
   - Incluído em `recent_attacks` e `recent_punished` (`-2.4` / `-1.8`), limitado a **`> 0.37` (`+0.9`)** e rebaixado no médio/curto (`-1.4` / `-1.8`).
2. **Corte dos golpes de saldo negativo em neutro:** `DASH_FORWARD` (`-2.6`), `ROLL_ESCAPE` (`-2.0`), `SPEAR_COMBO`/`SPEAR_AMP_COMBO`/`SPECIAL_PROJECTILE` removidos do neutro (`-2.2..-3.5`; `SPEAR_AMP_COMBO` só como extensor pós-hit!).
3. **Promoção dos vencedores de alta precisão:** `COMBO_212` liberado (`+0.2..+0.6` e `-0.4` base vs `-2.0`), `FRONT_KICK (+0.3)`, `THROW (+1.2` com `dist <= 0.18` em quebra de guarda), `OVERHEAD_STRIKE (+1.0)` e **`block_commit_steps = 3`** restaurado para segurar strings completas sem aumentar frequência de guarda passiva.


---

## Ciclo #14 Completo (`2,628 steps`, Placar `4 Vitórias – 1 Derrota`, `80% Win Rate`!) -> Corte de Over-Spam em D+2 e B+2 (Ciclo #15)

### Descobertas Empíricas em `2,628 steps` (`task-1353`)
- **Placar contra Sub-Zero (Muito Difícil):** **4 Vitórias (`#1`, `#2`, `#3`, `#5`) – 1 Derrota (`#4`)**, com picos de PPO históricos (**`ML #73 +26,03`**, **`ML #54 +13,98`**, **`ML #72 +12,45`**), entropia sólida **`2,01–2,09` no PPO `#75`** e combo **`168.13 / 4 GOLPES` ("Banido 2,1,2")** deixando P2 em `9% HP` com Scorpion em `90% HP` em `logs/last_fight_overlay.png`!
- **O corte do spam de `JUMP_FORWARD` funcionou perfeitamente:** caiu de `869x (-451,4%)` para `113x (-28,6%)` — ganho líquido de **+422,8% na defesa**!
- **Maiores vencedores reais no `opponent_study.json` e `session_latest.jsonl`:**
  - `COMBO_112` (`1,1,2` - 7f): **`+114,8%`** no tracker (`276,6%` vs `161,8%`, **`+87,6%` no session_latest**, `32/119 = 26,9%`).
  - `FRONT_KICK` (`3`): **`+88,8%`** (`125,0%` vs `36,2%`, **`+84,5%` no session_latest**).
  - `COMBO_212` (`2,1,2` "Banido"): **`50,0%` de acerto (`7/14`)**, **`+45,4%`** (`48,2%` vs `2,8%` tomado!).
  - `SWEEP` (raro): **`+38,2%`** (`5/31`), `JUMPKICK_COMBO`: **`+31,3%` (`42,9%`)**, `COMBO_F34`: **`+31,8%`**, `BACK_KICK`: **`+48,7%` (0% tomado)**, `THROW`: **`+10,0%`** e `LOW_MIXUP`: **`+14,2%` (`50/245`)**.
  - `BLOCK_LOW` segurou **`604` defesas** com média de apenas `0,29%`/bloqueio (`176,7%` tomado vs `240,4%` do `BLOCK_HIGH`).
- **Únicos 2 excessos corrigidos agora para o Ciclo #15:**
  1. `OVERHEAD_STRIKE` (`B+2` 22f) subiu para `135` usos e virou **`-108,5%`** (`9/124 = 7,3%` quando previsível). Rebaixado de `+1.0 -> +0.3` para voltar à faixa surpresa de 25–37%.
  2. `UPPERCUT` (`D+2`, `-21` na guarda) subiu para `145` usos e tomou **`-204,7%`** em punishes bloqueados (`-96,4%`). Ajustado de `+1.5 -> +0.4/+0.5`.

### Ajustes Aplicados no Ciclo #15 (`--steps 0`)
- Elevados **`COMBO_212` (`+1.0/+1.1`, neutro `+0.2` vs `-0.4`)**, **`FRONT_KICK` (`+0.9/+1.0`)**, **`COMBO_112` (`+2.6..+3.1`)**, **`LOW_MIXUP` (`+2.5..+2.8`)**, **`JUMPKICK_COMBO` (`+0.8` `>0.46`)** e **`BLOCK_LOW` (`+0.8`)** sobre `BLOCK_HIGH` (`+0.5`), enquanto `UPPERCUT (+0.4/+0.5)` e `OVERHEAD_STRIKE (+0.3)` voltam para frequência tática sem spam.


---

## Ciclo #15 Completo (`3,072 steps`, Placar `3 Vitórias – 5 Derrotas`) -> Fim da Guarda Passiva de 49% (Ciclo #16)

### Diagnóstico Científico em `3,072 steps` (`task-1377`)
- **O que confirmou acerto total:**
  - Dosar **`OVERHEAD_STRIKE` (`B+2`)** em `+0.3` reverteu de `-108,5%` para **`+68,4%` líquido (`20/117` acertos)** no `opponent_study.json`!
  - **`COMBO_212`** seguiu invicto (**`+35,2%`, `26,1%` de acerto**), junto a **`BACK_KICK (+40,8%)`**, **`JUMPKICK_COMBO (+21,6% | 40% acerto)`**, **`COMBO_112 (+19,9% | 33/151)`** e **`JUMP_FORWARD` (`0,08%`/pulo tomado)**!
- **Por que o placar caiu para `3–5` (e `hit_rate` baixou para `14,6%`):**
  1. **Armadilha da tartaruga (`49,4%` da luta segurando guarda!):** `BLOCK_LOW (798x) + BLOCK_HIGH (720x) = 1.518` de `3.072` passos em defesa passiva! Com `block_commit_steps = 3` + viés alto de guarda, Sub-Zero avançava livre e quebrava a defesa (`-615%` tomados bloqueando!).
  2. **Punição severa nos 3 exageros do Ciclo #15:** `THROW (-102,9%, 0/38)`, `FRONT_KICK (-83,1%, ema=-0,1378)` e spam de `LOW_MIXUP` (`315x = -115,2%`).

### Ajustes Aplicados para o Ciclo #16 (`--steps 0`)
1. **Corte da guarda passiva para ritmo Pro-Player (~20–25%)** em [loop.py](../gaimer/orchestrator/loop.py) e [coach.py](../gaimer/orchestrator/coach.py):
   - **`block_commit_steps = 1`** (defesa reativa de 1 passo limpo antes do `counter_punish_next`) + **`block_streak >= 2`** já proíbe repetir bloqueio passivo em sequência; viés base de `BLOCK_LOW`/`BLOCK_HIGH` zerado para `+0.1`/`0.0` nas posturas de ataque.
2. **Expurgo de `THROW` e `FRONT_KICK`:** rebaixados (`-1.8..-3.2` e `-0.8..-1.4`), e `LOW_MIXUP` moderado (`+2.7 -> +2.2`) para não passar de ~7% dos golpes.
3. **Quarteto Invicto elevado:** **`COMBO_112 (+3.0/+3.1)`**, **`COMBO_212 (+1.5)`**, **`UPPERCUT (+0.9)`**, **`BACK_KICK (+0.6)`**, **`OVERHEAD_STRIKE (+0.4)`**, **`JUMP_FORWARD (>0.36, +1.3)`** e **`JUMPKICK_COMBO (>0.42, +1.2)`**.


---

## Ciclo #16 (`2,184 steps`, Recorde Histórico PPO `+28,90` no `ML #61`!) -> Equilíbrio Ouro de 2 Passos na Guarda (Ciclo #17)

### Resultados Observados (`task-1401`)
- **Novo Recorde Histórico de `best.pt`:** **`ML Aprendizado #61: rew = +28,90`** (`ent = 2,18`, placar **3 Vitórias – 2 Derrotas**, com `Round #1` somando **`727%` de dano causado vs `614%` tomado** e `Round #5` vencido em `P1=100% vs P2=0%`)!
- **Sequência explosiva registrada no log:** `OVERHEAD_STRIKE 29,3%` -> `LOW_MIXUP 32,8%` -> `OVERHEAD_STRIKE 28,2%` + **`Banido (Y, X)`** (`last_fight_overlay.png`).
- **A trava anti-tartaruga reduziu o vazamento na defesa em 4x:** bloqueios caíram de `49,4%` -> **`27,8%`** da luta (`608/2.184`) e o dano tomado defendendo despencou de `-615%` -> **`-155%`** (`0,25%`/step no `BLOCK_LOW`, `+41,2%` no `session_latest.jsonl`)!
- **Campeões do Ciclo #16 (`opponent_study.json`):**
  - `COMBO_212`: **`+51,0%`** (`128,4%` vs `77,4%`).
  - `OVERHEAD_STRIKE` (`B+2`): **`+37,1%`** (`211,7%` vs `174,6%`, `#1 EMA = +0,2042`).
  - `LOW_MIXUP` (`F+4,2,3`): **`+29,9%`** (`434,9%` vs `405,0%`, `#2 EMA = +0,1051`, `46` acertos).
  - `FRONT_KICK` (baixo volume): **`+32,0%` (0% tomado)** e `COMBO_B14`: **`+16,9%`**.
- **Por que `COMBO_112` levou contra-ataque (`-140,3%`) e o ajuste cirúrgico do Ciclo #17:**
  - Com `block_commit_steps = 1` (~65–90ms), Scorpion bloqueou o **1º golpe** da string do Sub-Zero e soltou `COMBO_112` direto no **2º/3º hit** da string inimiga!
  - Soma-se `BACK_KICK (-67,7%)`, `COMBO_F34 (-64,7%)` e `SPEAR_AMP/COMBO (-69,5%)`.

### Ajustes Aplicados no Ciclo #17 (`--steps 0`)
1. **Ponto ótimo de defesa (`Goldilocks 2-step`):** **`block_commit_steps = 2`** (segura o 1º e 2º hits da string antes de punir) **mantendo `block_streak >= 2`** + viés base baixo (`+0.1/+0.2`) para impedir volta à tartaruga de 49%.
2. **Corte de `BACK_KICK (-0.4/-0.8)`, `COMBO_F34 (-0.6/-0.9)` e `SPEAR` no neutro (`-2.6..-3.5`)**, enquanto **`COMBO_212` sobe para `+1.5/+1.8`** junto de `LOW_MIXUP (+2.5)` e `COMBO_112 (+2.9)`.


---

## Ciclo #17 (`2,592 steps`, `+753,3%` Líquido nas 8 Armas Principais!) -> Lapidação do Ciclo #18

### Leituras Empíricas em `2,592 steps` (`task-1425`)
- **Volume ofensivo recorde quase empatando o placar bruto global (`2.011,2%` causado vs `2.142,7%` tomado; Round #2 maratona somou `+1.093%` causado vs `+1.078%` tomado!)**, com `hit_rate` de volta a **`17%`** e `ent = 2,23` sem nenhum colapso até `ML #74`.
- **8 armas com saldo líquido positivo simultâneo no `opponent_study.json` (total `+753,3%`!):**
  1. `OVERHEAD_STRIKE` (`B+2`): **`+195,8%`** (`331,2%` vs `135,4%`, `26` acertos)
  2. `LOW_MIXUP` (`F+4,2,3`): **`+143,1%`** (`688,6%` vs `545,5%`, `50` acertos)
  3. `UPPERCUT` (`D+2`): **`+136,3%`** (`238,0%` vs `101,7%`, `23` acertos)
  4. `COMBO_112` (`1,1,2` - 7f): **`+96,5%`** (`289,3%` vs `192,8%`, `38/145 = 26,2%`)
  5. `BACK_KICK` (`B+3`): **`+87,0%`** (`123,6%` vs `36,6%`)
  6. `FRONT_KICK` (`3`): **`+47,4%`** (`72,9%` vs `25,5%`)
  7. `SPECIAL_PROJECTILE` (`>0.48`): **`+25,1%`** (`25,4%` vs `0,3%`!)
  8. `JUMPKICK_COMBO` (`>0.41`): **`+22,1%`** (`58,3%` vs `36,2%`)
- **Únicos 4 gargalos que ainda seguraram `-253%`:**
  - `WALK_FORWARD` desprotegido (`228x = -100,5%` em `session_latest.jsonl`, `123,7%` tomado sem acertar nada).
  - `COMBO_F34 (-67,2%)` + `HELLPORT_AMP_COMBO (-34,3%)`.
  - `COMBO_212` no neutro (`13f` alto -> `-42,2%` quando usado `66x` fora de hit-confirm).
  - `FATAL_BLOW` pós-bloqueio (`0/7`, `-43,7%`).

### Ajustes Aplicados no Ciclo #18 (`--steps 0`)
1. **`FATAL_BLOW` agora é estritamente hit-confirm puro:** só liberado quando `combo_follow_steps > 0` (`dmg_dealt >= 2%` confirmado), `P1_HP <= 31%` e `dist <= 0.32` (removido `counter_punish_next` que ainda batia na guarda!).
2. **`COMBO_212` volta para reserva hit-confirm (`-1.0` no neutro, `+3.2` em `combo_follow_steps > 0`)** onde converte ~50% sem ser punido.
3. **Corte de `WALK_FORWARD (-1.4..-2.0)`, `COMBO_F34 (-1.2..-1.6)` e `HELLPORT_AMP_COMBO (>0.56)`**, elevando o núcleo `+753%` (`COMBO_112`, `LOW_MIXUP`, `UPPERCUT`, `OVERHEAD_STRIKE`, `BACK_KICK`, `JUMPKICK_COMBO >0.41` e `SPECIAL_PROJECTILE >0.48`) e priorizando `BLOCK_HIGH (+0.4)` sobre `BLOCK_LOW (+0.2)` (`BLOCK_HIGH` fechou com `+54,3%` líquidos no `session_latest`).


---

## Ciclo #18 (`2,304 steps`, Sub-Zero usando Bloqueio Perfeito!) -> Rotação Ampla de 7 Golpes (Ciclo #19)

### Descobertas Críticas do Ciclo #18 (`task-1449`)
- **`ML Aprendizado #65: rew = +28,23 | ent = 2,52`** (`Round #8` vencido `P1=64% vs P2=0%`; `Round #3` vencido).
- **Novos destaques invictos no `2,304 steps`:**
  - `JUMPKICK_COMBO`: **`+69,7%`** (`104,2%` vs `34,6%`, **`#1 EMA = +0,2699`**!).
  - `UPPERCUT` (`D+2`): **`+90,1%` no tracker (`248,0%` vs `157,9%`)**.
  - `COMBO_212` (baixa frequência): **`4/8 = 50%`, `38,3%` vs `0,0%` tomado (`+38,2%`)**.
  - `COMBO_B14`: **`+30,8%` (`51,6%` vs `20,8%`, `33%` de acerto!)**.
  - `TELEPORT_STRIKE`: **`+25,6%`** (`31,4%` vs `5,8%`).
  - **`FATAL_BLOW` hit-confirm puro:** **`0,0%` tomado**!
- **Descoberta no screenshot (`logs/last_fight_overlay.png`) — O CPU no Muito Difícil fez `Bloqueio Perfeito` + `0.45 BAIXO`:**
  1. Ao estreitar o ataque demais em `LOW_MIXUP (278x = -138,9%)` + `OVERHEAD_STRIKE (155x = -70,4%)` e liberar `BACK_KICK (97x = 1/84 = -127,6%)` + `SPECIAL_PROJECTILE (82x = -95,5%)`, a CPU antecipou e encaixou *Bloqueio Perfeito* + puniu Lança/B+3 com **`-223,1%`** perdidos só nesses dois!
  2. `BLOCK_LOW (-42,4%)` superou `BLOCK_HIGH (-122,1%)` por defender `0.45 BAIXO` / Slide.

### Ajustes Aplicados no Ciclo #19 (`--steps 0`)
1. **Expurgo de `BACK_KICK (-1.6/-2.6)` e `SPECIAL_PROJECTILE (-2.6..-3.4)`** para eliminar os **`-223%`** desperdiçados.
2. **Rotação anti-*Bloqueio Perfeito* em 7 ferramentas equilibradas (`recent_attacks` ampliado para `maxlen = 8`!)** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py):
   - **`COMBO_112 (+2.3/+2.7)`**, **`LOW_MIXUP (+2.0/+2.2)`**, **`UPPERCUT (+1.1/+1.2)`**, **`COMBO_B14 (+0.8/+0.9)`**, **`COMBO_212 (+0.8/+1.0)`**, **`OVERHEAD_STRIKE (+0.3` surpresa)** e **`JUMPKICK_COMBO (+1.6` `>0.40`)**.
3. **Retorno de `preferred_block = BLOCK_LOW`** (`+0.5/+0.6`) com `block_commit_steps = 2` e alternância automática para `BLOCK_HIGH` contra overheads.


---

## Ciclo #19 (`2,388 steps`) -> Prova de Guarda Alta (`0,28%/bloq` vs `0,60%`) + Corte de B14/Roll (Ciclo #20)

### Descobertas Empíricas em `2,388 steps` (`task-1477`)
- **`hit_rate` recuperado de `12% -> 16%`** (`opp_block_rate` caiu para `84%`), **zerando os *Bloqueios Perfeitos* do Sub-Zero** graças à rotação ampla `recent_attacks(maxlen=8)` (`Round #1` venceu `P1=88% vs P2=1%`; `Round #5` venceu `P1=87% vs P2=0%`; [last_fight_overlay.png](../logs/last_fight_overlay.png) mostrou `30.00 BAIXO` derrubando P2 para `28%`).
- **Prova estatística em 5.000+ steps (`Ciclo #17` + `Ciclo #19`):**
  - **`BLOCK_HIGH` (`521` guardas):** **`+73,5%` no session**, tomando só **`146,8%` (`0,28%`/step)**!
  - **`BLOCK_LOW` (`545` guardas):** `-157,2%`, tomando **`325,3%` (`0,60%`/step — mais que o dobro de dano por guarda contra `F+2` e `B+3,2` Overheads do Sub-Zero!)**!
- **Top vencedores no `opponent_study.json` e `session_latest.jsonl`:**
  - `UPPERCUT` (`+46,4%`), `BACK_PUNCH` (`+36,4%`), `JUMPKICK_COMBO` (`+35,9%`), `BACK_KICK` (`+35,0%`), `COMBO_212` (`+34,0%`, `33%` acerto), `OVERHEAD_STRIKE` (`+32,5%`), `COMBO_F34` (`+31,8%`) e `FRONT_KICK` (`+25,1%`).
- **Únicos vazamentos expurgados para o Ciclo #20:**
  1. `COMBO_B14` lento (`14f`): `111` tentativas = **`-101,4%`** (`-205,7%` tomado).
  2. `TELEPORT_STRIKE (-50,2%)`, `ROLL_ESCAPE (-42,3%)` e `THROW (-34,1%)`.

### Ajustes Aplicados no Ciclo #20 (`--steps 0`)
1. **`preferred_block = BLOCK_HIGH` padrão** com viés **`BLOCK_HIGH (+0.6) > BLOCK_LOW (+0.1)`** (economia estimada de ~180% HP a cada 2.400 steps mantendo troca automática contra Slide).
2. **Expurgo de `COMBO_B14 (-1.6)`, `ROLL_ESCAPE (-3.0/-3.2)`, `TELEPORT_STRIKE (-3.0/-3.2)` e `THROW (-2.6/-3.2)`**.
3. **Rotação mantida ampla nos campeões do Ciclo #19:** `COMBO_112`, `LOW_MIXUP`, `UPPERCUT`, `COMBO_212`, `OVERHEAD_STRIKE`, `FRONT_KICK`, `COMBO_F34` leve e `JUMPKICK_COMBO (>0.40)`.


---

## Ciclo #20 (`2,652 steps`, `HELLPORT_AMP 44,4%` & 4 Armas > `+80%`!) -> Corte Cirúrgico de `D+2 / FK / BP / F34` (Ciclo #21)

### Resultados Empíricos em `2,652 steps` (`task-1501`)
- **Zero colapso de entropia (`ent = 2,03` no PPO `#76`)** e bloqueios **ambos positivos no session (`BLOCK_LOW +30,2%`, `BLOCK_HIGH +27,3%`)**; [last_fight_overlay.png](../logs/last_fight_overlay.png) mostrou Scorpion estilhaçando a armadura de gelo do Sub-Zero (`58.50 3 GOLPES`).
- **Os 4 grandes destaques do Ciclo #20 (`opponent_study.json`):**
  1. `OVERHEAD_STRIKE` (`B+2`): **`+116,2%`** (`288,7%` vs `172,5%`, `26/137`)
  2. `JUMPKICK_COMBO` (`>0.40`): **`+110,8%`** (`240,0%` vs `129,2%`, **`#1 EMA = +0,0960`**!)
  3. `COMBO_212` (`2,1,2`): **`+83,3%`** (`102,9%` vs `19,6%`, **`31,4%` de acerto!**)
  4. `HELLPORT_AMP_COMBO` (`>0.55`): **`+80,5%`** (`106,7%` vs `26,2%`, **`44,4%` de acerto (`8/18`)!**)
- **Os 4 ralos que custaram `-345%` de saldo (`-131` de margem total):**
  1. `UPPERCUT` (`161` usos -> **`-140,9%`** no `session_latest`, `-236,9%` tomado por repetição).
  2. `FRONT_KICK` (`85` usos -> **`-89,2%`**, só `4,3%` de acerto no tracker).
  3. `COMBO_F34` (`110` usos -> **`-67,2%`**) e `BACK_PUNCH` (`79` usos -> **`-47,7%`**).

### Ajustes Aplicados no Ciclo #21 (`--steps 0`)
1. **Corte dos `-345%` de desperdício:** `UPPERCUT` dosado (`+1.2 -> +0.3`), `FRONT_KICK (-1.6)`, `BACK_PUNCH (-1.6)` e `COMBO_F34 (-1.2..-1.8)` em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py).
2. **`HELLPORT_AMP_COMBO` expandido para `> 0.50` (`+1.2`)** após bater **`44,4%`** de acerto, ao lado de `JUMPKICK_COMBO (>0.40, +1.5)`, `COMBO_212 (+1.1/+1.2)`, `OVERHEAD_STRIKE (+0.6)`, `COMBO_112 (+2.5/+2.8)` e `LOW_MIXUP (+2.3/+2.4)`.
3. **Viés base de guarda equalizado (`BLOCK_HIGH +0.3`, `BLOCK_LOW +0.3`)** para a alternância dinâmica de `preferred_block` seguir o padrão real do round sem forçar `2:1` em nenhuma direção (`BLOCK_LOW` só sofreu `0,21%`/step quando rotacionado com `BLOCK_HIGH`).


---

## Ciclo #21 Ao Vivo (`2,340+ steps` — `task-1523` em Sequência Quente de 12 PPOs Positivos!)

### Leituras Empíricas em `2,340 steps` (`04:21`)
- **Sequência histórica de 12 updates PPO consecutivos positivos (`ML #53..#65`):** **`+25,16 | +4,85 | +1,73 | +11,83 | +23,48 | +1,14 | +12,28 | +12,83 | +28,42 | +1,90 | +11,76 | +8,05`** (`ent = 1,45–1,99`).
- **Taxa de acerto voltou a `17,8%`** (`opp_block_rate = 82,2%`), com `[last_fight_overlay.png](../logs/last_fight_overlay.png)` flagrando **`P1=100% HP vs P2=35%`** (quase Flawless ao vivo!), placar global encostado (`1.835,1%` vs `1.979,3%`) e `[PAUSE/MENU #3]` recuperado sozinho sem parar o treino.
- **Arsenal vencedor no `opponent_study.json`:**
  - `LOW_MIXUP`: **`+180,4%` líquido** (`589,3%` vs `408,9%`, `52/224 = 23,2%` de acerto)
  - `JUMPKICK_COMBO`: **`+148,6%` líquido** (`254,3%` vs `105,7%`, **`+141,9%` no session**)
  - `COMBO_F34` (raro/moderado): **`+67,5%` líquido** (`83,3%` vs `15,8%`)
  - `BACK_PUNCH`: **`+48,6%` líquido**, `FRONT_KICK`: **`+44,1%` líquido**, `COMBO_B14`: **`+41,0%` líquido** (`#2 EMA = 0,1326`)
  - **`SPEAR_AMP_COMBO` (extensor pós-hit): `62,5%` de acerto (`5/8`, `+36,5%`!)**
  - `OVERHEAD_STRIKE` (`+29,0%`), `UPPERCUT` (`+20,1%`), `FATAL_BLOW` (`0,0%` tomado) e **`BLOCK_LOW (+100,4%` no session)**.
- **Decisão tática (`04:22`):** manter `task-1523` rodando continuamente sem reiniciar o otimizador PPO durante essa curva ascendente de 12 updates positivos, acumulando amostra até a checagem de `04:33`.


---

## Ciclo #21 Completo (`5,496 steps`, Recorde Histórico PPO `+32,68` no `ML #139`, `99,8%` Paridade de Dano!) -> Zero Golpes Altos no Neutro (Ciclo #22)

### Resultados Históricos em `5,496 steps` (`155` Updates PPO — `task-1523`)
- **Novo Recorde Histórico Absoluto em `checkpoints/mk11/best.pt`: `ML #139 rew = +32,68` (`ent = 1,36`)** — superando todos os ciclos anteriores (`+28,90`, `+28,42`, `+26,21`).
- **Paridade quase 1:1 contra Sub-Zero Muito Difícil ao longo de 43 barras de vida:** **`4.336,0%` causado vs `4.344,6%` tomado (`99,8%` de equilíbrio bruto!)**, com **`hit_rate = 17,7%`**, `Round #14` vencido em **`P1=100% vs P2=1%`** e `Round #8` causando `791%` vs `456%`.
- **Descoberta decisiva de Frame Data em 2.207 ataques (`opponent_study.json`) — Golpes Médios/Baixos/Overheads (+1.467,3%) vs Golpes Altos Abaixáveis (-435,8%):**
  1. **Os 8 vencedores indesviáveis (Médio / Baixo / Overhead / Aéreo = `+1.467,3%` líquido no tracker):**
     - `LOW_MIXUP` (`F+4,2,3`, Low): **`+732,4%`** (`1.578,3%` vs `845,9%`, `136/564 = 24,1%`!)
     - `JUMPKICK_COMBO`: **`+285,6%`** (`540,5%` vs `254,9%`)
     - `BACK_KICK` (`B+3`, Low): **`+157,5%`** (`190,1%` vs `32,6%`, `#2 EMA = 0,1410`)
     - `FRONT_KICK` (`3`): **`+90,4%`** (`118,4%` vs `28,0%`, `#1 EMA = 0,1892`)
     - `COMBO_B14` (`B+1,4,1`, Low): **`+76,7%`** (`153,7%` vs `77,0%`)
     - `OVERHEAD_STRIKE` (`B+2`, Overhead): **`+74,7%`** (`410,8%` vs `336,1%`)
     - `COMBO_F34` (`F+3,4`, Mid): **`+50,4%`** (`152,6%` vs `102,2%`)
     - `SPEAR_COMBO (+37,2%)`, `THROW (+29,1%)`, `SPEAR_AMP_COMBO (+26,1%)` e **`FATAL_BLOW` hit-confirm (`0,0%` tomado em 10 usos!)**
  2. **Os únicos 3 golpes negativos no neutro — TODOS ataques ALTOS que o Sub-Zero abaixa e pune:**
     - `UPPERCUT` (`D+2` Alto): **`-120,4%` (`-230,1%` no `session_latest`)**.
     - `COMBO_112` (`1` Alto): **`-68,7%` (`-380%` punido no `ML #155`!)**.
     - `COMBO_212` (`2` Alto): **`-70,4%`** quando aberto no neutro (vs `50%` quando usado só após *hit-confirm*!).
     - + `WALK_FORWARD` desprotegido (`-95,9%`).

### Upgrade Pro-Player Aplicado no Ciclo #22 (`--steps 0`)
- **Zero Aberturas Altas Abaixáveis no Neutro** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py):
  - **`LOW_MIXUP (+2.5..+2.7)`**, **`BACK_KICK (+1.1/+1.2)`**, **`FRONT_KICK (+1.0/+1.1)`**, **`COMBO_B14 (+1.0)`**, **`COMBO_F34 (+0.7/+0.9)`**, **`OVERHEAD_STRIKE (+0.3)`** e **`JUMPKICK_COMBO (>0.37, +1.8)`** assumem 100% da pressão no neutro e no pós-bloqueio (`counter_punish_next`).
  - **`COMBO_212` (`-1.4`)**, **`UPPERCUT` (`-0.8`)** e `COMBO_112` moderado no médio (`-0.4` / `+1.0` só de perto) ficam reservados principalmente para **`combo_follow_steps > 0`** (quando Sub-Zero já está em *hit-stun* de pé e não pode abaixar!).
  - **`WALK_FORWARD` bloqueado (`-2.2`)** para cortar os `-95,9%`.


---

## Ciclo #22 (`2,496 steps`, 3 Vitórias Seguidas `#6..#8`!) -> Sinergia 7f `1,1,2` + `JUMPKICK_COMBO` `#1 EMA` (Ciclo #23)

### Descoberta Crucial do Experimento A/B em `2,496 steps` (`task-1559`)
- **Sequência de 3 vitórias seguidas no fim (`#6 56% vs 0%`, `#7 57% vs 0%`, `#8 37% vs 0%`)** e entropia firme **`1,96–2,56`**, com `P1=87% vs P2=32%` visível em [last_fight_overlay.png](../logs/last_fight_overlay.png).
- **Por que `1,1,2` (`7 frames`) é indispensável como checagem de velocidade:**
  - Ao derrubarmos `COMBO_112` para apenas `17` usos no Ciclo #22 (`+7,6%` líquido nesses 17 usos), Sub-Zero passou a interromper livremente os nossos golpes médios de **13–22 frames** (`LOW_MIXUP -241,4%`, `COMBO_F34 -149,9%`, `COMBO_B14 -119,4%`, `OVERHEAD_STRIKE -98,6%`) por não precisar respeitar o jab rápido de 7f!
- **Heróis confirmados de saldo líquido positivo em AMBOS #21 e #22:**
  1. **`JUMPKICK_COMBO`**: **`+224,1%` no tracker (`438,7%` vs `214,6%`, `+120,8%` no session, `#1 EMA = +0,1349`, combo de `34,9%`!)**.
  2. **`BACK_KICK` (`B+3`)**: **`+81,0%` no tracker (`232,4%` vs `151,4%`, após `+157,5%` no #21)**.
  3. **`COMBO_112` (`7f`)**: **`+7,5%` (`#4 EMA = +0,0396`, só `8,8%` tomado)**.

### Ajustes Aplicados no Ciclo #23 (`--steps 0`)
1. **Equilíbrio entre velocidade (`7f COMBO_112 +1.4/+2.2`) e força (`LOW_MIXUP +2.1/+2.3`, `BACK_KICK +1.1/+1.2`, `JUMPKICK_COMBO >0.36 +1.9`, `FRONT_KICK +0.4`)** em [coach.py](../gaimer/orchestrator/coach.py) e [loop.py](../gaimer/orchestrator/loop.py).
2. **`COMBO_112 (+2.9)` restaurado como punição imediata pós-bloqueio a curta distância (`<0.20`)** para interromper frames negativos da CPU sem expor startups lentos.
3. **Armadilhas lentas de 13–22f rebaixadas no neutro:** `COMBO_F34 (-1.5)`, `COMBO_B14 (-1.6)` e `OVERHEAD_STRIKE (+0.1` só surpresa).


---

## Ciclo #23 Ao Vivo (`2,100+ steps`, Placar `4 Vitórias – 1 Derrota`, Novo Recorde Histórico PPO `+32,80`!)

### Leituras Empíricas em `2,100 steps` (`task-1583` — `04:58`)
- **Placar contra Sub-Zero (Muito Difícil):** **`4 Vitórias (#1, #2, #3, #5) – 1 Derrota (#4)` = `80% Win Rate`**!
- **Novo Recorde Histórico Absoluto em `checkpoints/mk11/best.pt`: `ML #41 rew = +32,80`** (seguido de `#52 +25,16`, `#44 +15,73`, `#56 +13,01`, **`ent = 2,31`** estável no step `2.096`!).
- **Recuperação automática de Pause validada logo na largada:** `[PAUSE/MENU #3]` retomou o combate sem intervenção humana.
- **Captura ao vivo (`logs/last_fight_overlay.png`):** **`P1=76% HP vs P2=20% HP`** com **`58.50 / 2 GOLPES` + `Punição`**.
- **Saldo líquido positivo simultâneo em praticamente todo o arsenal (`opponent_study.json`):**
  - `OVERHEAD_STRIKE` (`B+2` raro): **`+263,5%` líquido** (`310,1%` vs `46,6%`, `22/110 = 20,0%`, `+116,1%` no session!)
  - `SWEEP` (raro surpresa): **`+53,3%` líquido (`6/13 = 46,2%` de acerto, `#1 EMA = 0,0955`!)**
  - `COMBO_112` (`7f` velocidade!): **`+53,2%` líquido (`22/73 = 30,1%` de acerto, `+44,2%` no session!)**
  - `JUMPKICK_COMBO`: **`+50,3%` líquido** (`186,7%` vs `136,4%`)
  - `LOW_MIXUP` (`F+4,2,3`): **`+48,8%` líquido** (`298,9%` vs `250,1%`)
  - `BACK_PUNCH`: **`+23,1%`**, `UPPERCUT`: **`+21,9%`**, `COMBO_F34`: **`+15,3%`**, `JUMP_FORWARD`: **`+46,6%`** no session e `FATAL_BLOW`: **`0,0%` tomado**.
- **Único ralo relevante visível:** `BACK_KICK` (`-98,6%` no session, `ema = -0,0504` já penalizado dinamicamente pelo tracker) e `BLOCK_LOW (-91,5%)`.
- **Decisão tática (`04:58`):** manter `task-1583` (`4–1`, `+32,80`, `ent=2,31`) rodando continuamente para consolidar aprendizado longo no mesmo modelo até o cron de `05:09`.
- **Fechamento completo do Ciclo #23 (`5.508` steps / `156` updates PPO):**
  - **Placar geral:** **`11–8` (`58%` win rate em 19 rounds completos!)**
  - **Recorde histórico de retorno PPO:** **`ML #41 = +32,80`** (`+31,57` em `#151`, entropia saudável `1,96..2,31`).
  - **Destaques positivos confirmados em 5.508 steps:** `OVERHEAD_STRIKE +281,2%`, `JUMPKICK_COMBO +266,8%`, `LOW_MIXUP +232,9%`, `BACK_KICK +115,7%`, `COMBO_112 +99,1%`, **`SWEEP +91,8% (8/27 = 29,6%, #1 EMA = +0,1296)`**, `FRONT_KICK +82,9%`, `FRONT_PUNCH +42,3%`, `UPPERCUT +31,9%`, `FATAL_BLOW +22,4% (0,0% sofrido)`.
  - **Maiores vazamentos isolados em 5.508 steps:** `HELLPORT_AMP_COMBO (-140% acumulado)`, `SPEAR_AMP_COMBO (-93,3% no pós-knockdown via combo_follow_steps > 0)` e guarda baixa (`BLOCK_LOW`) inferior à guarda em pé (`BLOCK_HIGH`) contra os *overheads* do Sub-Zero.

---

### Ciclo #24 — `05:12` BRT: Corte cirúrgico do `SPEAR_AMP_COMBO` pós-hit & `HELLPORT_AMP`, reforço de `SWEEP` raro e `BLOCK_HIGH > BLOCK_LOW`
- **Hipótese tática (baseada nos `5.508` steps do Ciclo #23):**
  1. Remover `SPEAR_AMP_COMBO` dos extensores automáticos (`combo_follow_steps > 0` em `gaimer/orchestrator/loop.py`), eliminando o vazamento `-93,3%` quando a Lança saía após *knockdown*.
  2. Reduzir `HELLPORT_AMP_COMBO` no neutro (`-1,4` distância / `-2,2` coach bias) e `SPEAR_AMP_COMBO` (`-2,8` coach bias).
  3. Elevar levemente `SWEEP` raro (`#1 EMA = +0,1296`, de `-3,0` para `-0,2` no coach e `-0,2/-0,1` na distância) mantendo baixa frequência (~25–35 tentativas/ciclo).
  4. Favorecer `BLOCK_HIGH (+0,5)` acima de `BLOCK_LOW (+0,2)` mantendo `block_commit_steps=2` e trava anti-tartaruga `block_streak >= 2`.
- **Ação:** Testado (`ruff` + `pytest`), commitado na `master` (`dee81b7`) e executado (`task-1622`) até `3.098` steps (`05:23` BRT).
- **Resultados medidos no Ciclo #24 (`2.760` steps no `session_latest.jsonl` / `3.098` steps totais, placar `2–6`, pico `ML #66 = +30,64`):**
  - **Visão de combate (`logs/last_fight_overlay.png`):** Scorpion vs Sub-Zero (`Gelo Purissimo`) em `PHASE: fighting`; zero incidentes `[PAUSE/MENU]` no ciclo.
  - **Desempenho por faixa de distância (revelador!):**
    - **`FAR (>0,36)`:** **`962,7%` causado vs `688,2%` sofrido (`+274,5%` líquido!)** — **`JUMPKICK_COMBO (+258,0%, 27/125)`**, **`SPEAR_COMBO` normal (`+28,5%, 3/11 = 27,3%, #1 EMA = 0,1624`)**, `LOW_MIXUP (+48,0%)`, `BACK_KICK (+30,6%)`.
    - **`MID (0,22–0,36)`:** **`1.057,3%` causado vs `1.410,2%` sofrido (`-352,9%` líquido — quase todo o déficit!)** — `FRONT_KICK (+29,4%)` e `OVERHEAD_STRIKE (+13,0%)` venceram no médio, mas **`LOW_MIXUP (-113,4% em 182 tentativas)`** e **`BACK_KICK (-60,2% em 72 tentativas)`** foram lidos/interrompidos pela CPU.
    - **`CLOSE (<0,22)`:** `305,7%` vs `359,3%` (`-53,6%`) — `LOW_MIXUP (+41,3%)` e `COMBO_B14 (+42,4%)` brilharam, enquanto `COMBO_112 (-66,7% em 48 tentativas)` e `BACK_KICK (-29,3%)` sofreram abaixada/*counter*.
  - **Causa raiz #1 (Lock de bloqueio `47,5%`!):** Somar `BLOCK_HIGH (+0,5)` no `coach.py` COM `BLOCK_HIGH (+0,5)` no `_apply_distance_bias` empilhou **`+1,0` de guarda**, além do `combo_punish` não receber `-0,9` de alívio; resultado: `BLOCK_HIGH (821 = 29,7%) + BLOCK_LOW (491 = 17,8%) = 47,5%` de passos travados em guarda (voltando ao padrão passivo!).
  - **Causa raiz #2:** `SPEAR_AMP_COMBO` (`0/5 = -55,4%`, pior EMA `-0,1514`), `COMBO_212` (`0/11 = -46,1%` no confirm), `BACK_KICK` no perto/médio (`-89,5%`) e `JUMP_FORWARD` vazio (`1/113 = -13,8%`). Enquanto isso, podar `HELLPORT_AMP_COMBO` funcionou 100% (`2/9 = +6,1%`, encerrando o ralo de `-140%` do Ciclo #23!).

---

### Ciclo #25 — `05:25` BRT: Desempilhar guarda (`47,5% -> ~25%`), equilibrar mixup `MID` (`FK + B+2 + LOW`) e cortar `BACK_KICK` perto/médio & `SPEAR_AMP`
- **Ajustes cirúrgicos aplicados em `coach.py` e `loop.py`:**
  1. **Desempilhar guarda sem perder `BLOCK_HIGH > BLOCK_LOW`:** `BLOCK_HIGH` cai para `+0,1` (coach) + `+0,2` (distância), `BLOCK_LOW` para `-0,2` (coach) + `-0,1` (distância), e incluir `combo_punish` no alívio `-0,9` quando `block_commit_steps == 0` (guarda reativa continua garantida em `block_commit_steps=2` ao tomar dano `>= 4%`).
  2. **Corrigir `MID (0,21–0,34)` (`-352,9%`):** reduzir `LOW_MIXUP` de `+2,4/+2,2` para `+1,2/+1,0` no médio (evitando 182 repetições), elevar **`FRONT_KICK` (`+1,3`, `+29,4%`)** e **`OVERHEAD_STRIKE` (`+0,8`, `+13,0%`)**, manter `LOW_MIXUP (+1,8)` forte no perto (`+41,3%`), e temperar `COMBO_112` no neutro (`+1,4` perto / `+1,0` médio), preservando **`+2,9` no contra-ataque e confirm**.
  3. **Podar vazamentos:** `BACK_KICK` vai para `-0,6` (perto), `-0,4` (médio) e `0,0` (coach), cortando `-89,5%`; `SPEAR_AMP_COMBO` cai para `-3,8/-3,4` (`0/5 = -55,4%`), enquanto `SPEAR_COMBO` normal ganha janela rara de sniper acima de `0,42` (`3/11 = +28,4%`); `COMBO_212` cai no confirm (`+3,2 -> +1,6`) em favor de `COMBO_112` / `LOW_MIXUP` / `OVERHEAD_STRIKE`; `JUMPKICK_COMBO` sobe para `+2,2` acima de `0,36` (`+215,9%` líder).
- **Resultados medidos no Ciclo #25 (`task-1682`, commit `931d6cb`, `2.328` steps no `session_latest.jsonl` / `2.570+` totais, placar `3–5`, pico `ML #72 = +20,52`, `0` pauses):**
  - **Vitórias confirmadas do ajuste:** `LOW_MIXUP` virou de `-113,4%` (MID) para **`+14,4%` líquido global** (`378,2%` vs `363,8%`); `BACK_KICK` estabilizou de `-52,1%` para **`-0,4%` (`#1 EMA = +0,1671`)**; `JUMPKICK_COMBO` seguiu dominante com **`+167,5%` (`22/147`)**; **`FRONT_PUNCH` (`1` em 7f)** fez **`+31,6%` com `0,0%` sofrido (`#2 EMA = +0,1189`)**; `DASH_FORWARD` rendeu **`+13,8%`**, `WALK_FORWARD` **`+9,9%`** e `OVERHEAD_STRIKE` **`+8,0%`**. No **Round #6 (`05:30`)** faltou apenas **`1%`** para Flawless oficial (`VITORIA: P1=100% vs P2=0% | dmg=8% | tomado=1%`).
  - **Descoberta crítica sobre o bloqueio (`43,8%`):** medido por distância, **`CLOSE` (`29,3%`) e `MID` (`29,1%`) já tinham caído para o ideal (~29%)**, mas **`FAR (>0,36)` concentrava `761/1.386 = 54,9%` de bloqueio em tela cheia** porque todos os golpes/aproximações de longe tinham viés negativo enquanto `BLOCK_HIGH (+0,2)` nunca entrava em `recent_attacks`!
  - **Top 4 vazamentos que explicaram o saldo (`-342,2%`):**
    1. `UPPERCUT` (`D+2`, `12f` High): **`-124,9%` (`3/72 = 4,2%`)** — abaixado e punido pesado pela CPU.
    2. `FRONT_KICK` saturado (`182` tentativas após soma `+4,6` no médio/contra-ataque): **`-104,3%` (`9/182 = 4,9%`)**.
    3. `COMBO_B14` (**`0/27 = -86,6%`**) + `COMBO_F34` (**`2/38 = -56,2%`**) = **`-142,8%`** (ainda furavam a fila quando `recent_attacks` penalizava os ataques principais em `-2,4`).
    4. `JUMP_BACK (-29,5%)` + `ROLL_ESCAPE (-28,6%)`.

---

### Ciclo #26 — `05:38` BRT: Cortar bloqueio em `FAR (54,9% -> ~15%)`, zerar `UPPERCUT/B14/F34` e dosar `FRONT_KICK`
- **Ajustes aplicados em `coach.py` e `loop.py`:**
  1. **Destravar `FAR (>0,40)`:** reduzir `BLOCK_HIGH (-1,4)` e `BLOCK_LOW (-1,6)` acima de `0,40`, limitar `block_commit_steps = 1` acima de `0,42`, e abrir aproximação lucrativa com **`JUMPKICK_COMBO (+2,4)`**, **`DASH_FORWARD (-0,2` acima de `0,42`, `+13,8%`)**, **`WALK_FORWARD (-0,6`, `+9,9%`)**, **`SPEAR_COMBO (-0,8)`** e **`SPECIAL_PROJECTILE (-1,4)`**.
  2. **Suprimir os ralos de `-370%` mesmo sob penalidade `recent_attacks`:** `UPPERCUT` (`-2,2` coach / `-2,2` distância e removido de `counter_punish_next`), `COMBO_B14` & `COMBO_F34` (`-3,2` coach + `-3,2` distância = `-6,4`), `JUMP_BACK` & `ROLL_ESCAPE` (`-3,6/-3,8`).
  3. **Reequilibrar perto/médio:** devolver `FRONT_KICK` para dosagem limpa (`+0,3/+0,4`, `+0,6` punish) e promover **`FRONT_PUNCH` (`1` em 7f, `+31,6%`, `0,0%` sofrido)** para `+0,6` no perto / `+0,2` no médio / `+1,6` no `counter_punish_next`.
- **Resultados medidos no Ciclo #26 (`task-1717`, commit `959fd46`, `2.784` steps no `session_latest.jsonl`, placar `1–3`, `hit_rate=11,7%`, saldo `-1.022,1%`, `ent=2,62`):**
  - **Contra-exemplos comprovados (regra de ouro negativa):**
    1. **Nunca reduzir `block_commit_steps` para `1` nem suprimir guarda à distância (`-1,4/-1,6`):** strings e slides do Sub-Zero passaram direto pela guarda de 1 step (`taken=2.563,2%`, `BLOCK_HIGH -214,8%`, `BLOCK_LOW -207,4%`).
    2. **Nunca liberar `WALK_FORWARD` (`-0,6`) / `DASH_FORWARD` (`-0,2`) / `SPECIAL_PROJECTILE` (`-1,4`):** `WALK_FORWARD` explodiu para `214` passos no neutro (`-77,8%`), `DASH_FORWARD` foi para `-21,0%` e `SPECIAL_PROJECTILE` para `-26,0%`.
    3. **Nunca inflar `OVERHEAD_STRIKE` (`B+2`, 22f) para `+0,9/+0,8`:** na dosagem surpresa do Ciclo #23 (`+0,1`), ele rendeu **`+281,2%`**; em excesso (`215` vezes), a CPU reagiu e puniu **`-146,4%`** (swing de `-427%`), levando `JUMPKICK_COMBO` junto (`-154,9%`) e elevando a entropia para `2,62` (dispersão aleatória).
  - **Exceções que se mantiveram positivas no Ciclo #26:** **`LOW_MIXUP (+53,8%)`**, **`SPEAR_COMBO (+52,7%, 3/13 = 23,1%, #1 EMA = 0,0664)`** e **`BACK_KICK (+32,3%)`**!

---

### Ciclo #27 — `05:48` BRT: Retorno à base campeã do Ciclo #23 (`11–8 / 58% wins`) + 3 melhorias validadas
- **Comparação direta via `git diff bff4529..HEAD` confirmou a fórmula Goldilocks:**
  1. Restaurar integralmente a estrutura campeã do Ciclo #23 (`COMBO_112` 7f `+1,4/+2,1`, `LOW_MIXUP +2,1..+2,3`, `BACK_KICK +0,9/+0,4`, `OVERHEAD_STRIKE` raro `+0,1`, `JUMPKICK_COMBO +2,0`, `JUMP_FORWARD +0,4`, `WALK_FORWARD -2,2`, `DASH_FORWARD -2,4`, `block_commit_steps = 2` sempre).
  2. Manter **APENAS os 3 refinamentos comprovados** dos Ciclos #24–#26:
     - **`SPEAR_AMP_COMBO` fora de `combo_follow_steps > 0`** (eliminou `-93,3%` pós-knockdown).
     - **`HELLPORT_AMP_COMBO` dosado (`-0,4` em `dist > 0,56`)** (eliminou `-140%` sem perder variedade de longo alcance).
     - **`BLOCK_HIGH (+0,3) > BLOCK_LOW (+0,1)` abaixo de `+0,8` total** + **`UPPERCUT (-0,8)`** reduzido e **`SWEEP (-2,0)`** raro surpresa.
- **Resultados medidos no Ciclo #27 (`task-1750`, commit `f3028f9`, `2.784` steps no `session_latest.jsonl` / `3.072+` totais, placar `1–2`, pico `ML #72 = +19,85`, `0` pauses):**
  - **Visão (`last_fight_overlay.png`) & Log ao vivo:** confirmou a leitura de *frame data* do matchup MK11 vs Sub-Zero (`Gelo Purissimo`)! Na tela de overlay (`P1=4% vs P2=59%`), Sub-Zero encaixou **4 golpes `180,01 MÉDIO Punição`** e, nos steps `[3012]`–`[3024]`, Scorpion em **`BLOCK_LOW` levou `-30,4%` de uma vez** do *Overhead* (`F+2` machado de gelo)!
  - **O que venceu limpo no Ciclo #27:**
    - **`COMBO_112` (`7f`):** **`+45,8%` líquido (`25/104 = 24,0%` no JSONL e subindo a `34/121 = 28,1%` ao vivo!)** — voltou a dominar o perto/médio.
    - **`COMBO_212` (confirm):** **`+21,5%` líquido (`4/9 = 44,4%`, `#1 EMA = +0,0849`)**.
    - **`SPEAR_COMBO`:** **`+18,2%` líquido**; **`THROW` (`LB` indefensável contra CPU com 85,5% de bloqueio!):** **`+8,1%` (`4/15 = 26,7%`, `#4 EMA`)**; **`HELLPORT_AMP_COMBO`:** **`+7,8%`** (ralo `-140%` 100% fechado!); **`TELEPORT_STRIKE`:** **`+7,1%` (`0,0%` sofrido)**.
  - **Os 3 vazamentos exatos do Ciclo #27:**
    1. **`BLOCK_LOW` (`526` tentativas = `-166,8%` líquido vs `BLOCK_HIGH` `-21,2%`):** `loop.py` invertia `preferred_block` para `BLOCK_LOW` mesmo no curto/médio alcance após `>=4%` de dano, fazendo Scorpion agachar direto no *Overhead* `F+2` (`-30,4%`) do Sub-Zero.
    2. **`LOW_MIXUP` saturado (`321` tentativas em `+2,3/+2,3` = `-205,9%` líquido):** quando mantido moderado (como no Ciclo #25 `+14,4%`), funciona; acima de `300x`, Sub-Zero pune o `-14` on-block pesado.
    3. **`BACK_KICK` (`206x = -54,9%`), `FRONT_KICK` (`134x = -72,6%`), `UPPERCUT` (`55x = -41,8%`) e `COMBO_F34` (`-39,9%`).**

---

### Ciclo #28 — `06:02` BRT: Guarda específica do matchup Sub-Zero (`BLOCK_HIGH` perto/médio vs `F+2` Overhead, `BLOCK_LOW` longe vs Slide) + `COMBO_112` + `THROW` + `LOW_MIXUP` dosado
- **Mudanças cirúrgicas em `coach.py` e `loop.py`:**
  1. **Inteligência defensiva de *matchup* (`loop.py`):** no curto/médio alcance (`dist <= 0,38`), manter **`preferred_block = BLOCK_HIGH`** por padrão (incluindo reset de round/pausa) para bloquear o *Overhead* `F+2` de `30,4%`; só abaixar em `BLOCK_LOW` se estiver longe (`dist > 0,38`, Slide `B,F+3`) ou se a guarda em pé (`BLOCK_HIGH`) acabou de ser aberta. Reduzir `BLOCK_LOW` em close/mid (`-0,2` dist / `-0,1` coach) mantendo `BLOCK_HIGH (+0,2/+0,2)`.
  2. **Ataque anti-CPU 86% bloqueio:** **`COMBO_112` (`+2,2` coach / `+2,1` perto / `+1,6` médio / `+2,9` punish)** + **`THROW` indefensável (`+0,8` em `mixup_throw`, `+1,4` perto sob `guard_break`, `+1,6` em `counter_punish_next`)**, **`LOW_MIXUP` dosado (`+1,4/+1,5`)** para reproduzir o `+14,4%` sem saturação de `321x`, `BACK_KICK (+0,3/+0,2)` leve, e supressão reforçada de `FRONT_KICK (0,0)`, `UPPERCUT (-1,8/-1,8)` e `COMBO_F34 / COMBO_B14 (-2,6/-2,4)`.
- **Resultados medidos no Ciclo #28 (`task-1787`, commit `236cc46`, `2.376` steps no `session_latest.jsonl` / `2.496+` totais, placar `5–6`, pico `ML #64 = +11,64`, `0` pauses):**
  - **Virada massiva validando o *matchup* (`-652,9% -> -199,7%` com `10+` golpes líquidos positivos simultâneos):**
    - **`LOW_MIXUP` (dosado a `248x` em vez de `321x`!):** explodiu para **`+203,8%` líquido (`457,9%` vs `254,1%`, `16,5%` acerto)!**
    - **`BLOCK_LOW`:** virou **+180,5 pontos percentuais**, saindo de `-166,8%` (Ciclo #27) direto para **`+13,7%` líquido (`121,6%` vs `107,9%`)** ao manter `BLOCK_HIGH` como padrão perto/médio (`<=0,38`) contra o `F+2` Overhead!
    - **Visão (`last_fight_overlay.png`):** Scorpion executou **`Bloqueio Perfeito`** ao vivo contra Sub-Zero, encaixou `OVERHEAD_STRIKE` de **`34,5%` de dano (`[2352]`)**, `COMBO_212` de **`23,7%` (`[2448]`)** e venceu rounds dominantes (`Round #6: P1=71% vs 0%`, `Round #10: P1=82% vs 0%`)!
    - **Core positivo completo:** `LOW_MIXUP (+203,8%)`, `JUMP_BACK (+38,6%)`, `COMBO_112 (+34,8%)`, `JUMP_FORWARD (+29,3%)`, `BACK_PUNCH (+14,5%)`, **`HELLPORT_AMP_COMBO (+14,5%, 6/13 = 46,2%, #1 EMA = +0,2172)`**, `BLOCK_LOW (+13,7%)`, `FATAL_BLOW (+13,6%, 0% tomado)`, `UPPERCUT (+9,9%)`, `COMBO_212 (+8,9%, 37,5%)`, `THROW (+7,3%)`.
  - **Diagnóstico cirúrgico do único ralo restante (`98,7%` do déficit!):** **`BACK_KICK` (`130x = -197,2%` líquido)** respondeu sozinho por praticamente todo o `-199,7%` da sessão, enquanto a entropia subiu para `2,69..2,79` por dispersão no ruído (`BACK_KICK`, `COMBO_B14 -27%`, `SPECIAL_PROJECTILE -19,4%`, `FRONT_KICK -15,1%`).

---

### Ciclo #29 — `06:12` BRT: Corte cirúrgico do `BACK_KICK (-197,2%)` e foco na base positiva de `+365%`
- **Ajustes aplicados em `coach.py` e `loop.py`:**
  1. **Suprimir `BACK_KICK` (`-197,2%`):** rebaixado para **`-1,2`** no coach e **`-1,2`** no curto/médio (`-2,2` no longo).
  2. **Focar entropia `2,79 -> ~2,0` nos vencedores do Ciclo #28:** `LOW_MIXUP` ajustado de `+1,4/+1,5` para **`+1,7` coach / `+1,8` perto / `+1,5..+1,7` médio** (foco sem volta à saturação de 321x), `HELLPORT_AMP_COMBO (+0,2 > 0,54, #1 EMA 46,2%)`, `COMBO_112 (+2,1/+1,7)`, `THROW (+0,9 / +1,4)` e alívio leve em `BLOCK_HIGH (+0,1/+0,1)` + poda extra em ruído (`FRONT_KICK -0,8/-0,6`, `COMBO_F34 / COMBO_B14 -3,0`, `SPECIAL_PROJECTILE -3,0`, `WALK_BACK -3,2`).
- **Acompanhamento ao vivo (`06:24` BRT — `task-1817` mantido ativo em `2.652+` steps, `2` recuperações `[PAUSE/MENU #3]` com sucesso!):**
  - Após início lento (`2.316` steps: `COMBO_112 +46,8%`, `COMBO_212 +24,1%`, `ROLL_ESCAPE +17,9%`, `UPPERCUT +7,6%`, `BLOCK_LOW +7,2%`, `SWEEP +4,4%`, `2–6` rounds), o PPO entrou na zona de convergência esperada acima de `2.400` steps: **Round #10 (`VITORIA` em `26` steps: `P1=66% vs P2=0%`, `100% dmg`, `tomado=10%`)**, **`ML #73 = +25,76` (`ent=1,94`)** e **`ML #74 = +12,81` (`ent=2,10`)**!
  - **Descoberta arquitetural importante:** `checkpoints/mk11/best.pt` ainda carrega os pesos de `03:02` (`rollout_reward = 37,42`), impedindo sobrescrita de `best.pt` em sessões curtas de ~8 minutos — por isso manter `task-1817` rodando continuamente até `5.500+` steps permite ao PPO consolidar a adaptação neural sem perder `latest.pt` (`25,76`).
  - **Decisão tática (`06:24`):** manter `task-1817` rodando sem interrupção até o próximo check-in (`06:33` BRT) para avaliar o efeito completo acima de `5.000` steps.
- **Fechamento completo do Ciclo #29 (`5.280` steps em `session_latest.jsonl` / `5.562` totais, placar `7–15`, `4` recuperações `[PAUSE/MENU #3]`, picos `ML #73 = +25,76` e `ML #147 = +26,13`):**
  - **Núcleo de velocidade `7f` & escapes validados em `5.280` steps:** **`COMBO_212 (+32,2%, #3 EMA)`**, **`ROLL_ESCAPE com barra (+23,6%, 0,0% sofrido)`**, **`FRONT_PUNCH` (`1` em 7f: `+16,6%`, `#1 EMA = +0,0687`)**, **`COMBO_112` (`1,1,2` em 7f: `+10,4%`, `65/303 = 21,5%`)**, **`TELEPORT_STRIKE (+8,7%)`** e **`HELLPORT_AMP_COMBO` (`14/50 = 28,0%`, `#5 EMA`)**.
  - **Causa matemática dos `48,2%` de bloqueio (`2.545 / 5.280` steps = `-302,5%`):**
    1. `recent_attacks(maxlen=8)` aplicava **`-2,4`** nos últimos 8 ataques enquanto `BLOCK_HIGH` nunca sofria penalidade de repetição — empurrando o agente passivamente de volta para `BLOCK_HIGH` a cada rotação.
    2. `dmg_taken >= 0,04` disparava `block_commit_steps = 2` até em chip de 4%, e `block_streak >= 2` permitia 2 bloqueios consecutivos no neutro toda hora.
  - **Maiores vazamentos em `5.280` steps:** `LOW_MIXUP` inflado em `567x` (`-265,5%`, queda brutal vs `+203,8%` do Ciclo #28 em `248x`!), `FRONT_KICK (-120,9% em 169x)`, `BACK_KICK (-89,7% em 149x)`, `JUMPKICK_COMBO (-90,7%)` e `THROW (-79,6%, 1/44 = 2,3% teckado pela CPU)`.

---

### Ciclo #30 — `06:38` BRT: Quebrar o lock de `48,2%` bloqueio, núcleo `7f` (`1` + `112` + `212`) + `LOW_MIXUP` dosado
- **Ajustes estruturais em `coach.py` e `loop.py`:**
  1. **Desarmar o bloqueio passivo sem perder defesa de combo:** `recent_attacks` cai de `maxlen=8 / -2,4` para **`maxlen=6 / -1,2`** (evita enterrar ataques abaixo de `BLOCK_HIGH`), `if block_streak >= 1 and block_commit_steps == 0 and active_stance != "defensive"` proíbe bloqueio duplo não-forçado no neutro, e `block_commit_steps = 2` passa a disparar em combos reais (**`dmg_taken >= 0,06`**).
  2. **Promover o núcleo `7f` comprovado em `5.280` steps:** **`FRONT_PUNCH`** (`+0,4` coach / `+0,7` perto / `+0,3` médio / `+2,0` punish, `#1 EMA`), **`COMBO_112`** (`+2,2` coach / `+2,1` perto / `+1,8` médio / `+2,9` confirm-punish), **`HELLPORT_AMP_COMBO` (`+0,5 > 0,54`, `28%`)** e **`ROLL_ESCAPE` (`-1,6/-1,8` com barra `>=35%`, `+23,6%` sem dano)**.
  3. **Cortar os `-555%` restantes:** devolver `LOW_MIXUP` para a dose lucrativa do Ciclo #28 (`+1,1` coach / `+1,3` perto / `+1,0..+1,3` médio), suprimir `BACK_KICK (-2,0/-2,2)`, `FRONT_KICK (-1,6/-1,6)` e `THROW` bruto (`-0,8/-1,8` fora do `guard_break <= 0,16`).
- **Resultados ao vivo (`06:48` BRT — `task-1869` em `1.956` steps, `0` pauses, mantido em execução contínua!):**
  - **Placar imediato:** **`4–2` (`66,7%` de vitórias, incluindo 4 vitórias seguidas `#2..#5`: `P1=65%`, `#4=35%`)!**
  - **Lock de guarda 100% resolvido:** taxa total de bloqueio caiu de `48,2%` para **`34,6%` (`BLOCK_HIGH 20,8% + BLOCK_LOW 13,8%`)**, com **`BLOCK_HIGH` rendendo `+177,9%` líquido** e **`CLOSE (<0,22)` dominando `+80,5%` líquido (`237,8%` vs `157,3%`)**!
  - **Golpes positivos no ciclo:** **`JUMPKICK_COMBO (+40,7%, 20,9% acerto)`**, **`LOW_MIXUP (+25,7%)`**, **`JUMP_BACK (+24,2%)`**, **`BACK_PUNCH (+22,1%)`**, **`DASH_FORWARD (+12,5%)`**, **`TELEPORT_STRIKE (+10,5%, 50%, #1 EMA)`**, **`FRONT_KICK (+5,9%)`**, **`UPPERCUT (+3,4%)`**, **`FATAL_BLOW` (`50%`, `#3 EMA`, `0%` sofrido)**; **`BACK_KICK` neutralizado (`25x = 0,0%` vs `-197,2%` anterior)**.
  - **Decisão tática (`06:48`):** manter `task-1869` rodando continuamente (`0` interrupções) para entrar na janela de convergência PPO `2.400..5.500` steps — onde `5.0 * tracker.ema_vector()` já está reduzindo `FRONT_PUNCH` e `OVERHEAD_STRIKE` dinamicamente ao vivo. Próxima leitura no cron das `06:57` BRT.
- **Fechamento histórico do Ciclo #30 (`4.872` steps analisados / `5.044` totais, `2` recuperações `[PAUSE/MENU #3]`):**
  - **RECORDE DE VITÓRIAS DA MADRUGADA:** **`9–4` (`69,2%` em 13 rounds) fechando em `9–5` (`64,3%`)** com sequência dominante (#9 `P1=100% vs 0%`, #11 `P1=79%`, #12, #13 `P1=100% vs 0%`) e retornos PPO **`ML #131 = +29,82` (`ent=1,43`)**, **`ML #139 = +30,10` (`ent=1,63`)**, **`ML #140 = +12,56`**!
  - **Vitória por faixa de distância (`94,1%` de paridade global):** **`CLOSE (<0,22)` = `+11,4%` líquido** e **`FAR (>0,36)` = `+54,7%` líquido**, com taxa total de guarda cravada em **`33,4%`** (`BLOCK_HIGH` liderando com **`+205,5%`**!).
  - **4 pilares positivos massivos:** **`BLOCK_HIGH (+205,5%)`**, **`LOW_MIXUP (+141,6%, 1.206% dmg)`**, **`JUMPKICK_COMBO (+136,2%, 17,1%)`** e **`COMBO_112 (+41,9%, 19,2%)`** + `JUMP_BACK (+24,2%)`, `BACK_PUNCH (+22,1%)`, `DASH_FORWARD (+12,5%)`, `UPPERCUT (+9,1%)` e `TELEPORT_STRIKE (+4,6%)`.
  - **Promoção de pesos (`07:02` BRT):** copiado `checkpoints/mk11/latest.pt` (`5.044` steps, `9–5`, `+30,10`) para **`checkpoints/mk11/best.pt`** (destravando o antigo teto `37,42` de `03:02`, preservado em `best_0302.pt`).
  - **Últimos 4 vazamentos isolados (`-492,9%` dentro de `-234,9%`):** `OVERHEAD_STRIKE` inflado em `413x` (`-188,7%`), `FRONT_PUNCH` solitário inflado em `405x` (`-169,9%`, causando `-301%` no `MID`), `JUMP_FORWARD` vazio em `431x` (`-72,7%`) e `HELLPORT_AMP_COMBO` bruto (`-61,6%`).

---

### Ciclo #31 — `07:02` BRT: Reta final com cérebro `9–5` (`best.pt`) cortando `-492,9%` (`OVERHEAD/FP/JUMP/HELLPORT`)
- **Ajustes cirúrgicos em `coach.py` e `loop.py` preservando intacto todo o núcleo `69,2%` do Ciclo #30 (`BLOCK 33,4%`, `COMBO_112`, `LOW_MIXUP`, `JUMPKICK_COMBO`):**
  1. Devolver `OVERHEAD_STRIKE` (`B+2`) para surpresa (`-0,3` coach / `-0,3` médio / `0,0` perto, mantendo `+1,4` no confirm), cortando o excesso de `413x` (`-188,7%`).
  2. Rebaixar `FRONT_PUNCH` solitário (`-1,2` coach / `-1,2` médio / `-0,6` perto e removido de `counter_punish_next`), eliminando `405x` (`-169,9%`) em favor de `COMBO_112` completo (`+2,2/+3,0`).
  3. Podar `JUMP_FORWARD` vazio (`-1,4` coach / `-1,2` longe, `-72,7%`) e `HELLPORT_AMP_COMBO` bruto (`-1,6` coach / `-0,6` em `>0,56`, `-61,6%`), concentrando longo alcance no `JUMPKICK_COMBO (+136,2%)`.
- **Resultados ao vivo (`07:13` BRT — `task-1911` em `2.017+` steps, `0` pauses, mantido em execução contínua na reta final até `07:30`!):**
  - **Paridade global recorde de início (`1.896` steps):** **`1.723,1%` causado vs `1.802,0%` sofrido (`95,6%` de paridade, `-78,9%`!)**; placar `1–2` com derrotas mínimas (`Round #2: 414% vs 427%`, `Round #3: 472% vs 476%`), `ent = 1,33..1,54` e `hit_rate = 17%`!
  - **Visão ([last_fight_overlay.png](../logs/last_fight_overlay.png)):** Scorpion `P1 HP: 0,83` pressionando Sub-Zero `P2 HP: 0,23` (`121,68 / 3 GOLPES`) em combate contínuo sem pausa.
  - **Destaques positivos confirmados:** **`FAR (>0,36) = +112,8%` líquido**, **`JUMPKICK_COMBO (+237,4%, 461% vs 223,6%)`**, **`LOW_MIXUP (+167,6%, 20,6% ao vivo em #57)`**, **`SPECIAL_PROJECTILE (+28,4%, 4/6 = 66,7%)`**, **`BACK_KICK (+26,7%)`**, **`TELEPORT_STRIKE (+12,1%)`**, **`FRONT_KICK (+9,7%)`**, **`HELLPORT_AMP_COMBO (+6,9%` vs `-61,6%` antes!)**, **`SWEEP (+3,4%, 0% tomado)`** e **`COMBO_112` (`19,7%` em `#57`, praticamente empatado `-3,6%`)**.
  - **Decisão tática (`07:13`):** manter `task-1911` rodando sem interrupção até as próximas checagens finais (`07:21` e `07:30` BRT) para maximizar a janela `2.400..6.000+` steps com os pesos `best.pt` promovidos e buscar o Flawless final.
- **Fechamento completo do Ciclo #31 (`4.956` steps, `0` pauses):**
  - **RECORDE HISTÓRICO DE PPO DA MADRUGADA:** **`ML #106 = +40,08` (`steps=3.736`)** — superando o antigo `+32,80` e salvando automaticamente os novos pesos em **`checkpoints/mk11/best.pt` (`07:17` BRT)**! Outros picos: `#89 = +23,68`, `#114 = +23,78`, `#138 = +21,80`.
  - **Segundo ciclo vencedor consecutivo:** **`5–4` (`55,6%` de vitórias; acumulado Ciclos #30–#31 = `14–9 / 60,9%` em quase 10.000 steps!)**, incluindo **Round #4 (`982` steps, `931%` dmg, `40%` HP restante)** e **Round #7 (`62%` HP restante)**.
  - **Campeões do Ciclo #31 (`opponent_study.json` + `session_latest.jsonl`):** **`LOW_MIXUP (+160,3%, 1.287% dmg)`**, **`JUMPKICK_COMBO (+127,5%, 928% dmg, #1 TOP MOVE)`**, **`COMBO_112 (+44,6%, 551% dmg)`**, **`THROW (+25,3%, #3 EMA)`**, **`SPECIAL_PROJECTILE (+11,7%)`**, **`TELEPORT_STRIKE (+8,0%)`** e **`BACK_KICK (+7,7%)`**.
  - **Os 4 vazamentos que restaram no `MID (-675,3%)` (`592%` concentrados):** `OVERHEAD_STRIKE` ainda disparado `397x` (`-270,3%`, pelo peso neural `0,16` do `best.pt` + `+1,4` no confirm), `FRONT_PUNCH` (`100x = -118,8%`), `COMBO_F34 / COMBO_B14` (`-103,5%`), `SPEAR_AMP_COMBO` (`-78,2%`) e `WALK_FORWARD` (`-65,8%`).

---

### Ciclo #32 — `07:24` BRT (Fechamento final antes das `07:30`): Cérebro `+40,08` sem os `-592%` de `MID` (`OVERHEAD/FP/SPEAR_AMP/F34`)
- **Ajustes cirúrgicos finais em `coach.py` e `loop.py` sobre o checkpoint recorde `+40,08` (`best.pt`):**
  1. Rebaixar `OVERHEAD_STRIKE` (`-1,4` coach / `-1,4` médio / `-0,8` perto e `+1,4 -> +0,4` em `combo_follow_steps > 0`), cortando as `397x` (`-270,3%`) herdadas do viés neural.
  2. Reforçar supressão de `FRONT_PUNCH (-2,0/-1,4, -118,8%)`, `COMBO_F34 / COMBO_B14 (-3,4, -103,5%)`, `SPEAR_AMP_COMBO (-3,8, -78,2%)` e `WALK_FORWARD (-3,0, -65,8%)`.
  3. Elevar levemente o trio vencedor comprovado: **`COMBO_112 (+2,3..+2,5 / +3,0)`**, **`LOW_MIXUP (+1,5..+1,7 / +2,4)`**, **`JUMPKICK_COMBO (+1,6..+2,1)`** e **`THROW (+0,4` `mixup_throw`, `+0,6` perto)**.
- **Check-in final das `07:34` BRT (`task-1956`, `1.176` steps ao vivo, `2` recuperações `[PAUSE/MENU #3]` com sucesso, `1–4` rounds por margens mínimas e `41 vs 37` KOs de barra no Treino!):**
  - **SALDO LÍQUIDO GLOBAL POSITIVO DESDE O INÍCIO:** **`919,3%` causado vs `917,4%` sofrido (`+1,9%` líquido!)**, **`hit_rate = 18,3%`** e **`FAR (>0,36) = +58,0%` líquido**!
  - **Comprovação direta dos ajustes do Ciclo #32:** cortar `OVERHEAD_STRIKE` derrubou o ralo de `-270,3%` (`397x`) para apenas **`-25,7%` (`36x`)**, `FRONT_PUNCH` virou de `-118,8%` para **`+4,6%` (`18x`)**, e o **Top Arsenal positivo simultâneo** registrou **`LOW_MIXUP (+78,9%, 41/245)`**, **`FRONT_KICK (+20,6%)`**, **`JUMP_FORWARD (+20,6%)`**, **`BACK_KICK (+9,9%, 0% tomado)`**, **`JUMPKICK_COMBO (+6,8%)`**, **`FRONT_PUNCH (+4,6%)`**, **`SPEAR_AMP_COMBO (+3,2%)`**, **`WALK_BACK (+2,4%)`**, **`COMBO_B14 (+2,2%)`** e **`COMBO_212 (+0,2%)`**!
  - **Picos de PPO até `07:34` BRT:** **`ML #25 = +15,41`**, **`ML #26 = +14,81`** e **`ML #30 = +17,74` (`ent=1,67..1,77`)**, treinando continuamente sobre o cérebro recorde **`+40,08`** em `checkpoints/mk11/best.pt`.
  - **Flawless oficial (`logs/flawless_history.jsonl`):** nenhum *Flawless* completo (`>=85% -> <=3%` em barra cheia com `<1,5%` recebido) chegou a ser registrado na madrugada — o mais próximo registrado nos logs foi no **Ciclo #25 (`Round #6`, `05:30` BRT): `VITORIA (P1=100% vs P2=0%, tomado=1%)`**, além de vitórias limpas como `Ciclo #30 Round #13 (P1=100% vs P2=0%)` e `Ciclo #21` (`99,8%` paridade).
  - **Estado final e encerramento (`07:39` BRT, após solicitação do usuário):** processo encerrado sem instâncias ativas; **Ciclo #32** fechou em `1.740` steps (`53 vs 56` KOs de barra, `FAR +71,0%`, `FRONT_KICK +40,6%`, `THROW +35,7%`, `COMBO_212 +26,5%`, `WALK_FORWARD +23,8%`, `BACK_KICK +9,9%`, `FRONT_PUNCH +8,0%`). Pesos salvos em `checkpoints/mk11/best.pt` (`07:17`, `+40,08`) e `checkpoints/mk11/latest.pt` (`07:38`). Repositório `master` limpo no commit `70e19aa` (`working tree clean`).

---

## Auditoria Técnica de Percepção da IA (Pós-Ciclo #32 — 81.759 Steps + 39 Testes)

Análise cruzada dos **39 testes unitários** (`pytest -v` + `ruff check .` passando), dos **36 arquivos JSONL da madrugada (`81.759` steps)**, do **`logs/session_latest.jsonl` (`1.740` steps)**, do **`logs/coach_thoughts.jsonl` (`52` leituras VLM)** e dos screenshots reais em **`logs/`** (`last_fight_overlay.png`, `live_now.png`, `live_now2.png`).

### Tecnologias em Uso Hoje
- **Captura de Tela:** `dxcam` (DXGI Desktop Duplication no Windows 11) e `mss` (fallback/Linux), com `pygetwindow` para localizar a janela e clamping de monitor (`clamp_region`, `regions_overlap`).
- **Percepção de HUD & Espaçamento:** OpenCV (`opencv-python-headless` — `cv2.cvtColor`, `cv2.inRange`, `cv2.bitwise_or`) + NumPy via [`HudAnalyzer`](../gaimer/vision/hud.py) e [`estimate_fighter_positions`](../gaimer/vision/hud.py) guiados por [`mk11.yaml`](../gaimer/profiles/mk11.yaml).
- **Percepção Visual da Rede Neural:** [`FrameStacker`](../gaimer/env/frame_stack.py) (`4` frames em escala de cinza `160x90`, `uint8`) + vetor de telemetria (`TELEMETRY_DIM = 6`: `p1_hp`, `p2_hp`, `p1_meter`, `p2_meter`, `last_action`, `facing`) fundidos na CNN Actor-Critic [`FighterActorCritic`](../gaimer/training/networks.py) em **PyTorch (CUDA)** com **Gymnasium** e **PPO + GAE** ([`ppo.py`](../gaimer/training/ppo.py)).
- **Coach Tático & Navegação de Menu (VLM/LLM):** Cliente HTTP `httpx` para **Ollama** local (`huihui_ai/qwen3.5-abliterated:9b` multimodal + fallback `qwen2.5:7b` texto) com `format="json"` em [`OllamaTacticalCoach`](../gaimer/orchestrator/coach.py) e [`MenuNavigator`](../gaimer/orchestrator/steam_launcher.py).
- **Atuação & Telemetria:** `vgamepad` (controle virtual Xbox 360 via ViGEmBus), `pydirectinput` / `evdev`, `OpponentTracker` (EMA online por golpe) e `SafetyGuard`.

### Problemas Encontrados na Percepção da IA (Evidências Empíricas)

1. **Inversões falsas de lado (`facing`) e fallback cego de distância (`dist = 0.28`):**
   - **Nos dados:** em `81.759` steps ocorreram **`6.431` trocas de `facing`** (1 a cada `12,7` steps), incluindo **`805` ping-pongs em 2 steps** (`A -> B -> A`). Além disso, **`9.489` steps (`11,6%`, subindo para `18,3%` / `318` de `1.740` na Sessão #36)** travaram exatamente no fallback `0.28`, e `2.082` bateram no teto `0.85`.
   - **Causa raiz no código:** [`estimate_fighter_positions`](../gaimer/vision/hud.py#L140-L199) recorta apenas `y=0.42..0.72` (cortando Scorpion quando ele pula, como visível em `logs/last_fight_overlay.png`), usa máscara amarela fixa (`H:12..32`) vulnerável a fogo/pôr-do-sol/velas do cenário, e detecta P2 via `np.diff(gray, axis=1)` **sem subtração de fundo ou diferença temporal**, travando em cordas/pilares estáticos do cenário. Quando `0.45 <= p1_rel <= 0.55`, o algoritmo não atualiza `facing`.

2. **Oclusões transitórias de HP corrompem `RewardCalculator`, `Coach` e histórico:**
   - **Nos dados:** durante `MatchPhase.FIGHTING`, foram registradas **`936` quedas >25% em 1 único step no P1** (`820` seguidas de recuperação `>+25%` no step seguinte) e **`963` quedas >25% no P2** (`824` recuperações `>+25%` imediatas). Exemplos reais em `session_latest.jsonl`: P1 `0.928 -> 0.149 -> 0.884` (steps 182–183) e P2 `0.934 -> 0.118 -> 0.854` (steps 131–132).
   - **Causa raiz no código:** o filtro `<= 0.45` existe apenas no cálculo de `dmg_dealt`/`dmg_taken` para log/tracker em [`loop.py`](../gaimer/orchestrator/loop.py#L615-L616) (deixando passar oclusões de 25%–45%!). Pior: **`RewardCalculator.compute()`** ([`reward.py`](../gaimer/env/reward.py#L111-L112)) **não filtra picos de oclusão**, gerando recompensas/punições falsas gigantes no PPO, e tanto `FightingGameEnv._last_stable_fight_hud` quanto `prev_p1_hp`/`prev_p2_hp` são sobrescritos pelo valor corrompido. No step 131 de `coach_thoughts.jsonl`, o Coach recebeu `p2_hp=0.118` quando P2 estava em `85,4%`.

3. **Leitura binária da Barra Ofensiva e cegueira total para a Barra Defensiva (`p1_meter`):**
   - **Nos dados:** em `81.759` steps, **`97,4%`** das leituras de `p1_mtr` ficaram presas em **`0.51` (`57.990`x)** ou **`0.02` (`21.660`x)**.
   - **Causa raiz no código:** [`mk11.yaml`](../gaimer/profiles/mk11.yaml#L23-L33) mede apenas a barra **vertical Ofensiva** (`[0.016, 0.835, 0.028, 0.965]`, com leve vazamento de borda dourada que gera `0.02` mesmo vazia), e **não existe ROI para a barra horizontal Defensiva** (ícone de escudo no canto inferior). Como resultado, [`loop.py`](../gaimer/orchestrator/loop.py#L501) usa `hud.p1_meter < 0.35` (barra ofensiva!) para liberar/punir `ROLL_ESCAPE`, que no MK11 consome a barra **defensiva**.

4. **`MatchPhase.UNKNOWN` elevado (`9,5%`) descarta atribuição de dano:**
   - **Nos dados:** **`7.780` steps (`9,5%`)** foram classificados como `unknown` (133 interrupções curtas na Sessão #36) e **`1.548` steps** permaneceram em `fighting` com `HP <= 0.02`.
   - **Causa raiz no código:** com `ko_confirm_frames=5`, qualquer escurecimento de *Krushing Blow*, *Throw* ou banner (`FATAL BLOW` sobre a barra) derruba a leitura abaixo de `active_min` e força `UNKNOWN`, fazendo `RewardCalculator` zerar `damage_dealt` e `damage_taken` (`hud_vanished = True`) justamente durante golpes de alto impacto.

5. **Rede Neural (`FighterActorCritic`) cega para Distância, Cor e Barra Defensiva + `dt` variável:**
   - **Causa raiz no código:** [`FrameStacker`](../gaimer/env/frame_stack.py#L20-L23) converte os frames para **tons de cinza `160x90`** (perdendo contraste amarelo Scorpion vs azul Sub-Zero, aviso vermelho de Fatal Blow e partículas de gelo/fogo). Além disso, [`FightingGameEnv.step()`](../gaimer/env/fighting_env.py#L192-L204) mistura steps de `~66ms` com esperas extras de `+140ms..580ms` em strings/especiais, deformando a escala temporal dos 4 frames empilhados. Por fim, `TELEMETRY_DIM = 6` **não inclui `est_dist`**, `p1_def_meter`, `combo_follow` ou `block_streak` — a distância calculada em `loop.py` só entra nos biases manuais, nunca na entrada da rede neural.

6. **Contaminação do PPO por ações forçadas e mismatch off-policy:**
   - **Causa raiz no código:** quando `block_commit_steps > 0`, [`loop.py`](../gaimer/orchestrator/loop.py#L552-L556) grava **`log_prob = -1.0` e `value = 0.0`** artificiais no `_RolloutBuffer`, corrompendo as vantagens GAE e o `ratio` do PPO naquele rollout. Somado a isso, `model.act()` calcula `log_prob` sobre logits com `action_bias`, `temperature`, `logit_clip=2.5` e `forbidden_actions`, enquanto `run_ppo_update()` em [`ppo.py`](../gaimer/training/ppo.py#L122) chama `evaluate_actions()` sobre os logits brutos sem máscara nem bias.

7. **Alucinações residuais do Coach VLM (`OllamaTacticalCoach`) e lacuna de testes:**
   - **Nos dados:** em `52` pensamentos (`logs/coach_thoughts.jsonl`), **`3`** citaram `"0% HP"` com ambos lutadores vivos (`>10%`), **`1`** retornou `p1_side: null`, **`1`** pediu `finish_him` acima de `25%` HP (bloqueado pelo código), e vários confundiram os percentuais na justificativa textual. O prompt também não recebe `est_dist` nem a taxa de acertos por faixa de distância.
   - **Lacuna nos testes (`39/39`):** os testes unitários usam apenas barras sintéticas perfeitas em fundo preto (`test_vision_profiles.py`), nunca testam oclusão transitória de HP, fundos com ruído amarelo/bordas de cenário (Kharon's Ship / Dragon Grotto), leitura das 2 barras de meter ou o fluxo de `run_live_agent` com `block_commit_steps`.

### Prioridades Recomendadas de Correção
1. **Filtro anti-oclusão centralizado + leitura real de HP/Meter (`hud.py` + `mk11.yaml` + `reward.py`):** filtro mediano/monotônico de oclusão (descartar quedas >25% que revertem em 1–2 steps sem sobrescrever `_last_stable_fight_hud`), separar `p1_off_meter` (vertical) e `p1_def_meter` (horizontal escudo), e corrigir máscara/ROI para reduzir `UNKNOWN` (`9,5% -> <1%`).
2. **Rastreador de lutadores robusto (`hud.py`):** substituir detecção por cor estática por fluxo/diferença temporal (`abs(frame_t - frame_{t-1})` + assinatura cromática P1/P2 em `y=0.22..0.82` com histerese para eliminar os `805` ping-pongs e os `18,3%` de fallback `0.28`).
3. **Injetar `est_dist`, `p1_def_meter` e flags de combate na `FighterActorCritic` (`TELEMETRY_DIM` 6 -> 10) + corrigir PPO (`loop.py` / `ppo.py`):** parar de gravar `log_prob=-1.0`/`value=0.0` em passos forçados (ou avaliar sob a política real/mascarar ações forçadas do gradiente) e alinhar máscara/distribuição entre coleta e atualização.
4. **Testes de regressão realistas (`tests/`):** adicionar testes usando crops/frames sintéticos com ruído de cenário, oclusões temporárias de HP e verificação de `block_commit_steps` no rollout buffer.
















