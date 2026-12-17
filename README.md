# gAImer

Framework autônomo e modular de IA para jogos de luta no PC (com perfil pronto para **Mortal Kombat 11** via Steam), combinando **Visão Computacional**, **Behavioral Cloning + Reinforcement Learning (PPO)** e um **Coach tático via Ollama**.

---

## Arquitetura em Camadas

Jogos de luta rodam a 60 FPS (~16,6 ms por frame), então um LLM/VLM não consegue controlar golpes frame a frame. O **gAImer** separa o problema em duas velocidades:

1. **Loop Rápido (30–60 Hz — Rede Neural PPO + OpenCV):**
   - `gaimer/capture/`: captura de tela em RGB (`dxcam` DXGI no Windows 11, `mss` no Linux/fallback, `mock` para testes).
   - `gaimer/vision/` & `gaimer/profiles/`: leitura de HUD independente de resolução (barras de HP, barra de Meter, fase da luta via HSV/OpenCV).
   - `gaimer/input/`: emulação de controle Xbox 360 (`vgamepad`/ViGEmBus no Windows 11), teclado DirectInput (`pydirectinput`) ou `uinput` no Linux, com inversão automática de esquerda/direita conforme o lado do lutador (`facing`).
   - `gaimer/training/`: rede CNN Actor-Critic (`FighterActorCritic`) em PyTorch com pré-treino por **Behavioral Cloning** (`train-bc`) e evolução contínua por **PPO** (`train-rl`).

2. **Loop Lento Assíncrono (a cada ~8s ou entre lutas — Ollama + Curriculum):**
   - `gaimer/orchestrator/`: conversa em thread separada com o seu **Ollama local** (`qwen2.5vl` / `qwen2.5`) para:
     - navegar menus / clicar em *Rematch* e iniciar o jogo via Steam (`steam://rungameid/976310`);
     - escolher posturas táticas (`balanced`, `aggressive`, `defensive`, `zoner`) que modulam o `RewardCalculator`;
     - escalar dificuldade automaticamente via `CurriculumManager` (`easy` → `medium` → `hard`).

3. **Simulador Embutido (`gaimer/sim/`):**
   - Arena 2D visual (`FighterSim`) que renderiza lutadores e barras de HP compatíveis com o mesmo pipeline de visão (`HudAnalyzer`) e RL (`FightingGameEnv`) — ideal para desenvolver e validar aprendizado na GTX 1650 (Ubuntu) antes de rodar no MK11 (Windows 11).

---

## Stack Tecnológica

| Camada | Tecnologias & Bibliotecas | Papel no Sistema |
|---|---|---|
| **Captura de Tela** | `dxcam` (DXGI Desktop Duplication no Windows 11), `mss` (Linux/fallback), `pygetwindow` | Captura RGB de baixa latência (`30 FPS`), detecção de janela e clamp multi-monitor |
| **Visão & HUD** | `opencv-python-headless` (`cv2`), `numpy`, `Pillow`, perfis YAML (`mk11.yaml`, `sim_fighter.yaml`) | Leitura de HP/Meter via máscaras HSV, fase da luta (`MatchPhase`), distância e `facing` |
| **RL & Rede Neural** | `PyTorch` (CUDA), `Gymnasium`, `FighterActorCritic` (CNN + MLP de telemetria), **BC + PPO + GAE** | Política visual + telemetria em `160x90x4` com treino offline (BC) e online (PPO) |
| **Coach & Menu VLM** | **Ollama** local (`huihui_ai/qwen3.5-abliterated:9b` / `qwen2.5vl:7b` + fallback `qwen2.5:7b`), `httpx` | Escolha assíncrona de postura tática JSON (`rushdown`, `mixup_throw`, `finish_him`, etc.) e navegação de menus |
| **Entrada / Atuação** | `vgamepad` (**ViGEmBus** Xbox 360 virtual), `pydirectinput`, `evdev` (`/dev/uinput` Linux), `ctypes` (XInput) | Execução de macros direcionais relativos ao `facing` e gravação humana para BC |
| **Simulador, CLI & QA** | `FighterSim` 2D, `click`, `rich`, `pyyaml`, `pytest` (`39/39` testes), `ruff` | Validação rápida sem o jogo aberto, telemetria JSONL e painel HTML offline |

---

## Instalação

### 1. Ambiente de Desenvolvimento (Ubuntu Linux — GTX 1650)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,linux,dev]"
```

### 2. PC Alvo (Windows 11 — Ryzen 5 3600 + RTX 4070 + 32GB RAM + Ollama)

1. Instale o driver **ViGEmBus** (necessário para o controle virtual Xbox 360 do `vgamepad`).
2. Use Python 3.10+ e instale PyTorch com CUDA 12.x, depois instale o projeto (se o ViGEmBus já estiver instalado, defina `VGAMEPAD_SKIP_VIGEMBUS_INSTALL=true` para pular o instalador `.msi` durante o build do `vgamepad`):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = "true"
pip install -e ".[ml,windows,dev]"
```

3. Garanta que o **Ollama** está rodando (`ollama serve` ou app Ollama) e que os modelos configurados em `configs/mk11_windows.yaml` estão disponíveis (`huihui_ai/qwen3.5-abliterated:9b` / `qwen2.5vl:7b` para visão e `qwen2.5:7b` para texto):

```powershell
ollama list
# Caso precise baixar algum modelo:
ollama pull qwen2.5:7b
```

4. Verifique tudo com:

```powershell
gaimer doctor --config configs/mk11_windows.yaml
```

---

## Fluxo de Uso

### Testar aprendizado agora no Simulador (Linux ou Windows)

```bash
# 1. Gerar episódios de demonstração sintéticos
gaimer sim-demo --episodes 5

# 2. Pré-treinar via Behavioral Cloning
gaimer train-bc --config configs/sim_dev.yaml --epochs 8

# 3. Treinar com PPO a partir do checkpoint BC
gaimer sim-train --config configs/sim_dev.yaml --steps 2048 --init-ckpt checkpoints/sim/bc_init.pt
```

### Rodar no Mortal Kombat 11 (Windows 11 — Modo Offline / Treino)

1. **Calibrar as barras de vida na sua resolução** (tire um print da luta ou capture com o jogo aberto):
   ```powershell
   gaimer calibrate --profile mk11 --out mk11_check.png --save-masks
   ```
   Abra `mk11_check.png` e os arquivos em `calibration_masks/` para confirmar que as máscaras capturam apenas a barra amarela de HP em `gaimer/profiles/mk11.yaml`.

2. **(Recomendado) Gravar partidas suas para Behavioral Cloning:**
   ```powershell
   gaimer record --config configs/mk11_windows.yaml --steps 3600
   gaimer train-bc --config configs/mk11_windows.yaml --epochs 10
   ```

3. **Treinar contra a CPU** (rode o MK11 em 720p/1080p Modo Janela ou Sem Bordas, Offline/Treino/Versus CPU):
   ```powershell
   gaimer train-rl --config configs/mk11_windows.yaml --steps 20000 --init-ckpt checkpoints/mk11/bc_init.pt
   ```

4. **Deixar a IA jogar e aprender ao vivo (Ciclo Contínuo / Treino Noturno Infinito):**
   ```powershell
   # Sessão padrão (3000 steps) ou dupla-clique em play.bat:
   gaimer play --config configs/mk11_windows.yaml --ckpt checkpoints/mk11/best.pt --steps 3000 --online-learn --stochastic

   # Modo infinito (--steps <= 0) para treino contínuo contra a CPU (ex.: Modo Treino / Muito Difícil):
   .\.venv\Scripts\gaimer.exe play --config configs/mk11_windows.yaml --ckpt checkpoints/mk11/best.pt --steps 0 --anti-stall 4 --max-repeat 2 --online-learn --stochastic
   ```
   Ou dê um duplo clique em `play.bat` (ou execute `.\scripts\play.ps1`), que detecta o melhor checkpoint disponível, inicia o Ollama se necessário e abre o MK11 caso ainda não esteja em execução.

---

## Motor Pro-Player Autônomo (MK11 Scorpion vs Sub-Zero CPU Muito Difícil)

O modo live (`gaimer play --online-learn`) combina aprendizado em tempo real com estudo contínuo do oponente e defesas adaptativas:

- **Aprendizado Contínuo com Anti-Colapso de Entropia:**
  - PPO online em GPU (`CUDA` na RTX 4070) com `ent_coef: 0.10`, piso de temperatura (`1.25–1.35`), memória de ataques recentes (`recent_attacks`) e penalidade em golpes punidos (`recent_punished`) para impedir que a CPU leia repetições.
  - Proteção monotônica de `checkpoints/mk11/best.pt`: o arquivo só é substituído quando o retorno do rollout (`rollout_reward`) iguala ou supera o melhor checkpoint histórico salvo.
- **Arsenal Oficial do Scorpion (`gaimer/input/actions.py`) & Matchup Anti-CPU (`Very Hard` Sub-Zero):**
  - Experimentos comparativos (Ciclos #21–#32, mais de 20 ciclos commitados na madrugada com **2 ciclos vencedores seguidos: #30 `9–5 / 64,3%` e #31 `5–4 / 55,6%`, recorde histórico PPO `+40,08` em `best.pt`, e Ciclo #32 abrindo saldo positivo `+1,9%` com `18,3%` de acerto e `41 vs 37` KOs de barra**) consolidaram a configuração final:
  - Curto alcance (`<0.21`): **`COMBO_112` (`1,1,2` em 7f, `+44,6%` líquido)**, **`LOW_MIXUP` (`F+4,2,3`, `+78,9%` a `+160,3%` líquido)** e **`THROW` pontual no `guard_break` (`+25,3%`)** (jab `1` solitário e `B+2` contidos para não vazar no neutro).
  - Médio alcance (`0.21..0.34`): **`COMBO_112` (`+2,0`)** e **`LOW_MIXUP` (`+1,5..+1,7`)** (`OVERHEAD_STRIKE -1,4`, `FRONT_PUNCH -2,0`, `COMBO_F34/B14 -3,4`, `SPEAR_AMP_COMBO -3,8` e `WALK_FORWARD -3,0` suprimidos).
  - Longo alcance (`>0.34`): **`JUMPKICK_COMBO` (`>0.36`, `+127,5%` a `+237,4%` líquido)**, **`HELLPORT_AMP_COMBO` dosado** e **`ROLL_ESCAPE` com barra**.
  - Defesa anti-tartaruga & anti-Overhead: trava `block_streak >= 1` no neutro (`block_commit_steps == 0`) combinada com **`block_commit_steps = 2`** em combos reais (`dmg_taken >= 6%`), mantendo `BLOCK_HIGH` perto/médio (`<=0.38`) vs `F+2` Overhead e `BLOCK_LOW` acima de `0.38` (Slide).
  - Extensores pós-*hit-confirm* (`combo_follow_steps > 0`): **`COMBO_112`**, **`COMBO_212`**, **`LOW_MIXUP`** e **`FATAL_BLOW` (`LT+RT`, quando `P1_HP <= 31%` e `dist <= 0.32`)** (`OVERHEAD_STRIKE` reduzido para `+0,4`).
  - Memória `recent_attacks(maxlen=6, -1.2)` e `recent_punished(maxlen=3)` mantém a variação alta para impedir *Bloqueio Perfeito*.
- **Guarda Dinâmica por Distância (`BLOCK_HIGH` / `BLOCK_LOW`):**
  - Padrão reativo em `BLOCK_HIGH` no curto/médio alcance (`<=0.38`) contra o *Overhead* (`F+2`) de `30,4%` do Sub-Zero, alternando automaticamente para `BLOCK_LOW` acima de `0.38` (*Ice Slide*) ou quando a guarda alta é aberta por 2 passos contínuos antes do contra-ataque de `7f`.
- **Recuperação Automática de Pause / Menu (`MenuNavigator` + Fallback Determinístico):**
  - Se o jogo entrar em tela de Pause, Lista de Golpes ou pós-luta (`MatchPhase.MENU`), combina o modelo de visão (`start`/`bk`/`fk`) com um ciclo determinístico (`Start` -> `bk` Bolinha/B -> `Esc` -> `fk` A/X) até retornar ao combate.
- **Telemetria, Estudo do Oponente e Registro de Flawless:**
  - `logs/session_latest.jsonl` & `logs/history/`: histórico passo a passo de distância, HP, ações e dano líquido (`36` sessões, `81.759` steps).
  - `logs/opponent_study.json`: taxa de bloqueio/acerto da CPU, golpes mais eficientes e golpes mais punidos.
  - `logs/coach_thoughts.jsonl`: raciocínio estruturado de cada leitura tática do Coach Ollama (`huihui_ai/qwen3.5-abliterated:9b`).
  - `logs/flawless_history.jsonl`: criado automaticamente com carimbo exato (`YYYY-MM-DD HH:MM:SS`) ao registrar uma vitória **Flawless** limpa (`0` registradas nos Ciclos #1–#32; melhor marca até aqui: `P1=100% vs P2=0%` com `1%` sofrido no Ciclo #25 Round #6).
  - [docs/pro_player_study.md](docs/pro_player_study.md): caderno completo dos Ciclos #1–#32 + auditoria técnica de percepção.
  - [training_history.html](training_history.html): painel visual interativo tema **MK11** (offline) consolidando todas as 36 sessões (`81.759` steps da IA + `7.320` steps humanos), auditoria de percepção, melhores/piores golpes e gráfico de evolução completa.

---

## Auditoria de Percepção da IA (Pós-Ciclo #32)

O cruzamento dos **39 testes unitários** com os **81.759 steps reais** em `logs/history/` revelou **7 gargalos de percepção** que limitam o teto atual da IA (detalhes completos em [docs/pro_player_study.md](docs/pro_player_study.md#auditoria-t%C3%A9cnica-de-percep%C3%A7%C3%A3o-da-ia-p%C3%B3s-ciclo-32--81759-steps--39-testes)):

1. **Instabilidade de `facing` & fallback de distância:** `6.431` trocas de lado (1 a cada `12,7` steps, com `805` ping-pongs em 2 steps) e `11,6%` (`9.489` steps; `18,3%` na Sessão #36) travados no fallback `dist = 0.28` porque o crop `y=0.42..0.72` perde saltos e a máscara amarela + `np.diff(gray)` sem subtração de fundo sofre com fogo/cordas do cenário.
2. **Oclusões de HP sem filtro no `RewardCalculator`:** `936` quedas >25% no P1 (`820` reversões >+25% no step seguinte) e `963` no P2 (`824` reversões) em `FIGHTING`; o filtro `<= 0.45` de `loop.py` não protege o `RewardCalculator` nem impede que `_last_stable_fight_hud` / `prev_hp` sejam sobrescritos pelo frame ocluído.
3. **Leitura binária do Meter Ofensivo e ausência do Meter Defensivo:** `97,4%` das leituras de `p1_mtr` caíram em `0.51` ou `0.02`, e `mk11.yaml` não possui ROI para a barra horizontal **Defensiva** (escudo) exigida por `ROLL_ESCAPE`.
4. **`MatchPhase.UNKNOWN` excessivo (`9,5%`):** `7.780` steps em `unknown` zeram `damage_dealt`/`damage_taken` no `RewardCalculator` durante *Krushing Blows*, arremessos e banners.
5. **Rede Neural cega para distância/cor/defesa:** `FrameStacker` usa cinza `160x90` com `dt` variável (`66ms` a `580ms`) e `TELEMETRY_DIM=6` não recebe `est_dist` nem meter defensivo.
6. **Contaminação do PPO em bloqueios forçados:** `block_commit_steps > 0` grava `log_prob = -1.0` e `value = 0.0` artificiais no `_RolloutBuffer`, além de mismatch entre logits mascarados/enviesados na coleta e logits puros no `evaluate_actions()`.
7. **Alucinações residuais do Coach VLM & lacuna de testes:** `3/52` pensamentos em `coach_thoughts.jsonl` citaram `"0% HP"` com lutadores vivos e os `39` testes atuais cobrem apenas barras sintéticas limpas sem oclusão nem ruído de cenário.

> **Nota:** Utilize exclusivamente em modos **offline / treino / vs CPU** para aprendizado e experimentação.

---

## Testes

```bash
ruff check .
pytest -v
```
