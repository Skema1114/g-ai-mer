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

3. **Deixar a IA jogar e aprender ao vivo (Ciclo Contínuo / Treino Noturno Infinito):**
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
  - Experimentos comparativos (Ciclos #21–#30, validação longa em `5.280` steps) consolidaram o núcleo de velocidade **7 frames** com bloqueio estritamente reativo:
  - Curto alcance (`<0.21`): **`COMBO_112` (`1,1,2` em 7f, `21,5%` hits, `+10,4..+46,8%` líquido)**, **`FRONT_PUNCH` (`1` jab 7f, `+16,6%` líquido, `#1 EMA` em 5.280 steps)**, **`LOW_MIXUP` dosado (`F+4,2,3`, `+1,3`)** e **`OVERHEAD_STRIKE` raro (`B+2`)**.
  - Médio alcance (`0.21..0.34`): **`COMBO_112` (`+1,8`)**, **`FRONT_PUNCH` (`+0,3`)**, **`LOW_MIXUP` dosado (`+1,0..+1,3`)** e **`OVERHEAD_STRIKE` (`+0,2`)** (`BACK_KICK -2,2`, `FRONT_KICK -1,6`, `UPPERCUT -2,4`, `COMBO_F34/B14 -3,0` e `THROW` bruto suprimidos).
  - Longo alcance (`>0.34`): **`HELLPORT_AMP_COMBO` (`>0.54`, `+0,5`, `28,0%` hits)**, **`JUMPKICK_COMBO` (`>0.38`, `+1,6`)** e **`ROLL_ESCAPE` (`F+LT` com barra `>=35%`, `+23,6%` com `0%` sofrido)**.
  - Defesa anti-tartaruga & anti-Overhead (**Ciclo #30**): trava `block_streak >= 1` no neutro (`block_commit_steps == 0`) combinada com **`block_commit_steps = 2`** disparado em combos reais (`dmg_taken >= 6%`), mantendo `BLOCK_HIGH` perto/médio (`<=0.38`) vs `F+2` Overhead e `BLOCK_LOW` apenas acima de `0.38` (Slide).
  - Extensores pós-*hit-confirm* (`combo_follow_steps > 0`): **`COMBO_112`**, **`COMBO_212` (`+32,2%` em 5.280 steps)**, **`LOW_MIXUP`**, **`OVERHEAD_STRIKE`** e **`FATAL_BLOW` (`LT+RT`, quando `P1_HP <= 31%` e `dist <= 0.32`)**.
  - Memória `recent_attacks(maxlen=6, -1.2)` e `recent_punished(maxlen=3)` mantém variação anti-*Bloqueio Perfeito* sem enterrar ataques principais abaixo da guarda.
- **Guarda Dinâmica Balanceada (`BLOCK_HIGH` / `BLOCK_LOW`):**
  - Viés equalizado (`+0.3` / `+0.3`) com `preferred_block` inicial em `BLOCK_HIGH` e alternância automática para `BLOCK_LOW` por 2 passos contínuos ao sofrer ataques baixos (*Slide*) antes de contra-atacar.
- **Recuperação Automática de Pause / Menu (`MenuNavigator` + Fallback Determinístico):**
  - Se o jogo entrar em tela de Pause, Lista de Golpes ou pós-luta (`MatchPhase.MENU`), combina o modelo de visão (`start`/`bk`/`fk`) com um ciclo determinístico (`Start` -> `bk` Bolinha/B -> `Esc` -> `fk` A/X) até retornar ao combate.
- **Telemetria, Estudo do Oponente e Registro de Flawless com Horário:**
  - `logs/session_latest.jsonl` & `logs/history/`: histórico passo a passo de distância, HP, ações e dano líquido.
  - `logs/opponent_study.json`: taxa de bloqueio/acerto da CPU, golpes mais eficientes e golpes mais punidos.
  - `logs/coach_thoughts.jsonl`: raciocínio estruturado de cada leitura tática do Coach Ollama (`huihui_ai/qwen3.5-abliterated:9b`).
  - `logs/flawless_history.jsonl`: registra com carimbo exato de data/hora (`YYYY-MM-DD HH:MM:SS`) cada vitória/barra limpa **Flawless** alcançada tanto em rounds oficiais quanto em barras cheias no Modo Treino.

> **Nota:** Utilize exclusivamente em modos **offline / treino / vs CPU** para aprendizado e experimentação.

---

## Testes

```bash
ruff check .
pytest -v
```
