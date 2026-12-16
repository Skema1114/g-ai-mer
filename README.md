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
2. Instale Python 3.11+ e PyTorch com CUDA 12.x, depois instale o projeto:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ml,windows,dev]"
```

3. Garanta que o **Ollama** está rodando e baixe um modelo multimodal / texto leve para o Coach:

```powershell
ollama pull qwen2.5vl:7b
ollama pull qwen2.5:7b
```

4. Verifique tudo com:

```bash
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

3. **Deixar a IA jogar usando o melhor checkpoint + Coach Ollama:**
   ```powershell
   gaimer play --config configs/mk11_windows.yaml --ckpt checkpoints/mk11/best.pt --launch
   ```

> **Nota:** Utilize exclusivamente em modos **offline / treino / vs CPU** para aprendizado e experimentação.

---

## Testes

```bash
pytest -v
```
