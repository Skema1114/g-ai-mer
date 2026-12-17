<#
.SYNOPSIS
    Inicia o agente autônomo gAImer no Windows 11 (MK11).

.EXAMPLE
    .\scripts\play.ps1
    .\scripts\play.ps1 -Steps 5000 -Launch
    .\scripts\play.ps1 -Checkpoint checkpoints\mk11\best.pt -NoLaunch
#>
[CmdletBinding()]
param(
    [string]$Config = "configs\mk11_windows.yaml",
    [string]$Checkpoint = "",
    [int]$Steps = 3000,
    [int]$AntiStall = 4,
    [int]$MaxRepeat = 2,
    [switch]$Deterministic,
    [switch]$NoOnlineLearn,
    [switch]$Launch,
    [switch]$NoLaunch,
    [switch]$NoOllamaStart
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$GaimerExe = Join-Path $RepoRoot ".venv\Scripts\gaimer.exe"
if (-not (Test-Path $GaimerExe)) {
    Write-Host "[ERRO] Ambiente virtual não encontrado em: $GaimerExe" -ForegroundColor Red
    Write-Host "Crie o .venv e instale o projeto conforme o README.md." -ForegroundColor Yellow
    exit 1
}

# Resolve checkpoint automaticamente se não for informado
if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $candidates = @(
        "checkpoints\mk11\best.pt",
        "checkpoints\mk11\latest.pt",
        "checkpoints\mk11\bc_init.pt",
        "checkpoints\sim\best.pt",
        "checkpoints\sim\latest.pt",
        "checkpoints\sim\bc_init.pt"
    )
    foreach ($cand in $candidates) {
        $full = Join-Path $RepoRoot $cand
        if (Test-Path $full) {
            $Checkpoint = $cand
            break
        }
    }
}

$CheckpointPath = ""
if (-not [string]::IsNullOrWhiteSpace($Checkpoint)) {
    $CheckpointPath = if ([System.IO.Path]::IsPathRooted($Checkpoint)) {
        $Checkpoint
    } else {
        Join-Path $RepoRoot $Checkpoint
    }
}

if ([string]::IsNullOrWhiteSpace($CheckpointPath) -or -not (Test-Path $CheckpointPath -PathType Leaf)) {
    Write-Host "[ERRO] Nenhum checkpoint (.pt) encontrado para rodar o play." -ForegroundColor Red
    Write-Host ""
    Write-Host "Crie um checkpoint primeiro usando uma das opções abaixo:" -ForegroundColor Yellow
    Write-Host "  1) Gravar partidas suas no MK11 + treinar Behavioral Cloning:"
    Write-Host "     .\.venv\Scripts\gaimer.exe record --config $Config --steps 3600"
    Write-Host "     .\.venv\Scripts\gaimer.exe train-bc --config $Config --epochs 10"
    Write-Host "  2) Ou gerar um checkpoint inicial rápido no simulador:"
    Write-Host "     .\.venv\Scripts\gaimer.exe sim-demo --episodes 5"
    Write-Host "     .\.venv\Scripts\gaimer.exe train-bc --config configs\sim_dev.yaml --epochs 8"
    Write-Host ""
    Write-Host "Depois rode novamente passando -Checkpoint <caminho.pt> ou salvando em checkpoints\mk11\best.pt." -ForegroundColor Cyan
    exit 1
}

# Garante que o servidor Ollama está ativo se estiver habilitado na config
$StartedOllama = $null
if (-not $NoOllamaStart) {
    $ollamaReachable = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
        $ollamaReachable = $true
    } catch {
        $ollamaReachable = $false
    }

    if (-not $ollamaReachable) {
        $ollamaCmd = Get-Command "ollama" -ErrorAction SilentlyContinue
        if ($ollamaCmd) {
            Write-Host "[gAImer] Iniciando Ollama em segundo plano..." -ForegroundColor Cyan
            $StartedOllama = Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden -PassThru
            Start-Sleep -Seconds 2
        } else {
            Write-Host "[AVISO] Ollama não encontrado no PATH; o Coach tático ficará em fallback." -ForegroundColor Yellow
        }
    }
}

# Decide se deve abrir o jogo via Steam automaticamente
$shouldLaunch = $false
if ($Launch) {
    $shouldLaunch = $true
} elseif (-not $NoLaunch) {
    $mkRunning = Get-Process -Name "MK11" -ErrorAction SilentlyContinue
    if (-not $mkRunning) {
        $shouldLaunch = $true
    }
}

$argsList = @(
    "play",
    "--config", $Config,
    "--ckpt", $CheckpointPath,
    "--steps", $Steps.ToString(),
    "--anti-stall", $AntiStall.ToString(),
    "--max-repeat", $MaxRepeat.ToString()
)
if ($NoOnlineLearn) {
    $argsList += "--no-online-learn"
} else {
    $argsList += "--online-learn"
}
if ($Deterministic) {
    $argsList += "--deterministic"
} else {
    $argsList += "--stochastic"
}
if ($shouldLaunch) {
    $argsList += "--launch"
}

Write-Host "[gAImer] Config:     $Config" -ForegroundColor Green
Write-Host "[gAImer] Checkpoint: $Checkpoint" -ForegroundColor Green
Write-Host "[gAImer] Steps:      $Steps" -ForegroundColor Green
Write-Host "[gAImer] Launch:     $shouldLaunch" -ForegroundColor Green
Write-Host ""

try {
    & $GaimerExe @argsList
    exit $LASTEXITCODE
} finally {
    if ($StartedOllama -and -not $StartedOllama.HasExited) {
        Write-Host "[gAImer] Encerrando instância temporária do Ollama..." -ForegroundColor DarkGray
        Stop-Process -Id $StartedOllama.Id -Force -ErrorAction SilentlyContinue
    }
}
