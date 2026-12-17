<#
.SYNOPSIS
    Treina a IA ao vivo diretamente contra o Mortal Kombat 11 (PPO) e salva em checkpoints\mk11\best.pt.

.EXAMPLE
    .\scripts\train_mk11.ps1
    .\scripts\train_mk11.ps1 -Steps 10240
    .\scripts\train_mk11.ps1 -InitCheckpoint checkpoints\mk11\latest.pt
#>
[CmdletBinding()]
param(
    [string]$Config = "configs\mk11_windows.yaml",
    [int]$Steps = 5120,
    [string]$InitCheckpoint = "",
    [switch]$NoOllamaStart
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$GaimerExe = Join-Path $RepoRoot ".venv\Scripts\gaimer.exe"
if (-not (Test-Path $GaimerExe)) {
    Write-Host "[ERRO] Ambiente virtual não encontrado em: $GaimerExe" -ForegroundColor Red
    exit 1
}

if ([string]::IsNullOrWhiteSpace($InitCheckpoint)) {
    foreach ($cand in @("checkpoints\mk11\latest.pt", "checkpoints\mk11\bc_init.pt")) {
        if (Test-Path (Join-Path $RepoRoot $cand)) {
            $InitCheckpoint = $cand
            break
        }
    }
}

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
        }
    }
}

$mkRunning = Get-Process -Name "MK11" -ErrorAction SilentlyContinue
if (-not $mkRunning) {
    Write-Host "[gAImer] Abrindo Mortal Kombat 11 via Steam..." -ForegroundColor Cyan
    Start-Process "steam://rungameid/976310"
    Write-Host "Entre em Luta -> Um Jogador -> Versus CPU (ou Treino) com o Scorpion." -ForegroundColor Yellow
    Write-Host "Aguardando 15s..." -ForegroundColor Yellow
    Start-Sleep -Seconds 15
} else {
    Write-Host "[gAImer] MK11 já aberto. Deixe em combate (Versus CPU) em 3s..." -ForegroundColor Green
    Start-Sleep -Seconds 3
}

$argsList = @(
    "train-rl",
    "--config", $Config,
    "--steps", $Steps.ToString()
)
if (-not [string]::IsNullOrWhiteSpace($InitCheckpoint)) {
    $argsList += @("--init-ckpt", $InitCheckpoint)
}

Write-Host "[gAImer] Iniciando treinamento ao vivo no MK11 ($Steps steps)..." -ForegroundColor Green
Write-Host "[gAImer] Checkpoint inicial: $(if ($InitCheckpoint) { $InitCheckpoint } else { 'Novo modelo (exploracao livre)' })" -ForegroundColor Green

try {
    & $GaimerExe @argsList
    exit $LASTEXITCODE
} finally {
    if ($StartedOllama -and -not $StartedOllama.HasExited) {
        Stop-Process -Id $StartedOllama.Id -Force -ErrorAction SilentlyContinue
    }
}
