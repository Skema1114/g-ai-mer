<#
.SYNOPSIS
    Grava partidas humanas (controle Xbox/XInput + teclado) e salva logs de estudo e demos .npz.
#>
[CmdletBinding()]
param(
    [string]$Config = "configs\mk11_windows.yaml",
    [int]$Steps = 4500,
    [int]$Countdown = 3
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$GaimerExe = Join-Path $RepoRoot ".venv\Scripts\gaimer.exe"
if (-not (Test-Path $GaimerExe)) {
    Write-Host "[ERRO] Ambiente virtual não encontrado em: $GaimerExe" -ForegroundColor Red
    exit 1
}

Write-Host "[gAImer Record] Gravando controle Xbox (XInput) + teclado por até $Steps steps..." -ForegroundColor Green
Write-Host "[gAImer Record] Pressione Ctrl+C no terminal ao terminar a luta." -ForegroundColor Yellow
& $GaimerExe record --config $Config --steps $Steps --countdown $Countdown
exit $LASTEXITCODE
