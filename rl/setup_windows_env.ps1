param(
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv",
    [switch]$ForceRecreate,
    [switch]$SkipOptionalIntegrations,
    [switch]$RunImportCheck = $true
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$venvPath = Join-Path $scriptDir $VenvDir
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$tempRoot = Join-Path $scriptDir ".tmp"
$torchIndex = "https://download.pytorch.org/whl/cu128"

New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$env:TMP = $tempRoot
$env:TEMP = $tempRoot

function Invoke-Step {
    param(
        [string]$Title,
        [scriptblock]$Action
    )
    Write-Host ""
    Write-Host "=== $Title ==="
    & $Action
}

function Invoke-Native {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

function Invoke-VenvPip {
    param(
        [string[]]$Arguments
    )
    Invoke-Native $PythonExe (@("-m", "pip", "--python", $venvPython) + $Arguments)
}

if ($ForceRecreate -and (Test-Path $venvPath)) {
    Remove-Item -Recurse -Force $venvPath
}

if (-not (Test-Path $venvPython)) {
    Invoke-Step "Create virtual environment" {
        Invoke-Native $PythonExe @("-m", "venv", "--without-pip", $venvPath)
    }
}

Invoke-Step "Upgrade packaging tools" {
    Invoke-VenvPip @("install", "--upgrade", "pip", "setuptools", "wheel")
}

Invoke-Step "Install PyTorch (CUDA 12.8 wheel)" {
    Invoke-VenvPip @("install", "--upgrade", "torch", "--index-url", $torchIndex)
}

$corePackages = @(
    "numpy>=1.26",
    "gymnasium>=1.0,<1.3",
    "stable-baselines3==2.7.1",
    "sb3-contrib==2.7.1",
    "tensorboard>=2.17,<2.21",
    "matplotlib>=3.8,<3.11",
    "tqdm>=4.66,<5.0",
    "rich",
    "pytest>=8.0,<9.0"
)

Invoke-Step "Install RL training dependencies" {
    Invoke-VenvPip ( @("install", "--upgrade") + $corePackages )
}

Invoke-Step "Install local package in editable mode" {
    Invoke-VenvPip @("install", "-e", ".", "--no-deps")
}

if (-not $SkipOptionalIntegrations) {
    $optionalPackages = @(
        "huggingface-sb3>=3.0",
        "huggingface-hub>=0.20",
        "trackio>=0.1"
    )

    try {
        Invoke-Step "Install optional integrations" {
            Invoke-VenvPip ( @("install", "--upgrade") + $optionalPackages )
        }
    }
    catch {
        Write-Warning "Optional integrations failed to install. Core training stack is still usable."
        Write-Warning $_
    }
}

if ($RunImportCheck) {
    Invoke-Step "Verify imports and CUDA visibility" {
        & $venvPython -c @'
import sys
import torch
import gymnasium
import stable_baselines3
import sb3_contrib

print('python=' + sys.executable)
print('torch=' + torch.__version__)
print('cuda_available=' + str(torch.cuda.is_available()))
if torch.cuda.is_available():
    print('cuda_device=' + torch.cuda.get_device_name(0))
print('gymnasium=' + gymnasium.__version__)
print('stable_baselines3=' + stable_baselines3.__version__)
print('sb3_contrib=' + sb3_contrib.__version__)
'@
    }
}

Write-Host ""
Write-Host "Environment ready."
Write-Host "Activate with:"
Write-Host "  $venvPath\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Then run a smoke test with:"
Write-Host "  python -m pytest battleship_env/test_env.py agents/test_agents.py -q"
