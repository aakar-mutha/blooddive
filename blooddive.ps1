<#
.SYNOPSIS
    Launch bloodDive (Windows local-first computer-use agent powered by blood-npu).
.EXAMPLE
    .\blooddive.ps1 app
    .\blooddive.ps1 look
    .\blooddive.ps1 act "scroll down"
    .\blooddive.ps1 bench --live-npu
    .\blooddive.ps1 models download gemma4
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path (Split-Path -Parent $ScriptDir) "venv\Scripts\python.exe"

# Use the workspace venv only for HuggingFace Transformers: `gemma4_hf`, `download`, or `gemma4` while
# gemma4.exe isn't built yet. The native engine runs on the system Python without PyTorch.
$cfgFile = Join-Path $ScriptDir ".blooddive\config.json"
$cfgText = if (Test-Path $cfgFile) { Get-Content $cfgFile -Raw } else { "" }
$gemmaExe = Join-Path (Split-Path -Parent $ScriptDir) "blood-npu\gemma4\gemma4.exe"
if ($cfgText -match '"gemma4_exe"\s*:\s*("(?:[^"\\]|\\.)*")') {
    $gemmaExe = $Matches[1] | ConvertFrom-Json
}
$argLine = " $($ArgsList -join ' ') "
$wantsHf = ($argLine -match '[ =]gemma4_hf ') -or ($cfgText -match '"model_backend"\s*:\s*"gemma4_hf"')
$wantsGemma = ($argLine -match '[ =]gemma4 ') -or ($cfgText -match '"model_backend"\s*:\s*"gemma4"')
$useVenv = $wantsHf -or ($ArgsList -contains "download") -or ($wantsGemma -and -not (Test-Path $gemmaExe))
if ($useVenv -and (Test-Path $VenvPy)) {
    $Py = $VenvPy
} else {
    $Py = (Get-Command python).Source
}

$env:PYTHONPATH = $ScriptDir
if (-not $ArgsList -or $ArgsList.Count -eq 0) {
    $ArgsList = @("app")
}

& $Py -m blooddive @ArgsList
exit $LASTEXITCODE
