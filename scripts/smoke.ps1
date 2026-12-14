param([ValidateSet('webqsp','cwq')][string]$Dataset='webqsp',[string]$Tag='smoke')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8='1'
$py=(Resolve-Path .venv/Scripts/python.exe).Path
& $py -m kgqa.local $Dataset --limit 12 --eval-limit 4
if ($LASTEXITCODE -ne 0){throw "View generation failed"}
& $py -m kgqa.matrix $Dataset --tag $Tag --arms A D S U --seeds 13 --limit=12 --eval-limit=4 --beam=3 --k=3 --epochs=1 --extra=0 --device=cuda --reps 100
if ($LASTEXITCODE -ne 0){throw "Matrix did not finish"}

