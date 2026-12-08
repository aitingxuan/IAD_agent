# 主流程（跨域，VLM 入环）Windows PowerShell
# 评测 Stage2 前，请把 config.eval.stage2_weights 指向 stage2.out
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "== [1/3] Stage1 end-to-end (source train, target zero-shot eval) =="
python -m src.cli stage1 --config config.yaml @args

Write-Host "== [2/3] Stage2 GRPO =="
python -m src.cli stage2 --config config.yaml @args

Write-Host "== [3/3] eval (Stage2: set eval.stage2_weights=stage2.pt) =="
python -m src.cli eval --config config.yaml @args
