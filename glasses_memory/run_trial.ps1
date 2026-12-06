# Run one lab scenario: reset the scene to the initial layout, then start the glasses writer
# with its own log in trials\<Id>.jsonl. Stop with Ctrl+C when the scenario is done.
# Usage (repo folder):  .\glasses_memory\run_trial.ps1 E1
#   repeats get _r2, _r3 ... automatically.  -NoReset keeps the current scene.
param(
  [Parameter(Mandatory = $true, Position = 0)][string]$Id,
  [string]$Initial = "initial_scene_khang.json",
  [switch]$NoReset
)
New-Item -ItemType Directory -Force trials | Out-Null
$name = $Id; $k = 1
while (Test-Path "trials\$name.jsonl") { $k++; $name = "${Id}_r$k" }
if (-not $NoReset) {
  if (-not (Test-Path $Initial)) { throw "missing $Initial (download it from Khang's machine first)" }
  Copy-Item $Initial live_scene.json -Force
  Write-Host "scene reset from $Initial"
}
Write-Host "trial $name  ->  trials\$name.jsonl   (Ctrl+C when done)" -ForegroundColor Cyan
python -m glasses_memory.live --scene live_scene.json --imu-fix --log "trials\$name.jsonl"
