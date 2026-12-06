# Push live_scene.json to Khang's machine whenever it changes.
# Run from the repo folder:  .\glasses_memory\push_scene.ps1        (Ctrl+C to stop)
# Options: -File live_scene.json -Remote khang@172.17.40.64 -RemotePath ~/seeing-together/live_scene.json -Log push_log.csv
param(
  [string]$File = "live_scene.json",
  [string]$Remote = "khang@172.17.40.64",
  [string]$RemotePath = "~/seeing-together/live_scene.json",
  [double]$Interval = 0.5,
  [string]$Log = "push_log.csv"   # one row per push and per desk change, laptop clock (epoch s)
)
if (-not (Test-Path $Log)) { "epoch,time,push,event,object,from,to" | Set-Content -Encoding ASCII $Log }
function Now-Epoch { [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 }
$full = (Resolve-Path $File -ErrorAction Stop).Path
Write-Host "Watching $full -> ${Remote}:$RemotePath   (Ctrl+C to stop)"
$last = 0; $n = 0
$prev = @{}   # object id -> "place_id|last_seen" from the previous push

function Show-Changes($path, $epoch, $pushNo) {
  # Print which objects were seen or moved since the last push.
  try { $scene = Get-Content $path -Raw | ConvertFrom-Json } catch { return }
  foreach ($p in $scene.objects.PSObject.Properties) {
    $o = $p.Value
    $key = "$($o.place_id)|$($o.last_seen)"
    $old = $script:prev[$p.Name]
    if ($old -and $old -ne $key) {
      $oldPlace = $old.Split('|')[0]
      if ($oldPlace -ne $o.place_id) {
        Write-Host ("           MOVED {0}: {1} -> {2}" -f $p.Name, $oldPlace, $o.place_id) -ForegroundColor Yellow
        Add-Content $script:Log ("{0:F3},{1},{2},moved,{3},{4},{5}" -f $epoch, (Get-Date -Format HH:mm:ss.fff), $pushNo, $p.Name, $oldPlace, $o.place_id)
      } else {
        $xy = if ($o.pose_3d) { " ({0:N2}, {1:N2})" -f $o.pose_3d.x, $o.pose_3d.y } else { "" }
        Write-Host ("           seen  {0} @ {1}{2}" -f $p.Name, $o.place_id, $xy) -ForegroundColor DarkGray
      }
    }
    $script:prev[$p.Name] = $key
  }
}
while ($true) {
  if (Test-Path $full) {
    $t = (Get-Item $full).LastWriteTimeUtc.Ticks
    if ($t -ne $last) {
      # copy to a temp name, then rename, so the robot never reads a half-copied file
      Write-Host ("[{0}] change seen, copying..." -f (Get-Date -Format HH:mm:ss))
      scp -q -o BatchMode=yes -o ConnectTimeout=5 $full "${Remote}:${RemotePath}.tmp"
      if ($LASTEXITCODE -eq 0) {
        # -n -T: do not read the console; without them ssh can wait forever after mv finishes
        ssh -n -T -o BatchMode=yes -o ConnectTimeout=5 $Remote "mv -f ${RemotePath}.tmp $RemotePath"
      }
      if ($LASTEXITCODE -eq 0) {
        $n++; $last = $t
        $ep = Now-Epoch
        Write-Host ("[{0}] pushed #{1}" -f (Get-Date -Format HH:mm:ss), $n)
        Add-Content $Log ("{0:F3},{1},{2},push,,," -f $ep, (Get-Date -Format HH:mm:ss.fff), $n)
        Show-Changes $full $ep $n
      } else {
        Write-Host ("[{0}] push FAILED, retrying" -f (Get-Date -Format HH:mm:ss)) -ForegroundColor Red
        Start-Sleep -Seconds 2
      }
    }
  }
  Start-Sleep -Milliseconds ([int]($Interval * 1000))
}
