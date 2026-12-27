param(
    [Parameter(Mandatory)][string]$Project,
    [Parameter(Mandatory)][string]$Workspace
)
$ErrorActionPreference='Stop'
$dest=Join-Path $Workspace 'outputs/four_pollutants'
$python=Join-Path $Workspace 'work/e2_python3120/python.exe'
foreach ($mode in @('smoke','formal')) {
    foreach ($target in @('NO','NO2','PM10','CO')) {
        $folder=Join-Path $dest $target
        $opts=@('--project',$Project,'--out',$dest,'--target',$target,'--packages',
            (Join-Path $Workspace 'work/e2_env'),(Join-Path $Workspace 'work/e2_torch'),(Join-Path $Workspace 'work/e2_support'),'--resume')
        if ($mode -eq 'smoke') { $folder=Join-Path $folder 'smoke'; $opts+='--smoke' }
        $logs=Join-Path $folder 'logs'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        $steps=@('train','export','verify')
        if ($mode -eq 'smoke' -and $target -eq 'CO') {
            $logs=Join-Path $dest 'CO/supplemental_smoke/logs'
            New-Item -ItemType Directory -Path $logs -Force | Out-Null
            $steps=@('co_smoke')
        } elseif ($mode -eq 'smoke' -and (Test-Path "$logs/verification.json")) {
            $steps=@('verify')
        }
        foreach ($step in $steps) {
            & $python -B -X utf8 -u "$dest/reproduce/$step.py" @opts *> "$logs/$step.log"
            if ($LASTEXITCODE) {Get-Content -Encoding utf8 -Tail 16 "$logs/$step.log"; throw "$target / $mode / $step failed"}
        }
        $v=Get-Content -Raw "$logs/verification.json" | ConvertFrom-Json
        if($v.status -ne 'passed'){throw "$target / $mode verification incomplete"}
        Write-Output "$target / $mode verified"
    }
}
foreach ($target in @('NO','NO2','PM10','CO')) {
    & $python -B -X utf8 "$dest/reproduce/deliver.py" --target $target --project $Project --out $dest --packages (Join-Path $Workspace 'work/e2_env') (Join-Path $Workspace 'work/e2_torch') (Join-Path $Workspace 'work/e2_support') --resume
    if ($LASTEXITCODE) {throw "$target delivery failed"}
}
& $python -B -X utf8 "$dest/reproduce/summary.py" --out $dest
if ($LASTEXITCODE) {throw "summary failed"}
