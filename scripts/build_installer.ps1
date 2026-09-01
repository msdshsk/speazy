<#
.SYNOPSIS
  配布用インストーラを作る（spz-api を凍結 → NSIS でまとめる）。

.DESCRIPTION
  2 段構え。順番に意味がある。

    1. packaging/spz-api.spec  ->  dist/spz-api/         PyInstaller
    2. shell/src-tauri         ->  Speazy_x.y.z_x64-setup.exe

  tauri.conf.json の resources が dist/spz-api/ をそのまま指しているので、
  1 を飛ばすと **古い spz-api が入ったインストーラが黙って出来上がる**。
  だから既定では毎回 1 から回す。-SkipService はシェル側だけを直したとき用。

  出来上がったインストーラに入るのは、シェルと spz-api（Python ランタイム
  ごと）まで。モデル約 1.0 GB と llama.cpp のバイナリは入らないので、
  初回起動時に取得する必要がある。

.PARAMETER SkipService
  dist/spz-api を作り直さない。中身が最新だと分かっているときだけ。

.PARAMETER DebugBuild
  シェルをデバッグビルドで固める。NSIS の生成だけを速く確かめたいとき。
  （-Debug は CmdletBinding が既に持っているので使えない）
#>
[CmdletBinding()]
param(
    [switch] $SkipService,
    [switch] $DebugBuild
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

if (-not $SkipService) {
    Write-Host "[1/2] spz-api を凍結しています（PyInstaller）..." -ForegroundColor Cyan
    # spec 側で dist/ と build/ を掃除しないので、古い依存が居残らないよう
    # ここで消す。72 MB の作り直しは 1 分かからない。
    Remove-Item -Recurse -Force dist, build -ErrorAction SilentlyContinue
    uv run --group packaging pyinstaller --noconfirm packaging/spz-api.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller が失敗しました" }

    $exe = Join-Path $repo "dist\spz-api\spz-api.exe"
    if (-not (Test-Path $exe)) { throw "$exe が生成されませんでした" }
    # 診断は流すだけで、ビルドの合否には使わない。ビルド機にモデルが無いのは
    # 普通のことで、それを失敗と呼ぶとビルドが CI で通らなくなる。
    Write-Host "--- spz-api --selftest ---" -ForegroundColor DarkGray
    & $exe --selftest
} else {
    if (-not (Test-Path (Join-Path $repo "dist\spz-api\spz-api.exe"))) {
        throw "dist/spz-api がありません。-SkipService を外してください"
    }
    Write-Host "[1/2] spz-api の凍結をスキップしました" -ForegroundColor DarkYellow
}

Write-Host "[2/2] インストーラを作っています（cargo tauri build）..." -ForegroundColor Cyan
Push-Location (Join-Path $repo "shell")
try {
    # $args と $profile は PowerShell の自動変数なので使わない。
    $buildArgs = @("tauri", "build")
    if ($DebugBuild) { $buildArgs += "--debug" }
    & npx.cmd @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "tauri build が失敗しました" }
}
finally { Pop-Location }

$profileName = if ($DebugBuild) { "debug" } else { "release" }
$out = Join-Path $repo "shell\src-tauri\target\$profileName\bundle\nsis"
Get-ChildItem $out -Filter *.exe | ForEach-Object {
    Write-Host ("{0}  ({1:N1} MB)" -f $_.FullName, ($_.Length / 1MB)) -ForegroundColor Green
}
