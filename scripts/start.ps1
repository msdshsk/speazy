<#
.SYNOPSIS
  音声入力を起動する（モデルサーバ → API → シェル）。

.DESCRIPTION
  3 つのプロセスを順に立ち上げる。

    llama-server  :8129   モデル。共有サービスなので、既に動いていれば再利用する
    spz-api        :8130   録音・変換・フィラー・語彙・ログ
    shell.exe             トレイ常駐・オーバーレイ・押しっぱなしキー

  このスクリプトは spz-api を前面で実行したまま留まる。Ctrl+C で止まる。

  規則は「**起こした側が解放する**」。起動前に llama-server が動いていたなら
  相乗りしただけなので触らず、動いていなかったなら 1.2 GB を返す。
  トレイから終了したときと結果が変わらないよう、シェル側の後始末
  （service.rs の kill_tree）とここを揃えてある。

  ★ `spz-server stop` は**記録されているサーバを、誰が起こしたかに関わらず**
  止める。だから「元から動いていたか」をこのスクリプト自身が覚えておく必要が
  ある。シェル側は プロセスツリーを辿るので、自分が起こしていないサーバには
  そもそも到達しない（Windows の親子関係が判定を代わりにやってくれる）。

.PARAMETER Key
  押しっぱなしキー。alt_r（既定）/ muhenkan（無変換）/ henkan（変換）/ vk:0x1D。
#>
[CmdletBinding()]
param(
    [string] $Key = "alt_r",
    [switch] $NoShell
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# リリース版を優先し、無ければデバッグ版。どちらも無ければリリース版をビルドする。
$release = Join-Path $repo "shell\src-tauri\target\release\shell.exe"
$debug   = Join-Path $repo "shell\src-tauri\target\debug\shell.exe"
$exe = if (Test-Path $release) { $release } elseif (Test-Path $debug) { $debug } else { $null }

if (-not $NoShell -and -not $exe) {
    Write-Warning "シェルが未ビルドです。リリース版をビルドします（初回は数分かかります）"
    Push-Location (Join-Path $repo "shell\src-tauri")
    cargo build --release
    Pop-Location
    $exe = $release
}
if ($exe -eq $debug) {
    Write-Host "デバッグ版で起動します（リリース版は cargo build --release）" -ForegroundColor DarkYellow
}

# 起動前に llama-server が動いていたか。動いていたなら他の誰かのものなので、
# 後始末では触らない。spz-api は「居れば相乗り、居なければ起こす」なので、
# この 1 行が「起こしたのは自分か」の答えになる。
$hadServer = $false
$modelState = Join-Path (Join-Path $HOME ".speazy") "model-server.json"
if (Test-Path $modelState) {
    $modelPort = (Get-Content $modelState -Raw | ConvertFrom-Json).port
    if ($modelPort) {
        try {
            Invoke-WebRequest "http://127.0.0.1:$modelPort/health" -TimeoutSec 2 -UseBasicParsing | Out-Null
            $hadServer = $true
        } catch {}
    }
}

$shell = $null
$api = $null
try {
    # spz-api を先に起こしてからシェルを出す。逆順だと、サービスが立ち上がる
    # までの数十秒間、シェルが「押しても無反応」の状態で表示されてしまう。
    Write-Host "spz-api を起動しています（初回はモデル読み込みで数秒）..." -ForegroundColor Cyan
    $api = Start-Process -FilePath "uv" -ArgumentList "run","spz-api" -PassThru -NoNewWindow
    $ready = $false
    foreach ($i in 1..180) {
        Start-Sleep -Seconds 1
        $port = $null
        $f = Join-Path (Join-Path $HOME ".speazy") "api.json"
        if (Test-Path $f) { $port = (Get-Content $f -Raw | ConvertFrom-Json).port }
        if ($port) {
            try {
                Invoke-WebRequest "http://127.0.0.1:$port/health" -TimeoutSec 2 -UseBasicParsing | Out-Null
                $ready = $true; break
            } catch {}
        }
        if ($api.HasExited) { break }
    }
    if (-not $ready) { Write-Warning "spz-api が起動しませんでした" }

    if (-not $NoShell) {
        $env:CODING_VOICE_KEY = $Key
        # 自分の pid を渡す。これが消えたらシェルも畳む、という約束にしておくと、
        # Ctrl+C で後始末が走らなかった場合でも取り残されない。
        $env:CODING_VOICE_PARENT_PID = $PID
        $shell = Start-Process -FilePath $exe -PassThru
        Write-Host "シェル起動 (pid $($shell.Id)) — $Key を押しながら話す / トレイから設定"
    }
    Write-Host "起動しました。停止は Ctrl+C。" -ForegroundColor Cyan
    $api.WaitForExit()
}
finally {
    if ($shell -and -not $shell.HasExited) {
        Stop-Process -Id $shell.Id -Force -ErrorAction SilentlyContinue
        Write-Host "シェルを停止しました"
    }
    if ($api -and -not $api.HasExited) {
        Stop-Process -Id $api.Id -Force -ErrorAction SilentlyContinue
        Write-Host "spz-api を停止しました"
    }
    if ($hadServer) {
        Write-Host "llama-server は元から動いていたので残しています（止めるなら uv run spz-server stop）"
    } else {
        # シェルを Stop-Process で落とすと Tauri の終了処理は走らないので、
        # llama-server は残る。ここで返さないと 1.2 GB が持ち主のいないまま残る。
        uv run spz-server stop | Out-Null
        Write-Host "llama-server を解放しました（このスクリプトで起こしたため）"
    }
}
