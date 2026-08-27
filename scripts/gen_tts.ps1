<#
.SYNOPSIS
  Generate placeholder evaluation audio with the Windows SAPI voices.

.DESCRIPTION
  Reads data/eval/sentences.jsonl and synthesises one WAV per sentence per
  voice, at 16 kHz / 16-bit / mono -- the format every ASR engine here wants,
  so nothing has to resample (and we avoid needing ffmpeg at all).

  It reads the "read" field, not "ref". That is the whole point: "ref" spells
  the technical terms in ASCII, and SAPI would pronounce those in English,
  which is not the sound the engine has to cope with. "read" spells them in
  katakana, so the synthesised audio carries the Japanese-accented pronunciation
  that actually triggers the katakana-output problem we are measuring.

  These clips are a smoke test and a relative ranking aid only. Synthetic
  speech is over-articulated, evenly paced and noise-free; real recordings will
  score worse across the board. Record yourself before trusting an absolute
  number.

.EXAMPLE
  pwsh scripts/gen_tts.ps1 -Voices Ayumi
  pwsh scripts/gen_tts.ps1 -Voices Ayumi,Ichiro,Haruka,Sayaka -Rate -1
#>
[CmdletBinding()]
param(
    [string[]] $Voices = @('Ayumi'),
    # SAPI rate: -10 (slowest) .. 10 (fastest). 0 is the default cadence.
    [int] $Rate = 0,
    [string] $Sentences = "$PSScriptRoot/../data/eval/sentences.jsonl",
    [string] $OutDir = "$PSScriptRoot/../data/eval/wav"
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$installed = @{}
$probe = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($v in $probe.GetInstalledVoices()) { $installed[$v.VoiceInfo.Name] = $true }
$probe.Dispose()

# 16 kHz, 16-bit, mono PCM.
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

$lines = Get-Content -LiteralPath $Sentences -Encoding UTF8 | Where-Object { $_.Trim() }
$made = 0

foreach ($voice in $Voices) {
    # Accept both the short name and the full SAPI name.
    $full = if ($installed.ContainsKey($voice)) { $voice } else { "Microsoft $voice" }
    if (-not $installed.ContainsKey($full)) {
        Write-Warning "voice not installed: $voice (have: $($installed.Keys -join ', '))"
        continue
    }

    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice($full)
    $synth.Rate = $Rate

    foreach ($line in $lines) {
        $row = $line | ConvertFrom-Json
        $path = Join-Path $OutDir "$($row.id)__$voice.wav"
        $synth.SetOutputToWaveFile($path, $format)
        $synth.Speak($row.read)
        $made++
    }

    $synth.SetOutputToNull()
    $synth.Dispose()
    Write-Host "voice $voice done"
}

Write-Host "wrote $made wav files to $OutDir"
