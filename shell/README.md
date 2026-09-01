# shell — Speazy のネイティブシェル

OS にしかできない 3 つだけを持つ Tauri アプリ。トレイ常駐、グローバルな
押しっぱなしキー、フォーカスを奪わないオーバーレイ。音声・転写・テキスト補正は
すべて spz-api 側にあり、境界は loopback の HTTP + WebSocket。

```
src/index.html      設定ウィンドウ
src/overlay.html    録音中に出る小さな表示
src-tauri/src/
  lib.rs            トレイ・オーバーレイ・押しっぱなしキーの組み立て
  hotkey.rs         ここだけが OS 依存（Windows の低レベルキーフック）
  service.rs        spz-api の起動と停止。同梱版とチェックアウト版の切り替え
```

## 開発

```bash
cargo build --release          # src-tauri で。start.ps1 が使うのはこれ
pwsh ../scripts/start.ps1      # spz-api ごと立ち上げる
```

`CODING_VOICE_API_EXE` に凍結済みの `spz-api.exe` を渡すと、インストーラを
作らずに同梱経路を試せる。

## 配布

インストーラの作り方はリポジトリ直下の README「配布用インストーラ」を参照。
`tauri.conf.json` の `resources` が `../../dist/spz-api/` を指しているので、
シェルだけをビルドしても中身は更新されない。`scripts/build_installer.ps1` が
2 段まとめて回す。
