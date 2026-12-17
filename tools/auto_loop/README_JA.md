# ローカル自動ループ（GitHub同期 → ローカル実験 → ローカルLLM分析・日報）

`tools/auto_loop/` は、**単一GPUのローカルPC（Windows + WSL2 / 7800X3D + RTX 4070 Super 12GB + RAM 64GB など）** で以下を自動実行するための軽量オーケストレータです。外部Pythonパッケージは不要（標準ライブラリのみ）です。

1. **GitHubから最新コミットを取得**（既定は分離された `git worktree` で実行するため、手元の作業ツリーを汚さない）
2. **ローカルLLMをVRAMから完全アンロード**（`Ollama` の `keep_alive: 0` + `nvidia-smi` 監視によるVRAM排他）
3. **事前テスト（Preflight）→ ローカル実験を実行**（タイムアウト時はプロセスグループごと終了）
4. **決定論的メトリクス集計**（`episodes.csv` / `*summary*.csv` / `*.json` をPythonで集計し、LLMの数値捏造を防止）
5. **ローカルLLM分析＆日報生成**（`.auto-loop-state/reports/YYYY-MM-DD.md` と `latest.md` に出力後、LLMを再度アンロード）

---

## 1. Windows + WSL2 側の準備（初回のみ）

### A. ローカルLLM（Ollama）の準備
Windows側またはWSL2内に Ollama を入れ、モデルを1つ取得します。

```bash
# VRAM 12GB（RTX 4070 Super）で安定・高速な推奨モデル
ollama pull qwen2.5-coder:14b
# または分析重視（RAM 64GB を活かした MoE）
# ollama pull qwen3:30b-a3b
```

Windows側で Ollama を動かす場合、WSL2 から `http://localhost:11434` でそのまま繋ぐには `%USERPROFILE%\.wslconfig` に以下を入れて `wsl --shutdown` するのが最も簡単です：

```ini
[wsl2]
networkingMode=mirrored
```

（NATモードのまま使う場合は、`config.json` の `api_base` / `ollama_base` を Windows ホストIPに変更してください。）

### B. 設定ファイルと方針ファイルの配置

リポジトリルート（WSL2側）で実行します：

```bash
mkdir -p .auto-loop-state
cp tools/auto_loop/config.example.json .auto-loop-state/config.json
cp tools/auto_loop/DIRECTION.example.md .auto-loop-state/DIRECTION.md
```

`.auto-loop-state/config.json` を環境に合わせて編集してください：
- `git.branch`: 追従したいGitHubブランチ名
- `experiment.command`: ローカルで回したいコマンド（`{python}`, `{output_dir}`, `{repo_root}` 等の変数展開に対応）
- `llm.model`: `ollama list` に表示されるモデル名

---

## 2. 動作確認と実行

### Step 1: 副作用なしの Dry-Run（計画確認）
```bash
python3 -m tools.auto_loop.runner --config .auto-loop-state/config.json --dry-run
```

### Step 2: 1回実行（GitHub取得 → ローカル実験 → LLM分析 → 日報）
```bash
# OpenVLA-OFT / LIBERO 用の venv の Python で実行すると {python} にその venv が使われます
/path/to/venv/bin/python -m tools.auto_loop.runner --config .auto-loop-state/config.json
```

主なオプション：
- `--force`: 同一 `(commit SHA, plan_hash)` で成功済みでも再実行する
- `--ref HEAD`: リモートではなく特定コミット/ブランチを対象にする
- `--skip-llm`: ローカルLLMを呼ばず決定論的メトリクス日報だけ出す
- `--keep-worktree`: 実行後に一時 `worktree` を消さず残す

---

## 3. 毎日の運用（日次バッチ + 方向転換）

1. **自動実行（例：毎日 02:00 に cron で起動）**
   ```cron
   0 2 * * * cd /home/<user>/vla-reproduction && /path/to/venv/bin/python -m tools.auto_loop.runner --config .auto-loop-state/config.json >> .auto-loop-state/cron.log 2>&1
   ```
   ※同じコミット・同じ実験設定で既に成功済みなら自動で `skipped_duplicate` となり無駄な再実行をしません。
2. **毎朝の確認（5分）**
   - `.auto-loop-state/reports/latest.md`（または `reports/YYYY-MM-DD.md`）を読む
   - `.auto-loop-state/DIRECTION.md`（必要なら `config.json` の実験条件）を書き換えて翌日に反映
3. **（任意）Discord / Slack 通知**
   - 環境変数 `AUTO_LOOP_WEBHOOK_URL` に Webhook URL を設定すると、完了時に1行サマリを送信します。

---

## 4. 将来 RTX 4000 Ada（VRAM 20GB）へ移行するとき

コード変更は不要です。`.auto-loop-state/config.json` の2箇所を変えるだけでそのままスケールします：
- `llm.model`: 20GBクラスのモデル（例：30B MoE Q4/Q5 や 24B〜32B Dense Q4）へ変更
- `experiment.command`: 必要に応じてタスク数・試行数の拡大や量子化オプションの変更
