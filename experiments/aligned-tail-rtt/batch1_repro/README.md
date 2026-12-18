# Batch 1 Reproduction Scripts (`A0–A2` + `B2 / B1 / B3 / C2`)

H100 NVL (`calc-server-01`) の既存 `vla-v2-2ad0cb1` ワークツリー（`vla2` コア無改変）を用いて、第一段階（CPU監査・再生）および第二段階（第一回一括測定）を実行するためのスクリプト・設定集です。

## 構成

- `a1_reaggregate.py` — **A1**: `vla2` の `report.json` / `*-report.tar.gz` から統一指標（$G, E, D, U, N_{\mathrm{req}}, P, V, W, \mathrm{RTT}, \mathrm{Offset}, \mathrm{Age}, \mathrm{Energy}$ および $D/G$・$U/G$・その他破棄率・終端後未完了率の分離）を再集計
- `a2_rtt_rounding_replay.py` — **A2**: 既存 RTT ログに対する `floor` / `half_up` / `ceil` の CPU 再生（`--simulate-4090` で RTX 4090 Table 7 周期移植の事前シミュレーションも可）
- `run_batch1.sh` — **H100 実行ラッパー**: `doctor --energy`、A0 確認/出力、上流 `audit --require-complete` ゲート付きの `plan-*`、`smoke` / `run` / `status` / `export`
- `configs/` — `vla.sh plan --config` 用の宣言的 JSON 設定一式
  - `b2_short_p25.json`（Short 3スイート × 25% × 2方式 ＋ 自動同期校正 = 900試行）
  - `b1_long_round.json`（Long 10/50% × `floor,ceil` = 400試行、Long `resolved.json` 再利用）
  - `b1_long_round_with_halfup.json`（Long 10/50% × `floor,half_up,ceil` = 600試行）
  - `b3_short_rtt_p10p50.json`（Short 3スイート × 10/50% × `rtt_drop_fifo` = 600試行、B2 `resolved.json` 再利用）
  - `c2_long_4090period.json`（Long `tasks=0,6` × 10/25/50% × RTX 4090 Table 7 厳密周期 = 60試行）
  - `c2_long_h100ctrl.json`（任意: Long `tasks=0,6` × 10/25/50% × H100 周期のエネルギー付き対照 = 60試行）
