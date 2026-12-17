# CPU 受入結果・実機で残る確認

対象は c99cc9ebe967780e5c3842bf53146fb64f18d40e を基準とする v2。測定結果の報告と実装試験を区別する。以下の成功は**シミュレータ評価でのタスク成功率ではない**。

## ローカルで確認した内容

|対象|結果・内訳|
|---|---|
|新設 CLI・計画・実行管理・独立監査|31テスト通過。実際の loopback WebSocket、両モデルの模擬応答、合成 NVML、原子的な塊の取得を含む|
|旧版の回帰|aligned-tail-rtt 72、beyond_eval 79、H100 helper 43。slim 15 は43に含まれるため重複加算しない|
|操作・境界|全 L・K=8/10・各終端と到着前後など1,850組。旧 Step 2 の発火・適用・P/V・終了との照合384組、旧 Tail／p50 との同一模擬観測・RTT照合312組。いずれも上記テスト内|
|実行管理|CPU で実機インターフェースを模擬し serial/dual Smoke 各28本の後、B 300→C 500→D 700。同期各50本の封印を保持、実行 UID 重複なし。片方のワーカー障害後も他方の確定 UID を保持|
|条件展開|Long を30試行へ増やすと全4,200本のうち700本を参照し3,500本を追加。paper-grid 16,800、既定の研究用探索例 5,500。いずれも計画件数|
|既設資産・CPU 物理|固定 LIBERO の4 suite ×10 task ×50 初期状態の指紋を確認。Mesa CPU＋MuJoCo、模擬 Action で40タスク、各 suite の task 0/1 は14手、残り各1手、計144手。物理25/15 tickを確認。50ms/30ms のテストであり、モデル推論ではない|
|旧結果の再集計|Goal Pilot の既存表を読み、600本、成功507本、失敗93本、無効0・欠損0。別スナップショットの同期100本や aggregate を重複加算しない。生のサーバー証跡・アーカイブ外の再試行は判定対象外|
|README|42例と12入口のヘルプを確認。実機命令は dry-run に置き換え、未準備 doctor と校正前 keep の明示的拒否を確認。GitHub Actions 実行結果とは区別する|

環境：Python 3.10.22、NumPy 1.26.4、Pillow 10.4.0、websockets 15.0.1。CPU テストを先に行い、実機で再度短縮検証をする。実機コマンドの実行は自動化していない。

## 実機で未確認・対象外

1. 実 H100 の UUID/PCI/EGL、登録済み8群台帳・モデル重み・仮想環境の現物整合、排他、期限、利用枠、書き込み容量。worker の本物のプロセス連携、異種・同種並列の実測と真の同居負荷は未確認。
2. 実モデルのキュー RTT、エネルギー、成功率は未測定。NVML は合成サンプルのみ。実 NVIDIA ドライバ上の窓端、欠測、他プロセス混入検知は実機で確認。GPU のクロック固定・論文のコンパイル方式への置換は行わない。
3. サポートは H100 NVL、OpenVLA-OFT K=8、π0.5 K=10、既存の観測・物理・単一 pending に限定。GR00T/Cosmos と別機種向けアダプタ、多重推論、生成長変更、新しい制御則は未実装。原論文の Fig. 12/13 完全再現とは主張しない。
4. 旧実験は元のスキーマで維持。アーカイブの列が十分な Step 2 表だけを再集計し、それ以外の生データは従来入口へ案内。既存結果を v2 の完了 UID として流用しない。
5. 異なる指紋・トポロジ間の自動継承はしない。別アーカイブをまたぐ再試行の追跡は対象外。厳格モードの待機拒否をタスク失敗と混同せず、無効率・予定分母感度・再実行履歴を一緒に示す。

## CPU 物理統合試験（任意）

固定 LIBERO とシミュレータの bind 済み、ソフトウェア Mesa のある**専用 CPU 環境**だけで実行。モデルはロードしない。

~~~bash
cd experiments/aligned-tail-rtt
export CUDA_VISIBLE_DEVICES='' LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
bash h100.sh -m vla2.check_mesa
~~~
