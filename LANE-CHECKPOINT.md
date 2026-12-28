# LANE-CHECKPOINT — tsugi threshold guards 1228

状態: 実装済み・検証完了（最終コミット前）
ブランチ: `lane/tsugi-threshold-guards-1228`
起点: 現行 main `13a6df6`

## 検証入口

- `FEATURE-MAP.md` 4.3: `python3 tests/correctness/run.py`、`python3 verify.py`、必要に応じて `ruff check python/ verify.py tests/ examples/`
- `verify.py`: 不変条件チェッカ。テストは挙動、verify は主張の契約。
- CPU 経路のみ検証する。torch/実 GPU 経路は触らない。

## 着手時に grep で特定した編集対象（正の列挙）

実装ファイル:
- `python/tsugi/attribution.py` — `bisect_onset`
- `python/tsugi/blame.py` — `compare_accuracy`

回帰テストファイル:
- `tests/correctness/test_attribution.py`
- `tests/correctness/test_blame.py`

新規テストファイルは追加しない（既存テスト関数内へ回帰ケースを足し、docs のテスト件数を変えない方針）。

## 修正前の再現証拠（2026-12-28, CPU, PYTHONPATH=python）

### `bisect_onset` の `tol`

同一 prefix（発散ゼロ）でも:

- `tol=-1.0` → `0`（onset ありと誤判定）
- `tol=NaN` → `4`（5層の最終層を onset として誤判定）
- `tol=+inf` → `None`（この入力では clean なので顕在化しない）

layer 2 で発散 10.0 を入れた入力では:

- 正常な `tol=0.0` → `2`（期待どおり）
- `tol=-1.0` → `0`（onset を早すぎる層へ誤帰属）
- `tol=NaN` → `4`（onset を最終層へ誤帰属）
- `tol=+inf` → `None`（発散 10.0 を見逃す fail-open）
- `tol=1e308` → `None`（有限巨大値。数学的には「非常に緩い許容」として一貫）

### `compare_accuracy` の `ratio_threshold`

`dist_a=0.2`, `dist_b=0.3`（ratio=1.5）では:

- `ratio_threshold=1.2` → `closer=A`（正常な制御）
- `ratio_threshold=2.0` → `closer=TIED`（正常な制御）
- `ratio_threshold=NaN` → `closer=A`（TIED 判定が常に偽になり、方向不明を検出できない）
- `ratio_threshold=+inf` → `closer=TIED`（どれほど大きな比でも常に TIED になる）

等距離 `dist_a=dist_b=0.2`（ratio=1.0）では:

- `ratio_threshold=0.0` → `closer=B`（等距離なのに B 側へ責帰）
- `ratio_threshold=-1.0` → `closer=B`（同上）
- `ratio_threshold=NaN` → `closer=B`（同上）
- `ratio_threshold=+inf` → `closer=TIED`

## 修正前テスト失敗（回帰テストの負の確認）

既存テスト関数内へ回帰ケースを追加し、実装修正前に実行:

- `python3 tests/correctness/test_attribution.py` → 36/37, rc=1。`test_bisect_onset_no_perturbation` が `tol` を拒否しないため FAIL。
- `python3 tests/correctness/test_blame.py` → 20/21, rc=1。`test_ratio_threshold_controls_tied` が `ratio_threshold` を拒否しないため FAIL。

## 実装内容

- `python/tsugi/attribution.py`: `bisect_onset` 入口で `_validate_finite_nonnegative("tol", tol)`。NaN・±inf・負値を引数名つき ValueError で拒否し、0 と有限巨大値は従来どおり受理。
- `python/tsugi/blame.py`: `compare_accuracy` 入口で `_validate_positive_finite("ratio_threshold", ratio_threshold)`。0・負数・NaN・±inf を拒否し、正の有限値（有限巨大値を含む）は受理。
- 回帰テストは既存テスト関数内へ追加したため、テスト関数数・README/docs 件数は不変。

## 修正後の実測

- `python3 tests/correctness/test_attribution.py` → 37/37 passed, rc=0。
- `python3 tests/correctness/test_blame.py` → 21/21 passed, rc=0。
- 直接プローブ: `bisect_onset` は dirty 入力で `tol=0.0` → onset 2、`tol=1e308` → None、負値/NaN/±inf → 理由つき ValueError。`compare_accuracy` は `ratio_threshold=1.2` → A、2.0/1e308 → TIED、0/負値/NaN/±inf → 理由つき ValueError。
- `python3 tests/correctness/run.py` → CPU suites PASS (28 files)、hardware required SKIP 2, rc=0。
- `python3 verify.py` → VERIFY PASS: 168/168 invariants, rc=0。
- `PYTHONPATH=python python3 examples/audit_demo.py` → rc=0, 69 lines。
- `PYTHONPATH=python python3 -m tsugi.portcheck examples/user_kernel.py` → rc=0, 29 lines。
- examples smoke (`matmul.py`, `user_kernel.py`, `audit_demo.py`) → rc=0。
- `ruff check python/ verify.py tests/ examples/` → rc=1, 188 errors。既存の広範な lint 失敗（import ordering 等）で、このレーンの対象外。`python/tsugi/blame.py` には指摘なし。`python/tsugi/attribution.py` の import ordering 指摘は今回の編集行前からある既存配置。

## 残段

1. 実装とチェックポイントをコミットして push する。
2. `REPORT.md` を未コミットのまま作成する。
