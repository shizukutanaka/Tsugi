# LANE-CHECKPOINT — tsugi threshold guards 1228

状態: 再現完了・実装前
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

## 次段

1. まず回帰ケースを既存テスト関数へ追加し、修正前に落ちることを確認する。
2. 既存の同型ガード（`_validate_finite_nonnegative` / 必要なら既存の positive finite validator）の流儀に揃えて実装する。
3. 対象テスト → 全テスト → verify.py の順で検証する。
