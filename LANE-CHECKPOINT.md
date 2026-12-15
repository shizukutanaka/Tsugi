# LANE-CHECKPOINT: tsugi-derive-tolerance

## 状態: 完了

## 済んだ段階
- 作業ツリーとブランチを確認: `lane/tsugi-derive-tolerance`、起点 `main f1c4ff4`。
- 先行履歴に `92ffbe1 fix(tolerance): reject invalid tolerance inputs` と `fb5aec0` による derive_tolerance 入力ガードのマージが見つかった。本レーンで再現・独立確認する前の一次情報候補として扱う。

## 再現の実測（一次情報）
- 入力ガード直前 `d18e83f` では `noise_floor=inf` が `atol=inf` として返った（`nan`/`負値`は `max()` に吸収されて黙って無視）。
- 現在 HEAD `f1c4ff4` では `noise_floor/scale/safety/K` の nan/inf/負値は入口で `ValueError`。したがってレーン前提の「非有限入力が通る」は現在 main では既に偽。
- ただし公開されている導出中間値 `expected_gemm_abs_error` は入口ガードのみで出力ガードがなく、有限でも巨大な入力で `inf`/`nan` を返すことを現 HEAD で再現（例: `K=1e8, scale=1e308` → `inf`）。`derive_tolerance` 最終形は弾くが、中間値経路に同型が残る。

## 完了した是正と検証
- `expected_gemm_abs_error` の非有限出力を理由つき `ValueError` に変更。
- 既存 overflow 回帰テストへ中間値経路・near-limit・通常代表値の固定を追加。
- サンドボックスで `test_tolerance.py` 11/11 PASS、`tests/correctness/run.py` CPU 28/28 files PASS（GPU 2 件 SKIP）、`verify.py` 168/168 PASS を確認。
- `REPORT.md` を作成済み。

## 終了条件
- REPORT.md 作成済み。
- 実装・検証済み。このファイルを含めてブランチへコミットし push する。
