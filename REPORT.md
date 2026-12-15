# REPORT: tsugi-derive-tolerance

## 結論

レーン前提のうち「現行 main で `derive_tolerance` に `noise_floor=inf` 等の非有限入力が通る」は、実測では **偽**だった。起点 `main f1c4ff4` には先行修正 `92ffbe1` / merge `fb5aec0` の入口ガードが既に入っており、`noise_floor`・`scale`・`safety`・`K` の NaN/Inf/負値は `ValueError` で拒否される。

ただし同型の残存はあった。`derive_tolerance` が使い、かつ公開 API でもある導出中間値 `expected_gemm_abs_error` は、入力がすべて有限でも積が float64 範囲を超えると `inf` を返し、`inf × 0.0` 経路では `nan` を返した。最終 dict 側の `derive_tolerance` ガードだけでは、この中間値を直接使う経路を守れない。本レーンでは `expected_gemm_abs_error` の非有限出力を理由つき `ValueError` にする是正を入れた。公差の導出式・通常入力の数値結果・仕様・版数は変更していない。

## 再現の実測

### 入力ガード導入前の再現（一次情報）

`92ffbe1` の親 `d18e83f34eb4007acec1deca2d12c3c65c16c5d6` を `git archive` で一時展開し、現在ツリーとは別に probe した。

```text
noise_floor=inf:  RETURN atol=inf,      rtol=0.04419417382415922, derived=0.04419417382415922, noise_floor=inf
noise_floor=-inf: RETURN atol=0.04419417382415922 （-inf は max() に吸収されて黙って無視）
noise_floor=nan:  RETURN atol=0.04419417382415922 （nan も黙って無視）
noise_floor=-1:   RETURN atol=0.04419417382415922 （負値も黙って無視）
scale=inf:        RETURN atol=inf,      derived=inf
safety=inf:       RETURN atol=inf,      rtol=inf, derived=inf
K=inf:            RETURN atol=inf,      rtol=inf, derived=inf
```

### レーン開始時 HEAD `f1c4ff4` での再現

同じ probe を現 HEAD に対して実行すると、非有限入力自体はすべて入口で拒否された。

```text
noise_floor=inf:  ValueError: noise_floor must be finite and >= 0, got inf
noise_floor=-inf: ValueError: noise_floor must be finite and >= 0, got -inf
noise_floor=nan:  ValueError: noise_floor must be finite and >= 0, got nan
noise_floor=-1:   ValueError: noise_floor must be finite and >= 0, got -1.0
scale=inf:        ValueError: scale must be finite and >= 0, got inf
safety=inf:       ValueError: safety must be finite and >= 0, got inf
K=inf:            ValueError: K must be finite and >= 0, got inf
```

一方、有限入力の積 overflow では、公開中間値が非有限のまま返ることを是正前の現 HEAD で再現した。

```text
expected_gemm_abs_error(K=1e8,  scale=1e308)                 -> RETURN inf
expected_gemm_abs_error(K=1e10, safety=1e308, scale=0.0)     -> RETURN nan
derive_tolerance(K=1e8, scale=1e308)                         -> 既に ValueError（最終 dict 側はガード済み）
```

是正後は、上記 2 件の `expected_gemm_abs_error` も `ValueError` になる。通常入力の返り値は `0.04419417382415922` のままであることを実測した。

## 是正内容と根拠

変更ファイル:

- `python/tsugi/tolerance.py`
  - `expected_gemm_abs_error` の計算結果を `math.isfinite` で検査し、`inf`/`nan` なら入力値と理由を含む `ValueError` を投げるようにした。
  - docstring に、有限非負入力でも積が非有限化した場合は `ValueError` であることを明記した。
- `tests/correctness/test_tolerance.py`
  - 既存の `test_nonfinite_tolerance_from_finite_inputs_is_rejected` を拡張し、`expected_gemm_abs_error` の scale-overflow と `inf × 0.0 -> nan` の 2 経路を固定した。
  - 有限に収まる near-limit 入力と通常代表値が従来通り返ることも固定した。
  - テスト関数数は増やしていない（既存テスト内の回帰固定）。したがって README/docs の 305 テスト関数という件数主張は変わらない。

根拠: `expected_gemm_abs_error` は FEATURE-MAP 上の公開 API であり、`nondeterminism.compare_stable` でも数値検出限界 `numerical_floor` として使われる。非有限な中間値を返せば、最終的な `{atol, rtol}` dict を介さない利用者または中間値を表示・比較する経路が、偽OK/過剰検出の原因を黙って引き継ぐ。公差の意味論ではなく「表現不能な非有限結果を黙って返さない」という fail-loud 境界の修正なので、有限に収まる通常計算は変更しない。

## テスト結果

すべて `~/workspace/test-sandbox/run-in-sandbox.sh` 内で実行した。

| 対象 | 結果 |
|---|---|
| 回帰テスト追加直後（是正前） | `test_tolerance.py`: 10 PASS / 1 FAIL。失敗は `intermediate scale overflow: 非 finite 許容が黙って返った` で、残存経路を再現 |
| 是正後の対象テスト | `python3 tests/correctness/test_tolerance.py`: **11/11 PASS, 0 FAIL** |
| 全走 | `python3 tests/correctness/run.py`: exit 0、**CPU suites PASS 28/28 files**、ログ内 `[FAIL]` 0 件。リポジトリ計測上は 28 ファイル・305 テスト関数。GPU 実機依存 2 件は SKIP |
| 不変条件 | `python3 verify.py`: **VERIFY PASS 168/168 invariants** |
| 差分検査 | `git diff --check`: pass |

補助確認として `ruff check python/ tests/ examples/`（ruff 0.17.4）も実行したが、現行ツリーで 158 件の既存 lint 指摘が出て exit 1 だった。指摘は未変更ファイル群と、`test_tolerance.py` でも本レーンで触れていない既存 import/noqa 行に関するもので、今回追加した行への指摘はなかった。スコープ外の大規模 lint 修正は行っていない。

## 未検証事項

- GPU 実機経路は未検証。`run.py` が報告する通り、GPU two-vendor correctness と GPU real-kernel audit の 2 件はハードウェア不在で SKIP。
- `expected_gemm_abs_error` を直接利用する外部 downstream コードは、このリポジトリ内の利用以外では実行していない。
- lint は現行ツリーで既に赤いため、本レーンの変更をもって lint clean と主張しない。

## ループへの還元

1. next_focus/種の前提は、レーン開始時点の main でまず再現確認すべき。今回の「`noise_floor=inf` が通る」は、先行 lane の merge 済み修正によって stale だった。種生成時に対象コミット範囲と最新 main の差分を確認する step があると重複レーンを避けられる。
2. 数値ガードの点検は「入口」と「最終出力」だけでなく、公開された中間 helper まで辿るとよい。今回の残存はまさに `derive_tolerance` 最終形ではなく `expected_gemm_abs_error` 中間値にあった。
3. overflow 系の回帰は `inf` だけでなく `inf × 0.0 -> nan`、および near-limit で finite に収まる境界、通常代表値の厳密 pin の四点を組にすると、締めすぎ/緩めすぎの両方を検出できる。
4. 今回は `derive_tolerance` 周辺に限定した。同種の非有限伝播可能性が propagation/calibration 等の別モジュールにあるかは別レーンで体系的に見る価値があるが、このレーンの範囲外として混ぜなかった。

## 選ばなかった案と理由

- **変更なしで閉じる**: 却下。入力非有限の仮説は偽だったが、公開中間値の `inf`/`nan` を実測で再現できたため。
- **`derive_tolerance` 側だけ追加ガードする**: 却下。最終 dict 側ガードは既に存在し、残存はその手前の公開中間値だった。
- **非有限を clamp して finite な最大値へ丸める**: 却下。float64 範囲を超えた magnitude を任意の有限値へ黙って置き換えると、根拠のない許容を作り、下流比較を偽OK/過剰検出へ倒す。fail-loud の既存方針と矛盾する。
- **導出式そのものやモデル意味論を変える**: 却下。レーン指示で公差計算の意味論変更は対象外。問題は式ではなく非有限表現の黙認だった。
- **新しいテスト関数や verify invariant を増やし件数 docs を更新する**: 今回は選ばなかった。既存の overflow 回帰テストと同じ責務であり、既存テスト内に固定できたため、件数主張の不要な churn を避けた。
