"""worstcase（新視点10: 最悪ケース発散探索）のテスト。

平均ケース等価 ⇏ 最悪ケース等価。代表データ上は良性に見えるベンダー対でも、
認証エンベロープ内に発散を最大化する反例（near-cancellation）が能動探索で見つかる
ことを実証する。真に同一なベンダーには偽陽性を出さないことも確認。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np  # noqa: E402

from tsugi.report import Risk  # noqa: E402
from tsugi.worstcase import (  # noqa: E402
    analyze_worst_case,
    divergence,
    search_worst_input,
)


def _assert_value_error_contains(fn, needle: str):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"ValueError should mention {needle!r}, got: {e}"
        return
    except Exception as e:
        raise AssertionError(
            f"expected ValueError mentioning {needle!r}, got {type(e).__name__}: {e}") from e
    raise AssertionError(f"expected ValueError mentioning {needle!r}")


def _accum_precision_vendors():
    """累積精度が違う 2 ベンダーの二乗和。入力規模が増すと fp16 累積は swamping/飽和し、
    発散が *単調に* 増える（代表的な小入力では良性・大入力で破綻）。"""
    def fp16(x):
        acc = np.float16(0.0)
        for v in np.asarray(x, dtype=np.float16):
            acc = np.float16(acc + np.float16(v * v))
        return np.array([acc], dtype=np.float64)

    def fp32(x):
        return np.array([np.sum(np.asarray(x, dtype=np.float32) ** 2)], dtype=np.float64)

    return fp16, fp32


def test_worst_case_exceeds_typical():
    # 能動探索の最悪発散は代表サンプルの典型発散を上回る（平均は最悪を過小評価）
    fp16, fp32 = _accum_precision_vendors()
    rng = np.random.default_rng(0)
    samples = [rng.standard_normal(64) for _ in range(32)]
    rep = analyze_worst_case(fp16, fp32, samples, tol=1e-2, radius=8.0, steps=600, seed=1)
    assert rep.worst_divergence >= rep.typical_divergence
    assert rep.amplification > 1.0
    assert rep.n_samples == 32


def test_in_envelope_counterexample_is_block():
    # 代表サンプルは tol 内（平均ケースは合格）でも、エンベロープ内に許容超過の反例が
    # 能動探索で見つかれば BLOCK。平均ケース等価 ⇏ 最悪ケース等価。
    fp16, fp32 = _accum_precision_vendors()
    rng = np.random.default_rng(0)
    samples = [rng.standard_normal(64) for _ in range(16)]
    rep = analyze_worst_case(fp16, fp32, samples, tol=1e-3, bounds=(-30.0, 30.0),
                             steps=900, seed=1)
    assert rep.typical_divergence < rep.tol          # 平均ケースは合格に見える
    assert rep.worst_divergence > rep.tol            # だが反例が許容を超える
    assert rep.max_risk == Risk.BLOCK
    assert rep.x_worst is not None                   # 再現可能な反例を返す
    for bad_tol in (float("nan"), float("inf"), -1.0):
        _assert_value_error_contains(
            lambda bad_tol=bad_tol: analyze_worst_case(
                fp16, fp32, samples, tol=bad_tol, steps=4, seed=0),
            "tol")


def test_identical_vendor_has_no_false_positive():
    # 真に同一なベンダー（同じ関数）は探索しても発散 0 → OK（偽陽性を出さない）
    fp16, fp32 = _accum_precision_vendors()
    rng = np.random.default_rng(0)
    samples = [rng.standard_normal(32) for _ in range(8)]
    rep = analyze_worst_case(fp16, fp16, samples, tol=1e-6, steps=200, seed=0)
    assert rep.worst_divergence == 0.0
    assert rep.max_risk == Risk.OK
    zero = analyze_worst_case(fp16, fp32, samples, tol=0.0, radius=0.0, steps=4, seed=0)
    assert zero.max_risk == Risk.BLOCK


def test_search_is_reproducible():
    # seed 固定で反例は再現する（反例は監査可能な成果物）
    fp16, fp32 = _accum_precision_vendors()
    x0 = np.linspace(-3, 3, 32)
    x1, d1 = search_worst_input(fp16, fp32, x0, steps=300, seed=7)
    x2, d2 = search_worst_input(fp16, fp32, x0, steps=300, seed=7)
    assert d1 == d2 and np.allclose(x1, x2)


def test_search_never_worsens_start():
    # ヒルクライムは開始点以上の最悪発散を返す（探索は悪化しない）
    fp16, fp32 = _accum_precision_vendors()
    x0 = np.linspace(0.1, 2.0, 48)                    # 良性な小入力の開始点
    d_start = divergence(fp16, fp32, x0)
    _, d_w = search_worst_input(fp16, fp32, x0, radius=8.0, steps=500, seed=1)
    assert d_w >= d_start
    for bad_radius in (float("nan"), float("inf"), -1.0):
        _assert_value_error_contains(
            lambda bad_radius=bad_radius: search_worst_input(
                fp16, fp32, x0, radius=bad_radius, steps=2, seed=0),
            "radius")


def test_bounds_constrain_the_search():
    # 探索領域（エンベロープ）を狭めると最悪発散は緩む（box 制約が効く＝envelope と接続）
    fp16, fp32 = _accum_precision_vendors()
    rng = np.random.default_rng(5)
    samples = [rng.uniform(-0.4, 0.4, 32) for _ in range(8)]
    wide = analyze_worst_case(fp16, fp32, samples, tol=1e-2, steps=400, seed=0,
                              bounds=(-30.0, 30.0))
    tight = analyze_worst_case(fp16, fp32, samples, tol=1e-2, steps=400, seed=0,
                               bounds=(-0.5, 0.5))
    assert wide.worst_divergence >= tight.worst_divergence

    x2 = np.linspace(-1.0, 1.0, 2)
    invalid_bounds = [
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (1.0, -1.0),
        (np.array([0.0, float("nan")]), np.array([1.0, 1.0])),
        (np.array([2.0, 0.0]), np.array([1.0, 1.0])),
    ]
    for bad_bounds in invalid_bounds:
        _assert_value_error_contains(
            lambda bad_bounds=bad_bounds: search_worst_input(
                fp16, fp32, x2, steps=2, seed=0, bounds=bad_bounds),
            "bounds")
    lo_arr = np.array([-2.0, -2.0])
    hi_arr = np.array([2.0, 2.0])
    bx, _ = search_worst_input(fp16, fp32, x2, steps=2, seed=0, restarts=1,
                               bounds=(lo_arr, hi_arr))
    assert np.all(bx >= lo_arr) and np.all(bx <= hi_arr)
    _assert_value_error_contains(
        lambda: analyze_worst_case(fp16, fp32, samples, tol=1e-2, radius=float("nan"),
                                   steps=2, seed=0),
        "radius")
    _assert_value_error_contains(
        lambda: analyze_worst_case(fp16, fp32, samples, tol=1e-2, steps=2, seed=0,
                                   bounds=(1.0, -1.0)),
        "bounds")


def test_nonfinite_x0_and_samples_are_rejected():
    # 非有限な探索開始点・代表入力は rng.uniform の生 OverflowError でなく、
    # 引数名つき ValueError で拒否する（不正入力を探索へ通さない）。
    fp16, fp32 = _accum_precision_vendors()
    x0 = np.linspace(-1.0, 1.0, 4)
    good_samples = [x0.copy()]
    for bad in (float("nan"), float("inf"), float("-inf")):
        bad_x0 = x0.copy()
        bad_x0[1] = bad
        _assert_value_error_contains(
            lambda bad_x0=bad_x0: search_worst_input(
                fp16, fp32, bad_x0, steps=2, seed=0),
            "x0")
        bad_samples = [x0.copy(), bad_x0]
        _assert_value_error_contains(
            lambda bad_samples=bad_samples: analyze_worst_case(
                fp16, fp32, bad_samples, tol=1.0, steps=2, seed=0),
            "samples")
        _assert_value_error_contains(
            lambda bad_samples=bad_samples: analyze_worst_case(
                fp16, fp32, bad_samples, tol=1.0, steps=2, seed=0),
            "samples[1]")
    rep = analyze_worst_case(fp16, fp32, good_samples, tol=1.0, steps=2, seed=0)
    assert rep.n_samples == 1


def test_vendor_nan_is_rejected_loudly():
    # ベンダー出力の NaN（および inf - inf で差分が NaN 化する未定義比較）は、
    # worst=nan で黙って通るのでなく direct/search/analyze の全経路で ValueError。
    def finite(x):
        return np.array([np.sum(np.asarray(x, dtype=np.float64) ** 2)])

    def nanout(_x):
        return np.array([np.nan])

    def infout(_x):
        return np.array([np.inf])

    x0 = np.array([0.5])
    for check in (
        lambda: divergence(finite, nanout, x0),
        lambda: search_worst_input(finite, nanout, x0, steps=2, seed=0),
        lambda: analyze_worst_case(finite, nanout, [x0], tol=1.0, steps=2, seed=0),
    ):
        _assert_value_error_contains(check, "NaN")
        _assert_value_error_contains(check, "vendor output")
    for check in (
        lambda: divergence(infout, infout, x0),
        lambda: search_worst_input(infout, infout, x0, steps=2, seed=0),
    ):
        _assert_value_error_contains(check, "NaN")
        _assert_value_error_contains(check, "vendor output")


def test_infinite_divergence_remains_block_and_finite_inputs_pass():
    # 正の対照: 片方だけの inf 出力は未定義（NaN）ではなく無限大の発散なので
    # 従来どおり BLOCK。有限入力の正常経路は変えない。
    def finite(x):
        return np.array([np.sum(np.asarray(x, dtype=np.float64) ** 2)])

    def infout(_x):
        return np.array([np.inf])

    x0 = np.array([0.5])
    assert divergence(finite, infout, x0) == float("inf")
    rep = analyze_worst_case(finite, infout, [x0], tol=1e-6, steps=2, seed=0,
                             bounds=(-1.0, 1.0))
    assert rep.worst_divergence == float("inf")
    assert rep.max_risk == Risk.BLOCK
    assert divergence(finite, finite, x0) == 0.0
    ok = analyze_worst_case(finite, finite, [x0], tol=1e-6, steps=2, seed=0)
    assert ok.worst_divergence == 0.0
    assert ok.max_risk == Risk.OK


def test_x0_outside_explicit_bounds_is_rejected():
    def double(x):
        return np.asarray(x, dtype=np.float64) * 2.0

    def identity(x):
        return np.asarray(x, dtype=np.float64).copy()

    x0 = np.array([2.0])
    def direct_outside():
        search_worst_input(double, identity, x0, steps=2, seed=0, bounds=(-1.0, 1.0))
    _assert_value_error_contains(direct_outside, "x0")
    _assert_value_error_contains(direct_outside, "bounds")

    edge = np.array([-1.0, 1.0])
    bx, _ = search_worst_input(double, identity, edge, steps=2, seed=0, restarts=1,
                               bounds=(-1.0, 1.0))
    assert np.all(bx >= -1.0) and np.all(bx <= 1.0)

    implicit_x, _ = search_worst_input(double, identity, x0, steps=2, seed=0, restarts=1)
    assert np.array_equal(implicit_x, x0)

    def squared_a(x):
        return np.asarray(x, dtype=np.float64) ** 2

    def squared_b(x):
        arr = np.asarray(x, dtype=np.float64)
        return arr ** 2 + np.where(np.abs(arr) > 1.0, arr ** 2, 0.0)

    samples = [np.array([0.5]), np.array([2.0])]
    def analyze_outside():
        analyze_worst_case(squared_a, squared_b, samples, tol=1.0, steps=2, seed=0,
                           bounds=(-1.0, 1.0))
    _assert_value_error_contains(analyze_outside, "samples[1]")
    _assert_value_error_contains(analyze_outside, "bounds")


def test_huge_finite_explicit_bounds_are_searched_without_raw_overflow():
    huge = 1e308

    def sat_a(x):
        return 1.0 + np.tanh(np.asarray(x, dtype=np.float64) * 1e-308)

    def sat_b(x):
        return 1.0 + np.tanh(np.asarray(x, dtype=np.float64) * 2e-308)

    x0 = np.array([0.5, -0.25])
    xw, dw = search_worst_input(sat_a, sat_b, x0, steps=8, restarts=2, seed=0,
                                bounds=(-huge, huge))
    assert np.all(np.isfinite(xw))
    assert np.all(xw >= -huge) and np.all(xw <= huge)
    assert np.isfinite(dw)
    rep = analyze_worst_case(sat_a, sat_b, [x0], tol=1.0, steps=8, seed=0,
                             bounds=(-huge, huge))
    assert np.all(np.isfinite(rep.x_worst))
    assert np.all(rep.x_worst >= -huge) and np.all(rep.x_worst <= huge)
    assert np.isfinite(rep.worst_divergence)


def test_huge_finite_implicit_box_and_relative_divergence_are_loud_or_exact():
    huge = 1e308

    def identity(x):
        return np.asarray(x, dtype=np.float64).copy()

    def neg_identity(x):
        return -np.asarray(x, dtype=np.float64)

    x0 = np.array([huge, -huge])
    _assert_value_error_contains(
        lambda: search_worst_input(identity, neg_identity, x0, steps=2, seed=0),
        "x0")
    _assert_value_error_contains(
        lambda: search_worst_input(identity, neg_identity, x0, steps=2, seed=0),
        "radius")
    _assert_value_error_contains(
        lambda: analyze_worst_case(identity, neg_identity, [x0], tol=1.0, steps=2,
                                   seed=0),
        "radius")
    assert divergence(identity, neg_identity, np.array([huge])) == 2.0
    assert divergence(identity, neg_identity, np.array([-huge])) == 2.0
    small = np.array([0.5])
    assert divergence(identity, neg_identity, small) == 2.0


def main() -> int:
    ok = True
    tests = [
        test_worst_case_exceeds_typical,
        test_in_envelope_counterexample_is_block,
        test_identical_vendor_has_no_false_positive,
        test_search_is_reproducible,
        test_search_never_worsens_start,
        test_bounds_constrain_the_search,
        test_nonfinite_x0_and_samples_are_rejected,
        test_vendor_nan_is_rejected_loudly,
        test_infinite_divergence_remains_block_and_finite_inputs_pass,
        test_x0_outside_explicit_bounds_is_rejected,
        test_huge_finite_explicit_bounds_are_searched_without_raw_overflow,
        test_huge_finite_implicit_box_and_relative_divergence_are_loud_or_exact,
    ]
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}")
            ok = False
    # 参考: 代表は tol 内でもエンベロープ内に反例が在る
    fp16, fp32 = _accum_precision_vendors()
    rng = np.random.default_rng(0)
    samples = [rng.standard_normal(64) for _ in range(16)]
    print("\n--- 平均ケース等価 ⇏ 最悪ケース等価 ---")
    print(analyze_worst_case(fp16, fp32, samples, tol=1e-3, bounds=(-30.0, 30.0),
                             steps=900, seed=1).to_text())
    print(f"\n{'ALL PASS' if ok else 'FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
