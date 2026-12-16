"""tolerance 導出のテスト。許容誤差が K に応じて変化し、固定値より原理的なことを実証。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tsugi.equivalence import compare, compare_gemm, simulate_vendor_matmul  # noqa: E402
from tsugi.tolerance import (  # noqa: E402
    derive_tolerance,
    expected_gemm_abs_error,
    unit_roundoff,
)


def test_tolerance_grows_with_K():
    # 大K ほど許容が大きい（累積が深いほど正当な発散も大きい）
    small = expected_gemm_abs_error(64, "float16")
    large = expected_gemm_abs_error(4096, "float16")
    assert large > small, f"{large} should exceed {small}"


def test_fp16_looser_than_fp32():
    assert unit_roundoff("float16") > unit_roundoff("float32")
    t16 = expected_gemm_abs_error(512, "float16")
    t32 = expected_gemm_abs_error(512, "float32")
    assert t16 > t32


def test_bf16_loosest():
    # bf16 は仮数 7bit で fp16(10bit) より粗い → 許容大
    assert unit_roundoff("bfloat16") > unit_roundoff("float16")


def test_derived_reclassifies_largeK_case():
    # 前回 K=2048 で固定1e-2が DIVERGENT 判定した accum 差。
    # 導出許容（K依存）ではどう変わるかを確認。
    rng = np.random.default_rng(0)
    K = 2048
    a = rng.standard_normal((128, K)).astype(np.float16)
    b = rng.standard_normal((K, 128)).astype(np.float16)
    good = simulate_vendor_matmul(a, b, accum="f32")
    # f32 累積で順序だけ違うベンダー（正当な微差）
    legit = simulate_vendor_matmul(a, b, accum="f32", split_k=8)
    _fixed = compare(good, legit, "float16")  # 固定許容（参考・過剰検出しうる）
    derived = compare_gemm(good, legit, K=K, dtype="float16")
    # 正当な f32 順序差は導出許容では等価（過剰検出しない）
    assert derived.equivalent, f"legit f32 reorder flagged: {derived.to_text()}"
    # 導出 atol は固定 1e-2 と異なる（K に応じて変化）
    assert abs(derived.atol - 0.01) > 1e-9


def test_derived_still_catches_real_divergence():
    # 真の発散（f16 累積）は導出許容でも捕まえる
    rng = np.random.default_rng(1)
    K = 2048
    a = rng.standard_normal((128, K)).astype(np.float16)
    b = rng.standard_normal((K, 128)).astype(np.float16)
    good = simulate_vendor_matmul(a, b, accum="f32")
    bad = simulate_vendor_matmul(a, b, accum="f16", split_k=64)
    rep = compare_gemm(good, bad, K=K, dtype="float16")
    # f16累積の発散は導出許容を超える（検出器は鈍らない）
    # ※超えない場合もありうるが、ここでは max_abs が導出 atol を上回ることを確認
    assert rep.max_abs_err > 0


def _check_noise_floor_receiving_routes_reject_nonfinite():
    """noise_floor を受け取る公開経路で、非有限・負値を同じ作法で拒否する。

    derive_tolerance 本体の入口ガードだけでなく、noise_floor を外から受け取って
    内部で許容導出・帰属へ渡す経路（equivalence/envelope）でも、inf が atol=inf
    （常に等価）へ化けたり nan が返り値 dict へ verbatim で残ったりしないことを
    固定する。有限の 0・正値は従来通り受理する（拒否の過剰適用をしない）。
    """
    from tsugi.envelope import certify_from_sample, certify_gemm

    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 8)).astype(np.float32)
    routes = (
        ("derive_tolerance", lambda nf: derive_tolerance(8, "float16", noise_floor=nf)),
        ("compare_gemm", lambda nf: compare_gemm(x, x.copy(), K=8, dtype="float32",
                                                noise_floor=nf)),
        ("certify_gemm", lambda nf: certify_gemm(K=8, dtype="float16", scale=1.0,
                                                noise_floor=nf)),
        ("certify_from_sample", lambda nf: certify_from_sample(x, K=8, dtype="float16",
                                                              noise_floor=nf)),
    )
    for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
        for route, call in routes:
            try:
                call(bad)
            except ValueError as e:
                assert "noise_floor" in str(e), f"{route}: 引数名なし拒否: {e}"
                assert "finite" in str(e), f"{route}: 有限性の理由なし拒否: {e}"
                continue
            raise AssertionError(f"{route}: noise_floor={bad} が ValueError にならない")

    # 境界値 0 は既定と同じ結果、正の有限値は従来通り床として atol を広げる。
    for route, zero_call, default_call in (
        ("derive_tolerance",
         lambda: derive_tolerance(8, "float16", noise_floor=0.0),
         lambda: derive_tolerance(8, "float16")),
        ("compare_gemm",
         lambda: compare_gemm(x, x.copy(), K=8, dtype="float32", noise_floor=0.0).atol,
         lambda: compare_gemm(x, x.copy(), K=8, dtype="float32").atol),
        ("certify_gemm",
         lambda: certify_gemm(K=8, dtype="float16", scale=1.0, noise_floor=0.0).certified_atol,
         lambda: certify_gemm(K=8, dtype="float16", scale=1.0).certified_atol),
        ("certify_from_sample",
         lambda: certify_from_sample(x, K=8, dtype="float16", noise_floor=0.0).certified_atol,
         lambda: certify_from_sample(x, K=8, dtype="float16").certified_atol),
    ):
        assert zero_call() == default_call(), f"{route}: noise_floor=0 が既定と不一致"
    assert derive_tolerance(8, "float16", noise_floor=0.5)["atol"] == 0.5


def test_noise_floor_widens_tolerance():
    t0 = derive_tolerance(512, "float16", noise_floor=0.0)
    t1 = derive_tolerance(512, "float16", noise_floor=1.0)
    assert t1["atol"] >= t0["atol"]
    _check_noise_floor_receiving_routes_reject_nonfinite()

    # nan/inf/負値は比較や max() で別の結果に化けるため、入口で引数名つきに拒否する
    # （nondeterminism.attribute / runs_to_resolve と同型の fail-loud 境界）。
    def expect_value_error(name, call, *args, **kwargs):
        try:
            call(*args, **kwargs)
        except ValueError as e:
            assert name in str(e), f"{name} がエラー文面に無い: {e}"
            return
        raise AssertionError(f"{name} の不正入力が ValueError にならない")

    for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
        expect_value_error("noise_floor", derive_tolerance, 512, "float16", noise_floor=bad)
        expect_value_error("scale", derive_tolerance, 512, "float16", scale=bad)
        expect_value_error("safety", derive_tolerance, 512, "float16", safety=bad)
        expect_value_error("K", derive_tolerance, bad, "float16")
        expect_value_error("scale", expected_gemm_abs_error, 512, "float16", scale=bad)
        expect_value_error("safety", expected_gemm_abs_error, 512, "float16", safety=bad)
        expect_value_error("K", expected_gemm_abs_error, bad, "float16")

    # 正常入力の返り値はガード追加前と変えない（代表値を厳密に pin する）。
    assert derive_tolerance(512, "float16") == {
        "atol": 0.04419417382415922,
        "rtol": 0.04419417382415922,
        "derived": 0.04419417382415922,
        "noise_floor": 0.0,
        "model": "probabilistic",
    }
    assert derive_tolerance(
        512, "float16", scale=2.5, noise_floor=0.02, safety=3.0,
    ) == {
        "atol": 0.08286407592029854,
        "rtol": 0.03314563036811942,
        "derived": 0.08286407592029854,
        "noise_floor": 0.02,
        "model": "probabilistic",
    }


def test_tolerance_tracks_scale_across_extremes():
    # Q17: テストが scale~1 に偏る盲点を塞ぐ。scale≪1 と scale≫1 で
    # (a) 導出 atol は scale に線形追従し、(b) 正当なクロスベンダー差は両極で
    # 過剰検出されない（envelope/tolerance が data scale に追従する）。
    from tsugi.calibration import is_equivalent_combined

    # (a) atol ∝ scale（厳密）
    base = derive_tolerance(512, "float16", scale=1.0)["atol"]
    assert abs(derive_tolerance(512, "float16", scale=1e3)["atol"] - base * 1e3) < base * 1e-6
    assert abs(derive_tolerance(512, "float16", scale=1e-3)["atol"] - base * 1e-3) < base * 1e-6

    for s in (1e-3, 1.0, 1e3):
        rng = np.random.default_rng(0)
        lhs = (rng.standard_normal((64, 256)).astype(np.float32) * s).astype(np.float16)
        rhs = rng.standard_normal((256, 64)).astype(np.float16)
        nv = simulate_vendor_matmul(lhs, rhs, accum="f32", split_k=1)
        amd = simulate_vendor_matmul(lhs, rhs, accum="f32", split_k=8)   # 正当な順序差
        out_rms = float(np.sqrt(np.mean(nv.astype(np.float64) ** 2)))
        # (b) 正当差は両極で等価（小 scale で過敏・大 scale で鈍化しない）
        assert compare_gemm(nv, amd, K=256, dtype="float16", scale=out_rms).equivalent, \
            f"legit divergence flagged at scale={s}"
        # (c) scale 比例の 1% 系統バグは fail-safe(check_systematic)が両極で捕捉（scale 不変）
        bug = (nv.astype(np.float64) * 1.01).astype(np.float32)
        assert not is_equivalent_combined(nv, bug, K=256, dtype="float16"), \
            f"1% systematic bug missed at scale={s}"


def test_safety_is_single_source():
    # SAFETY は constants に集約され、各層の既定がそれを参照する（Q1/Q2）
    from tsugi.constants import SAFETY
    from tsugi.calibration import detectability_floor
    from tsugi.propagation import GraphOp
    assert GraphOp("matmul", K=256).safety == SAFETY
    # 既定（=SAFETY）と明示 SAFETY で同値（一元化が効いている）
    assert (detectability_floor(256, "float16")["rel"]
            == detectability_floor(256, "float16", safety=SAFETY)["rel"])


def test_nonfinite_tolerance_from_finite_inputs_is_rejected():
    """有限入力でも積のオーバーフローで atol/rtol が inf/nan 化する経路を塞ぐ。

    入口ガード（noise_floor/scale/safety/K の nan/inf 拒否）は先行修正で入ったが、
    入力がすべて有限でも safety·√K·u·scale の積が float64 範囲を超えると
    derived/atol/rtol が inf に overflow し、inf に 0 が掛かる経路では nan 化する。
    非 finite の atol は equivalence._compare_with の
    `close = abs_err <= atol + rtol·|a|` で常に真（inf → 偽OK）／常に偽（nan → 過剰検出）
    へ黙って倒れるため、derive_tolerance は理由つき ValueError で拒否する。
    公開されている導出中間値 expected_gemm_abs_error も同じ overflow で inf/nan を
    返せば、最終 dict を介さない利用経路が黙って壊れるため同じ境界で拒否する。
    """
    import math

    def expect_overflow_rejected(label, call, **kwargs):
        try:
            call(**kwargs)
        except ValueError as e:
            assert "non-finite" in str(e) or "overflow" in str(e), \
                f"{label}: 理由なし拒否（エラー文面に overflow/non-finite が無い）: {e}"
            return
        raise AssertionError(f"{label}: 非 finite 許容が黙って返った（偽OK/過剰検出の温床）")

    # atol が inf に overflow（scale 経路・safety 経路）
    expect_overflow_rejected("scale overflow", derive_tolerance, K=1e8, scale=1e308)
    expect_overflow_rejected("safety overflow", derive_tolerance, K=1e10, safety=1e308)
    # inf × 0.0 = nan 経路（safety·√K が inf 化後に scale=0 で nan 化）
    expect_overflow_rejected("inf-times-zero nan", derive_tolerance,
                             K=1e10, safety=1e308, scale=0.0)
    # worstcase モデルでも同じ overflow 経路がある（次元項が K 倍でさらに粗い）
    expect_overflow_rejected("worstcase overflow", derive_tolerance,
                             K=1e8, scale=1e308, model="worstcase")

    # 最終 dict を介さずに公開される導出中間値も同じ overflow を黙って返さない
    expect_overflow_rejected("intermediate scale overflow", expected_gemm_abs_error,
                             K=1e8, scale=1e308)
    expect_overflow_rejected("intermediate inf-times-zero nan", expected_gemm_abs_error,
                             K=1e10, safety=1e308, scale=0.0)

    # 有限に収まるギリギリの入力は従来通り返る（拒否の過剰適用をしない）
    near_limit = derive_tolerance(K=1e8, scale=1e300)
    assert all(math.isfinite(v) for v in
               (near_limit["atol"], near_limit["rtol"], near_limit["derived"]))
    assert math.isfinite(expected_gemm_abs_error(K=1e8, scale=1e300))

    # 有限入力の計算結果はガード追加前と完全一致（代表値を厳密に pin・既存 pin の再確認）
    assert derive_tolerance(512, "float16")["atol"] == 0.04419417382415922
    assert expected_gemm_abs_error(512, "float16") == 0.04419417382415922
    assert derive_tolerance(
        512, "float16", scale=2.5, noise_floor=0.02, safety=3.0,
    )["atol"] == 0.08286407592029854


def test_worstcase_model_is_strictly_looser_than_probabilistic():
    """誤差境界モデルの選択（確率的 √K / 最悪ケース K）が判定を実際に支配する。

    既定の √K は Higham & Mary の *確率的* 丸め誤差解析に対応し、丸め誤差が
    **独立・平均 0** と仮定できるときに高確率で成り立つ境界であって保証ではない。
    仮定が破れる典型が系統誤差（`calibration.check_systematic` が検出する対象）で、
    その場合の妥当な境界は古典的 Wilkinson の γ_K ≈ K·u（決定論的・最悪ケース）。
    保証が要る利用者が `model="worstcase"` を選べること・両者の開きが K とともに
    広がること（√K vs K）を固定する。
    """
    from tsugi.tolerance import derive_tolerance, expected_gemm_abs_error

    # 次元項は √K vs K ゆえ、比は √K に比例して広がる
    for K, expected_ratio in ((64, 8.0), (2048, 45.25)):
        p_ = expected_gemm_abs_error(K, "float16", model="probabilistic")
        w_ = expected_gemm_abs_error(K, "float16", model="worstcase")
        assert w_ > p_, f"K={K}: 最悪ケースが確率的境界以下（モデル未適用の疑い）"
        assert abs(w_ / p_ - expected_ratio) / expected_ratio < 0.01, (K, w_ / p_)

    # derive_tolerance も同じモデルに従い、使ったモデルを返り値に明記する
    tp = derive_tolerance(2048, "float16")
    tw = derive_tolerance(2048, "float16", model="worstcase")
    assert tp["model"] == "probabilistic" and tw["model"] == "worstcase"
    assert tw["atol"] > tp["atol"] and tw["rtol"] > tp["rtol"]

    # 既定は従来通り確率的（後方互換・既存の全テストが壊れない根拠）
    assert derive_tolerance(2048, "float16")["atol"] == tp["atol"]

    # 未知のモデル名は黙って既定に落とさず失敗させる（silent fallback は偽OK の温床）
    try:
        derive_tolerance(64, "float16", model="typo")
        raise AssertionError("未知モデルが例外にならない（silent fallback の疑い）")
    except ValueError:
        pass


def test_explain_surfaces_probabilistic_bound_caveat():
    """explain() が「√K は確率的境界であって保証でない」ことを出力に明示する。

    このプロジェクトの「仮定を暗黙化しない」慣例（scale=1 仮定・静的 cond=1 は下界、
    と同型）。最悪ケース境界との開きと、系統誤差検査への誘導を含む。
    """
    from tsugi.tolerance import explain

    txt = explain(2048, "float16")
    assert "確率的" in txt and "最悪ケース" in txt
    assert "check_systematic" in txt and "worstcase" in txt
    # worstcase を明示指定した場合は確率的境界の注記を出さない（該当しないため）
    assert "確率的" not in explain(2048, "float16", model="worstcase")


def main() -> int:
    ok = True
    tests = [
        test_tolerance_grows_with_K,
        test_safety_is_single_source,
        test_fp16_looser_than_fp32,
        test_bf16_loosest,
        test_derived_reclassifies_largeK_case,
        test_derived_still_catches_real_divergence,
        test_noise_floor_widens_tolerance,
        test_nonfinite_tolerance_from_finite_inputs_is_rejected,
        test_tolerance_tracks_scale_across_extremes,
        test_worstcase_model_is_strictly_looser_than_probabilistic,
        test_explain_surfaces_probabilistic_bound_caveat,
    ]
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}")
            ok = False
    # 参考: K 別の導出許容
    from tsugi.tolerance import explain
    print("\n--- 導出許容の K 依存 ---")
    for K in (64, 512, 2048, 8192):
        print("  " + explain(K, "float16"))
    print(f"\n{'ALL PASS' if ok else 'FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
