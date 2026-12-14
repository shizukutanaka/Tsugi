# Tsugi FEATURE-MAP

機能地図。曖昧な「あの機能」から、入口・識別子・再現方法へ辿るための索引。
対象コミット: `bfe25dd4acaeafc2702b23a39b87c159897a6677`（2026-12-14 に調査）。

Tsugi は UI を持たない Python ライブラリ / CLI / コンパイラ骨格なので、「到達方法」は
コマンドまたは公開 API の入口を示す。本文の「実測」はこの clone 上でコマンドを実行して
確認した値、「設計上」は現行コードのシグネチャ・既定値から読み取った値である。

実測環境: Python 3.12.3、NumPy 1.26.4、CPU のみ（`torch` 未導入・GPU 非検出）。
したがって `torch.compile` 経路と実 GPU 経路は **未検証**。GPU codegen（PTX/AMDGCN 生成）
は現行コードでも明示的に未実装である。

## 1. 機能一覧

| 機能 | 到達方法（CLI/API の入口） | 操作対象の識別子 | 備考 |
|---|---|---|---|
| Python パッケージ公開面 | `import tsugi` | `tsugi.__all__`, `tsugi.__version__` | 実測 `__version__ == "0.4.0"`。`python/tsugi/` は 30 ファイル、`python/tsugi_torch/` は 2 ファイル。 |
| Tile DSL でカーネルを書く | `@tsugi.jit` を関数に付ける | `jit`, `JITKernel`, `tile.zeros`, `tile.load`, `tile.store`, `tile.dot`, `tile.reduce`, `tile.exp`, `tile.sqrt`, `tile.rsqrt`, `tile.maximum` | DSL 例は `examples/matmul.py`。`float16`, `bfloat16`, `float32`, `int32`, `int8`, `constexpr` は `tsugi` 直下から import できる。 |
| dtype / constexpr | `from tsugi import float16` 等 | `DType`, `constexpr`, `round_to_bf16`, `float16`, `bfloat16`, `float32`, `int32`, `int8` | dtype 表現と bf16 丸めの CPU 参照。`tsugi` 直下 export は表内の 5 種。 |
| CPU リファレンス実行 | Python から launch する | `runtime_ref.launch`, `runtime_ref.Tensor`, `program_id`, `cdiv` | CPU/NumPy の正しさの真値。GPU 実行ではない。 |
| トレースして IR を得る | `tsugi.trace(kernel, args, kwargs, program_ids)` | `trace`, `ir.Module`, `ir.Kernel`, `ir.Op`, `ir.Value` | in-memory IR と MLIR 風テキスト出力。実測では 32x32 matmul を trace できた。 |
| 上流コンパイル（dry-run） | `tsugi.compile(kernel, args, target=...)` | `compile`, `CompiledArtifact`, `VALID_TARGETS` | `target` は `nvidia`, `amd_cdna`, `amd_rdna`, `spirv`。IR + lowering plan を返す。実測で `CompiledArtifact` を取得。`emit_machine_code=True` は実測で `NotImplementedError`。 |
| ベンダー lowering 対応表 | Python API から参照 | `lowering_plan`, `unlowered_ops`, `coverage`, `VENDOR_LOWERING` | 実測: 14/14 op が `nvidia`, `amd_cdna`, `amd_rdna`, `spirv` で lowering 対応表を持つ。機械語生成ではない。 |
| autotune 候補列挙 | `grid_search(vendor)` | `TileConfig`, `SearchSpace`, `grid_search` | 設計上の探索候補は BM/BN 各 3 値、BK 2 値、stage 3 値、warp 2 値。実測で `nvidia`/`amd` とも 92 候補（prune 後）。実 GPU 計測は未接続。 |
| `torch.compile` バックエンド | `import tsugi_torch` 後に `torch.compile(model, backend="tsugi")` | `tsugi_torch.register`, `_tsugi_compile` | 現状は codegen せず FX 静的検証の警告 + eager fallback。ここの環境は `torch` 未導入で **未検証**。 |
| FX グラフ静的監査 | torch backend 内部、または直接呼び出し | `fxbridge.fx_to_graph_ops`, `fxbridge.fx_call_target_names`, `fxbridge.audit_fx` | op 数・増幅 op・モデル発散・動的 shape・非決定 op・正規化層を best-effort で解析。 |
| 移植性レポート CLI | `PYTHONPATH=python python3 -m tsugi.portcheck examples/user_kernel.py` | `portcheck.main`, `portcheck.report`, `_load_user_module` | 実測 rc=0、29 行、WARN レポート。ユーザーファイル契約は `kernel` + `make_args()`、任意で `BLOCK_DIMS`, `TILE_CONFIG`。 |
| 統合静的監査 | `tsugi.audit(module, cfg, ...)` | `audit`, `Audit`, `AuditPhase`, `TARGETS` | portability/feasibility/occupancy/numerics/propagation/runtime checklist を 1 レポート化。実測した最小 matmul では 6 phase、`max_risk=WARN`。 |
| 実行時統合監査 | `tsugi.audit_runtime(a_out, b_out, K, ...)` | `audit_runtime` | 実データで envelope/equivalence/decision 等を束ねる。oracle・layer・worstcase 入力を渡すと診断層も接続される。 |
| 実機クロスベンダー監査入口 | `tsugi.audit_cross_vendor(run_a, run_b, K, ...)` | `audit_cross_vendor` | `run_a/run_b` callable から noise floor を測り `audit_runtime` へ。実 GPU での end-to-end は未検証。 |
| 移植性リスク解析 | `portability.analyze(module, target, ...)` | `analyze`, `cross_vendor_diff`, `PortabilityReport`, `VENDOR_WARP`, `SUPPORTED_MMA`, `BF16_MATRIX` | warp/wavefront、MMA shape、bf16、累積順序などの移植リスク。 |
| 起動可能性検証 | `feasibility.check(cfg, vendor)` | `check`, `cross_vendor_feasibility`, `first_vendor_only`, `LIMITS`, `HwLimits`, `FeasibilityReport` | shared memory・thread・register 上限を超えると BLOCK。占有率 0% は性能 WARN でなく起動不能として扱う。 |
| 占有率推定 | `occupancy.estimate(cfg, vendor)` | `estimate`, `cross_vendor_occupancy`, `occupancy_gap`, `HW`, `HwModel`, `OccupancyEstimate` | 同一 tile 構成のベンダー別占有率差を返す。 |
| 導出許容誤差 | `tolerance.derive_tolerance(K, dtype, scale, ...)` | `unit_roundoff`, `expected_gemm_abs_error`, `derive_tolerance`, `explain`, `UNIT_ROUNDOFF`, `SAFETY` | 固定許容でなく `safety * sqrt(K) * u * scale` 型の K 依存許容（既定 model は `probabilistic`）。 |
| 認証エンベロープ発行 | `envelope.certify_gemm(...)` / `envelope.certify_from_sample(...)` | `certify_gemm`, `certify_from_sample`, `Envelope`, `dtype_limits`, `DTYPE_LIMITS` | scale・cond・K・dtype を前提とした保証範囲を作る。 |
| 実行時エンベロープ検査 | `envelope.check_tensor(x, env)` | `check_tensor`, `check_softmax_input`, `check_outlier_features`, `channel_scale_spread`, `EnvelopeReport` | NaN/Inf、overflow、denormal、scale 逸脱、softmax 入力、outlier feature を単一ベンダーで検査。 |
| 数値等価性判定 | `equivalence.compare_gemm(a, b, K, ...)` | `compare`, `compare_gemm`, `classify_divergence`, `simulate_vendor_matmul`, `EquivalenceReport`, `TOLERANCE` | 出力配列の等価性、`LAYOUT` と真の発散の区別、CPU シミュレータ。 |
| 発散伝播予測 | `propagation.propagate(ops)` / `propagation.propagate_dag(nodes)` | `GraphOp`, `is_amplifier`, `local_divergence`, `amplification`, `propagate`, `propagate_dag`, `merge_divergence`, `empirical_cond`, `model_tolerance`, `PropagationReport` | per-kernel 発散をモデル全体へ合成。DAG は series-parallel まで。交差辺の一般 DAG は近似。 |
| 非決定性・ノイズ床 | `nondeterminism.compare_stable(run_a, run_b, K, ...)` | `op_is_nondeterministic`, `nondeterminism_reason`, `classify_nondeterminism`, `simulate_nondeterministic_reduction`, `measure_noise_floor`, `simulate_batch_variant_reduction`, `measure_batch_variance`, `compare_stable`, `attribute`, `runs_to_resolve`, `ATOMIC_NONDET_OPS` | run-to-run ノイズを分布として扱い、`EQUIVALENT`/`DIVERGENT`/`INDISTINGUISHABLE` を返す。 |
| タスクレベル等価 | `decision.compare_decisions(...)` / `decision.compare_task(...)` | `margin`, `decision_flips`, `tie_rate`, `flip_rate`, `topk_flip_rate`, `nucleus_flip_rate`, `divergence_rms`, `residual_divergence_rms`, `decompose_divergence`, `predicted_flip_bound`, `flip_bound_from_divergence`, `regression_flip_rate`, `binary_flip_rate`, `binary_margin`, `ranking_flip_rate`, `compare_decisions`, `compare_task`, `DecisionReport`, `TaskReport` | 分類は argmax/top-k/nucleus。回帰・二値・ランキングは `compare_task`。未知タスクは `ValueError`。 |
| 自己回帰生成の等価 | `rollout.rollout_from_logits(a, b, target_length)` | `sequence_survival`, `expected_divergence_step`, `safe_generation_length`, `flip_rate_upper_bound`, `divergence_step_quantile`, `analyze_rollout`, `rollout_from_logits`, `simulate_rollout`, `RolloutReport` | per-token flip rate を生成長へ合成し survival を計算。 |
| 最悪ケース発散探索 | `worstcase.analyze_worst_case(fn_a, fn_b, samples, tol=...)` | `divergence`, `search_worst_input`, `analyze_worst_case`, `WorstCaseReport` | 認証エンベロープ内を黒箱探索し、再現可能な反例 `x_worst` を返す。網羅証明ではない。 |
| 発散帰属 | `attribution.diagnose(layers_a, layers_b, layers_oracle, x, tol=...)` | `layer_divergences`, `find_onset`, `find_spike`, `attribute`, `diagnose`, `bisect_onset`, `AttributionReport`, `DiagnosisReport` | onset（汚染開始層）と spike（最大増幅層）を特定。`bisect_onset` は prefix 再計算可能なら O(log L)。 |
| ベンダー責帰 | `blame.compare_accuracy(a, b, oracle, tol=...)` | `accuracy_relative`, `compare_accuracy`, `layer_blame`, `BlameReport` | oracle との距離比で「どちらを直すか」の方向を出す。因果証明ではない。 |
| 検証器の較正 | `calibration.check_systematic(a, b, K, dtype)` | `detectability_floor`, `systematic_divergence`, `systematic_divergence_stderr`, `check_systematic`, `make_corpus`, `evaluate`, `is_equivalent_combined`, `detect_shared_mode`, `roc_sweep`, `CalibrationReport` | max_abs が見逃す系統誤差、偽OK、shared-mode failure を検査。 |
| oracle 健全性検査 | `oracle_check.verify_oracle()` | `verify_oracle`, `oracle_is_trustworthy` | メタモルフィック関係と高精度照合で oracle 自体を検査。完全な正しさ証明ではない。 |
| verdict 鮮度保証 | `provenance.certify(verdict, **env)` / `audit.is_stale(...)` | `env_fingerprint`, `fingerprint_hash`, `certify`, `is_stale`, `changed_fields`, `Certificate` | verdict を python/numpy/platform/cuda/rocm/driver 等の fingerprint に束ねる。 |
| CI 用の深刻度・終了コード | `Audit.exit_code` / `report.exit_code(risk)` | `Risk`, `Finding`, `FindingReport`, `exit_code` | `OK/INFO=0`, `WARN=1`, `BLOCK=2`。BLOCK=2 はツール異常と区別するため。 |
| GPU 監査ハーネス契約 | `python3 tests/gpu/test_audit_runtime_contract.py` | `harness.audit_two_vendors`, `harness.gpu_vendors` | GPU が無くても擬似 run で配線を CPU 検証。実カーネル照合は実機待ち。 |
| MLIR/C++ コンパイラ骨格 | CMake ビルド（要 LLVM/MLIR） | `VendorLoweringPass`, `Vendor`, `Tsugi_TileDialect`, `Tsugi_GpuDialect`, `Tsugi_MatrixMmaOp` | `VendorLowering.cpp` は skeleton で NVIDIA/AMD lowering は `not yet implemented`。この環境では未検証。 |

## 2. 核の流れ（最初の成功まで）

### 2.1 CPU での統合監査デモ（実測）

前提: この clone のルートにいること。Python 3.12.3 と NumPy 1.26.4 が入っていること。
`pip install -e python/` なしでも `PYTHONPATH=python` で実行できた。クリーン環境での
依存導入操作はここでは **未検証**。

| # | 操作 | 識別子 | 実測結果 |
|---:|---|---|---|
| 1 | `PYTHONPATH=python python3 examples/audit_demo.py` | `examples/audit_demo.py`, `audit`, `audit_runtime`, `certify_gemm`, `simulate_vendor_matmul` | rc=0、69 行。静的 audit、健全/0.5% 系統バグの runtime audit、provenance の stale 判定を出力。 |

**操作数: 1 コマンド（実測）**。このデモ内では `@tsugi.jit`, `tsugi.trace`,
`TileConfig`, `audit`, `certify_gemm`, `audit_runtime`, `is_stale` が実行される。

### 2.2 付例ユーザーカーネルの portcheck（実測）

| # | 操作 | 識別子 | 実測結果 |
|---:|---|---|---|
| 1 | `PYTHONPATH=python python3 -m tsugi.portcheck examples/user_kernel.py` | `portcheck.main`, `_load_user_module`, `kernel`, `make_args`, `BLOCK_DIMS` | rc=0、29 行。block dim 48 が各ベンダーの warp/wavefront 倍数でない WARN を出力。 |

**操作数: 1 コマンド（実測）**。新規ユーザーカーネルを作る場合の編集操作数は
ユースケース依存で未測定。CLI が要求するファイル契約は `kernel` + `make_args()`、
任意で `BLOCK_DIMS`, `TILE_CONFIG`。

### 2.3 最小カスタム静的監査（実測）

`examples/audit_demo.py` をなぞった最小 32x32 matmul で、次の 5 操作を実行した。

| # | 操作 | 識別子 | 実測結果 |
|---:|---|---|---|
| 1 | カーネル関数へ decorator を付ける | `@tsugi.jit` | 成功 |
| 2 | 引数つきで IR へトレースする | `tsugi.trace` | 成功 |
| 3 | tile 構成を作る | `TileConfig` | 成功 |
| 4 | 統合静的監査を呼ぶ | `tsugi.audit` | 成功 |
| 5 | 人間向けレポートへ整形する | `Audit.to_text` | rc=0。`portable=True`, `max_risk=WARN`, 6 phase, 32 行。 |

**操作数: 5 API 操作（実測）**。import と入力配列作成は環境準備として数えていない。

### 2.4 上流コンパイルの dry-run（実測）

| # | 操作 | 識別子 | 実測結果 |
|---:|---|---|---|
| 1 | 同じカーネルと引数で compile を呼ぶ | `tsugi.compile` | `CompiledArtifact`、1 kernel、`target='nvidia'`。 |
| 2 | 機械語生成を要求する | `emit_machine_code=True` | `NotImplementedError`（PTX/AMDGCN は LLVM/MLIR + GPU が必要）を確認。 |

**操作数: compile 自体は 1 API 操作（実測）**。ただしカーネル定義・引数準備は
2.3 と共通。機械語生成が未実装であり、GPU 実行へはこの経路では到達しないことを確認済み。

### 2.5 `torch.compile` と実 GPU（未検証）

- `torch.compile(model, backend="tsugi")`: この環境に `torch` が無く **未検証**。
  設計上の入口は `tsugi_torch.register` と `_tsugi_compile`。現状は eager fallback。
- NVIDIA/AMD GPU でのカーネル生成・実行・性能比較: GPU codegen 未実装かつ GPU 非検出のため
  **未検証**。`tests/correctness/run.py` も GPU 経路を skip する設計。

## 3. 上限と定数

### 3.1 対象ベンダーと IR op

| 定数 | 実効値 | 根拠識別子 |
|---|---|---|
| 監査対象 | `('nvidia', 'amd_cdna', 'amd_rdna')` | `audit.TARGETS`, `portcheck.TARGETS` |
| compile target | `('nvidia', 'amd_cdna', 'amd_rdna', 'spirv')` | `compile.VALID_TARGETS` |
| emittable DSL op | 14 個: `add`, `cast`, `div`, `dot`, `exp`, `load`, `max`, `mul`, `reduce`, `rsqrt`, `sqrt`, `store`, `sub`, `zeros` | `tracer.EMITTABLE_OPS` |
| lowering coverage | 4 target とも 14/14、unlowered なし（実測） | `coverage`, `unlowered_ops` |

### 3.2 ハードウェアモデル（現行コードの固定値）

| target | warp/wavefront | occupancy: regs/unit | occupancy: smem/unit | occupancy: max warps/unit | launch: max smem/block | launch: max threads/block | launch: max regs/thread |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nvidia` | 32 | 65536 | 233472 | 64 | 232448 | 1024 | 255 |
| `amd_cdna` | 64 | 131072 | 65536 | 32 | 65536 | 1024 | 256 |
| `amd_rdna` | 32 | 98304 | 65536 | 32 | 65536 | 1024 | 256 |

識別子: `occupancy.HW`, `feasibility.LIMITS`。`nvidia` は H100/Hopper、
`amd_cdna` は MI300X/CDNA3、`amd_rdna` は RX7900XTX/RDNA3 としてモデル化されている。

MMA / bf16 の固定値:

- `SUPPORTED_MMA['nvidia']`: `(8,8,4)`, `(16,16,16)`, `(16,8,16)`
- `SUPPORTED_MMA['amd_cdna']`: `(32,32,8)`, `(16,16,4)`, `(16,16,16)`
- `SUPPORTED_MMA['amd_rdna']`: `(16,16,16)`
- `BF16_MATRIX`: NVIDIA=True、AMD CDNA=True、AMD RDNA=False

### 3.3 dtype・数値許容の定数

`SAFETY = 4.0`（`constants.SAFETY` / `tolerance.SAFETY`）。固定 atol/rtol は
`equivalence.TOLERANCE`、unit roundoff は `tolerance.UNIT_ROUNDOFF`、dtype 限界は
`envelope.DTYPE_LIMITS`。

| dtype | unit roundoff `u` | 固定 atol/rtol | max_normal | min_normal | exp overflow 閾値 |
|---|---:|---:|---:|---:|---:|
| `float16` | 0.00048828125 | 0.01 / 0.01 | 65504 | 6.1035156e-05 | 11.089866 |
| `bfloat16` | 0.00390625 | 0.02 / 0.02 | 3.3895314e+38 | 1.1754944e-38 | 88.718925 |
| `float32` | 5.9604645e-08 | 0.0001 / 0.0001 | 3.4028235e+38 | 1.1754944e-38 | 88.722839 |
| `float64` | 1.110223e-16 | 1e-07 / 1e-07 | 1.7976931e+308 | 2.2250739e-308 | 709.78271 |
| `tf32` | 0.00048828125 | 0.01 / 0.01 | 3.4028235e+38 | 1.1754944e-38 | 88.722839 |
| `float8_e4m3` | 0.0625 | 0.1 / 0.1 | 448 | 0.015625 | 6.1047932 |
| `float8_e5m2` | 0.125 | 0.2 / 0.2 | 57344 | 6.1035156e-05 | 10.956823 |
| `mxfp4_e2m1` | 0.5 | 0.8 / 0.8 | 6 | 1 | 1.7917595 |
| `mxfp6_e2m3` | 0.125 | 0.2 / 0.2 | 7.5 | 1 | 2.014903 |
| `mxfp6_e3m2` | 0.25 | 0.4 / 0.4 | 28 | 0.25 | 3.3322045 |

注意: MX 系の `max_normal/min_normal` は要素型の限界で、block scale の動的レンジを
含まない（`envelope.py` コメントの設計上の注記）。

### 3.4 検証アルゴリズムの既定値・閾値

| 機能 | 既定値 / 閾値 | 識別子 |
|---|---|---|
| 導出許容 | `safety=4.0`, `model='probabilistic'` | `derive_tolerance` |
| 実行時 audit の flip budget | `flip_budget=0.001` | `audit_runtime` |
| ノイズ測定 | `n_runs=16` | `measure_noise_floor`, `compare_stable`, `audit_cross_vendor` |
| batch 床タイル | `(32, 64, 128, 256, 512)` | `measure_batch_variance`, `audit_cross_vendor` |
| 分解能追加 run 上限 | `max_runs=1000000` | `runs_to_resolve` |
| decision top-k | `k=5` | `topk_flip_rate` |
| nucleus | `p=0.9`, `temperature=1.0` | `nucleus_flip_rate` |
| compare_task | `threshold=0.5`, `k=10`, `rtol=0.001`, `confidence=0.95` | `compare_task` |
| decision の BLOCK 格上げ | 予算の 10 倍、または budget 0 のとき 1% | `_FLIP_BLOCK_RATIO`, `_FLIP_BLOCK_MIN` |
| near-tie 健全性 | フリップ margin 中央値が全体の 50% 超で疑う | `_NEAR_TIE_MARGIN_FRAC` |
| rollout | `confidence=0.99`、survival 0.5 未満で BLOCK、p=0 の safe length は `2**62` | `analyze_rollout`, `_INF_LEN` |
| Wilson 上側限界 | `confidence=0.95`、n=0 で 1.0 | `flip_rate_upper_bound` |
| worstcase 探索 | `radius=1.0`, `steps=400`, `seed=0`, `restarts=4` | `search_worst_input` |
| worstcase WARN | 最悪発散が典型の 10 倍以上 | `analyze_worst_case` |
| attribution BLOCK | 最終発散が許容の 10 倍超 | `_BLOCK_DIV_RATIO` |
| blame | `ratio_threshold=2.0`、oracle 距離が許容の 10 倍超で BLOCK | `_RATIO_THRESHOLD_TIED`, `_BLOCK_DIST_RATIO` |
| envelope overflow 近接 | dtype 上限の 10% | `_OVERFLOW_WARN_FRAC` |
| envelope softmax 警告 | exp overflow 閾値の 70% | `_EXP_WARN_FRAC` |
| envelope scale BLOCK | 認証 scale の 1.5 倍超 | `_SCALE_BLOCK_RATIO` |
| denormal 警告 | 非ゼロ値の 1% | `_DENORMAL_FRAC_WARN` |
| systematic bias 警告 | bias 上側限界が BLOCK 閾値の 50% 超で WARN | `_WARN_BIAS_RATIO` |
| oracle 検査 | `rtol=1e-4` | `verify_oracle` |
| CI exit code | OK/INFO=0、WARN=1、BLOCK=2 | `report.exit_code` |

### 3.5 テスト規模（実測）

2026-12-14 に `tests/correctness/test_*.py` を数えた実測値:

- CPU correctness ファイル: 28
- `def test_` 関数: 302（`test_properties.py` は `def test_` でなく 10 property × 200 trials）
- `tests/gpu/test_*.py`: 1
- `tests/correctness/run.py`: rc=0、CPU suites PASS (28 files)、hardware required SKIP 2（2026-12-14 実走）
- `verify.py`: 168/168 invariants PASS（2026-12-14 実走）

## 4. 確かめ方

### 4.1 地図の主要な数字を再測定する

```bash
# DSL op・lowering coverage・autotune 候補数
PYTHONPATH=python python3 - <<'PY'
from tsugi.tracer import EMITTABLE_OPS
from tsugi.lowering import coverage, unlowered_ops
from tsugi.autotune import grid_search
print(len(EMITTABLE_OPS), sorted(EMITTABLE_OPS))
for t in ('nvidia', 'amd_cdna', 'amd_rdna', 'spirv'):
    print(t, coverage(t), sorted(unlowered_ops(t)))
print('nvidia candidates', len(grid_search('nvidia')))
print('amd candidates', len(grid_search('amd')))
PY

# テストファイル数とテスト関数数
python3 - <<'PY'
from pathlib import Path
import re
files = sorted(Path('tests/correctness').glob('test_*.py'))
count = sum(len(re.findall(r'^def test_', p.read_text(encoding='utf-8'), re.M)) for p in files)
print(len(files), count)
PY
```

### 4.2 入口の成功を再現する

```bash
# 統合監査デモ（rc=0 が期待値）
PYTHONPATH=python python3 examples/audit_demo.py

# portcheck CLI（付例では WARN だが report() は portable なので rc=0）
PYTHONPATH=python python3 -m tsugi.portcheck examples/user_kernel.py

# examples の import/define smoke
for ex in examples/matmul.py examples/user_kernel.py examples/audit_demo.py; do
  PYTHONPATH=python python3 "$ex" >/dev/null || exit 1
done
```

### 4.3 テスト全走・不変条件全走

```bash
# CPU correctness 28 ファイル + GPU contract。GPU が無ければ GPU 実機経路は skip。
python3 tests/correctness/run.py

# verify.py の不変条件。2026-12-14 実測の期待値は 168/168。
python3 verify.py

# lint（CI 参照定義と同じ範囲。ruff がある環境のみ）
ruff check python/ verify.py tests/ examples/
```

### 4.4 未検証部分を確認する

- `torch` を導入した環境で `import tsugi_torch` 後に `'tsugi' in torch._dynamo.list_backends()` を確認する。
- LLVM/MLIR + NVIDIA/AMD GPU 環境で C++ build と GPU correctness を実行する。現行 clone では未検証。
- `emit_machine_code=True` が `NotImplementedError` でなくなるまでは、PTX/AMDGCN 生成を「実装済み」と扱わない。
