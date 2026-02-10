# Complex Number Support for Burn

## Context

burn には Float / Int / Bool の3つの TensorKind があるが、Complex テンソルがない。
科学計算全般 (量子力学、電磁気、流体力学等) で複素数テンソルは必須。
新しい `Complex` TensorKind を追加し、段階的に全バックエンドでフル演算をサポートする。

## Design Decisions

1. **Interleaved 表現**: Backend に `ComplexTensorPrimitive` を追加。メモリ上は `[re0,im0,re1,im1,...]` の1バッファ
2. **ComplexElement trait**: Element とは別 (complex は total ordering / MIN/MAX がない)
3. **精度**: C64 (`Complex<f32>`) + C128 (`Complex<f64>`)
4. **Numeric<B> は実装しない**: 順序依存の操作が complex に適用不可。直接 impl で算術提供
5. **段階的実装**: burn-std → burn-backend → NdArray → 他バックエンド

---

## Phase 1: Type System Foundation

### 1.1 DType に C64 / C128 を追加

**File:** `crates/burn-std/src/tensor/dtype.rs`

- `DType` enum に `C64`, `C128` バリアントを追加
- `ComplexDType` enum を新設 (`FloatDType` / `IntDType` と同パターン)
- `size()` (C64=8, C128=16), `name()`, `is_complex()` を追加/更新
- `From<ComplexDType> for DType` / `From<DType> for ComplexDType` 変換

### 1.2 num-complex 依存を追加

**Files:**
- `crates/burn-std/Cargo.toml` - `num-complex = { version = "0.4", default-features = false }`
- `crates/burn-backend/Cargo.toml` - 同上

### 1.3 ComplexElement trait を作成

**New file:** `crates/burn-backend/src/element/complex.rs`

```rust
pub trait ComplexElement: Debug + Display + Default + Send + Sync + Copy + 'static {
    type Float: Element;  // f32 or f64
    fn dtype() -> DType;
    fn from_real_imag(re: Self::Float, im: Self::Float) -> Self;
    fn real(&self) -> Self::Float;
    fn imag(&self) -> Self::Float;
    fn conj(&self) -> Self;
    fn abs(&self) -> Self::Float;
    fn zero() -> Self;
    fn one() -> Self;
}
```

`num_complex::Complex<f32>` と `Complex<f64>` に実装。

**File:** `crates/burn-backend/src/element/mod.rs` - `mod complex` 追加

---

## Phase 2: Backend Core Infrastructure

### 2.1 Complex TensorKind マーカー

**File:** `crates/burn-backend/src/tensor/kind.rs`

```rust
#[derive(Clone, Debug)]
pub struct Complex;

impl<B: Backend> TensorKind<B> for Complex {
    type Primitive = B::ComplexTensorPrimitive;
    fn name() -> &'static str { "Complex" }
}
```

### 2.2 Backend trait を拡張

**File:** `crates/burn-backend/src/backend/base.rs`

```rust
pub trait Backend:
    FloatTensorOps<Self>
    + BoolTensorOps<Self>
    + IntTensorOps<Self>
    + ComplexTensorOps<Self>  // NEW
    + ModuleOps<Self>
    + ActivationOps<Self>
    + QTensorOps<Self>
    + TransactionOps<Self>
    + ...
{
    // NEW
    type ComplexTensorPrimitive: TensorMetadata + 'static;
    type ComplexElem: ComplexElement;
    // ...existing...
}
```

### 2.3 型エイリアス

**File:** `crates/burn-backend/src/tensor/alias.rs`

```rust
pub type ComplexTensor<B> = <B as Backend>::ComplexTensorPrimitive;
pub type ComplexElem<B> = <B as Backend>::ComplexElem;
```

### 2.4 ComplexTensorOps trait

**New file:** `crates/burn-backend/src/backend/ops/complex_tensor.rs`

| カテゴリ | メソッド |
|---------|---------|
| 構築 | `complex_from_data`, `complex_into_data`, `complex_from_real_imag`, `complex_zeros`, `complex_ones`, `complex_random` |
| 分解 | `complex_real` (→FloatTensor), `complex_imag` (→FloatTensor) |
| 形状 | `complex_reshape`, `complex_transpose`, `complex_swap_dims`, `complex_slice`, `complex_slice_assign`, `complex_cat`, `complex_flip`, `complex_permute`, `complex_expand` |
| 算術 | `complex_add`, `complex_sub`, `complex_mul`, `complex_div`, `complex_neg`, `complex_mul_scalar`, `complex_add_scalar` |
| 複素固有 | `complex_conj`, `complex_abs` (→FloatTensor), `complex_angle` (→FloatTensor) |
| 超越 | `complex_exp`, `complex_log`, `complex_sqrt`, `complex_pow` |
| 三角 | `complex_sin`, `complex_cos`, `complex_tanh` |
| 行列 | `complex_matmul` |
| 縮約 | `complex_sum`, `complex_sum_dim`, `complex_mean`, `complex_mean_dim` |
| 比較 | `complex_equal` (→BoolTensor), `complex_not_equal` (→BoolTensor) |
| デバイス | `complex_device`, `complex_to_device` |

**File:** `crates/burn-backend/src/backend/ops/mod.rs` - `mod complex_tensor` 追加

### 2.5 HandleKind を更新

**File:** `crates/burn-ir/src/backend.rs`

`HandleKind::Complex(B::ComplexTensorPrimitive)` バリアントを追加。
`BackendIr` にも `complex_tensor` / `complex_tensor_handle` メソッド追加。

---

## Phase 3: NdArray Backend (リファレンス実装)

### 3.1 NdArrayTensor の complex 対応

**File:** `crates/burn-ndarray/src/tensor.rs`

既存の `NdArrayTensor` (dynamic typed) に `Complex<f32>` / `Complex<f64>` の `SharedArray` を格納可能にする。

### 3.2 ComplexNdArrayElement trait

**File:** `crates/burn-ndarray/src/element.rs`

`NdArrayElement` に相当する `ComplexNdArrayElement` trait を新設。
ndarray の `LinalgScalar`, `ScalarOperand` 等を要求。

### 3.3 ComplexTensorOps 実装

**New file:** `crates/burn-ndarray/src/ops/complex_tensor.rs`

- 算術: ndarray の標準演算子 (`+`, `-`, `*`, `/`)
- 超越: `mapv(|z| z.exp())` 等 (num-complex が提供)
- matmul: ndarray の `dot()` (Complex に対応済み)
- from_real_imag: 2つの float array を zip して Complex array を作成

**File:** `crates/burn-ndarray/src/ops/mod.rs` - module 追加
**File:** `crates/burn-ndarray/src/backend.rs` - `ComplexTensorPrimitive = NdArrayTensor`, `ComplexElem = Complex<E>`, `supports_dtype` に C64/C128 追加

---

## Phase 4: User-Facing Tensor API

**New file:** `crates/burn-tensor/src/tensor/api/complex.rs`

```rust
impl<B: Backend, const D: usize> Tensor<B, D, Complex> {
    pub fn from_real_imag(real: Tensor<B, D>, imag: Tensor<B, D>) -> Self;
    pub fn real(self) -> Tensor<B, D>;
    pub fn imag(self) -> Tensor<B, D>;
    pub fn conj(self) -> Self;
    pub fn abs(self) -> Tensor<B, D>;      // → Float
    pub fn angle(self) -> Tensor<B, D>;    // → Float
    pub fn exp(self) -> Self;
    pub fn log(self) -> Self;
    pub fn matmul(self, other: Self) -> Self;
    // ... etc
}
```

`std::ops::Add/Sub/Mul/Div/Neg` も `Tensor<B, D, Complex>` に実装。

**File:** `crates/burn-tensor/src/tensor/api/mod.rs` - `mod complex` 追加

---

## Phase 5: Testing

- `crates/burn-backend/src/element/complex.rs` に unit tests
- `crates/burn-tensor/src/tests/ops/complex.rs` を新規作成
- `crates/burn-backend-tests/` にテストマクロ追加、NdArray で実行

テスト項目:
- 構築/分解: from_real_imag → real/imag roundtrip
- 算術: add, sub, mul, div, neg
- 複素固有: conj, abs, angle
- 超越: exp, log, sqrt
- 行列: matmul
- Data roundtrip: from_data → into_data

---

## Phase 6 (将来): 他バックエンド + FFT

- Tch: LibTorch ネイティブ c64/c128 を活用
- CubeCL: GPU カーネルの実装
- Fusion / Autodiff / Router: デコレータ対応
- FFT: `complex_fft`, `complex_ifft`, `float_rfft`

---

## File Change Summary

| Crate | File | Change |
|-------|------|--------|
| burn-std | `src/tensor/dtype.rs` | C64/C128 DType, ComplexDType enum |
| burn-std | `Cargo.toml` | num-complex dependency |
| burn-backend | `src/element/complex.rs` | NEW: ComplexElement trait + impls |
| burn-backend | `src/element/mod.rs` | export complex module |
| burn-backend | `src/backend/ops/complex_tensor.rs` | NEW: ComplexTensorOps trait |
| burn-backend | `src/backend/ops/mod.rs` | export complex_tensor |
| burn-backend | `src/backend/base.rs` | Add ComplexTensorOps + associated types to Backend |
| burn-backend | `src/tensor/kind.rs` | Complex marker type |
| burn-backend | `src/tensor/alias.rs` | ComplexTensor, ComplexElem aliases |
| burn-backend | `Cargo.toml` | num-complex dependency |
| burn-ir | `src/backend.rs` | HandleKind::Complex + BackendIr methods |
| burn-ndarray | `src/ops/complex_tensor.rs` | NEW: impl ComplexTensorOps |
| burn-ndarray | `src/ops/mod.rs` | module export |
| burn-ndarray | `src/element.rs` | ComplexNdArrayElement trait |
| burn-ndarray | `src/backend.rs` | ComplexTensorPrimitive/ComplexElem types |
| burn-ndarray | `src/tensor.rs` | Complex SharedArray support |
| burn-tensor | `src/tensor/api/complex.rs` | NEW: Tensor<B,D,Complex> API |
| burn-tensor | `src/tensor/api/mod.rs` | module export |

## Verification

1. `cargo check -p burn-std` - DType コンパイル確認
2. `cargo check -p burn-backend` - trait 定義のコンパイル確認
3. `cargo check -p burn-ndarray` - NdArray 実装のコンパイル確認
4. `cargo test -p burn-backend` - ComplexElement テスト
5. `cargo test -p burn-ndarray` - NdArray complex ops テスト
6. 動作確認:
   ```rust
   let real = Tensor::<NdArray, 2>::from_data([[1.0, 2.0], [3.0, 4.0]], &device);
   let imag = Tensor::<NdArray, 2>::from_data([[0.5, 1.0], [1.5, 2.0]], &device);
   let z = Tensor::<NdArray, 2, Complex>::from_real_imag(real, imag);
   let result = z.clone() * z.conj(); // |z|^2, imag part should be ~0
   ```
