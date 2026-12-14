---
title: A Rust core and SIMD
summary: Moving the hot code to Rust only where it can be measured to help - a scaling experiment that said where the room was, a Rust crate Python can call without copying, AVX2 intrinsics written safely, work stealing across fast and slow cores, and the finding that decode was already at the memory roofline.
---

> **What you'll learn in this chapter**
>
> - Why "rewrite it in Rust" is not a speed-up by itself, and how to find out in advance where it could be one
> - The roofline idea: every kernel is limited either by memory bandwidth or by arithmetic
> - How a Rust crate becomes a Python module (PyO3, maturin) and shares arrays with PyTorch without copying
> - Writing SIMD in Rust: intrinsics, `unsafe`, `#[target_feature]`, and choosing the code path at run time
> - Work stealing: how cutting work into many small pieces lets fast and slow cores finish together
> - A benchmark mistake caught by its own follow-up: 27 GB/s that was really the cache
> - The conclusion that redirected the project: decode can't get faster this way; prompt processing can

> **Key concepts**
>
> - **Rust, Cargo, crate:** the language, its build tool, and a package of Rust code.
> - **FFI, PyO3, maturin:** how one language calls another; the Rust library for Python bindings; the tool that
>   builds a Rust crate into a Python package.
> - **Intrinsics:** functions that compile to one specific CPU instruction, like `_mm256_fmadd_ps`.
> - **`unsafe`, target features:** Rust's marker for code the compiler can't check; enabling instructions such as
>   AVX2 for one function.
> - **Thread pool, rayon, work stealing:** a fixed set of worker threads; Rust's data-parallelism library; idle
>   workers taking tasks from busy workers' queues.
> - **Static vs dynamic scheduling:** equal shares decided up front vs small pieces handed out as threads become free.
> - **Roofline:** the speed limit of a kernel, set by whichever of memory bandwidth or arithmetic runs out first.

## 10.1 Where is there room?

Chapter 1 promised a Rust core, and Stage 7 is where it starts. But the build log opened the stage with a warning:
**"Rewrite it in Rust" is not a speed-up by itself.** The kernels were already compiled C++, and Python overhead was
2–13% of a decode step (Chapter 5). So the first question was where there was any room to gain, using the
**roofline** idea: a kernel's speed is limited by memory bandwidth or by arithmetic, whichever runs out first, and
work at one limit can only get faster by changing what limits it.

The honest expectations, from earlier measurements (Step 31):

- **Decode:** Qwen-1.5B int8 reads 1.78 GB per token at 10.6 tok/s, which is **18.9 GB/s, about 90% of the 21 GB/s
  the RAM can deliver.** At most ~10% to gain: the Python overhead, maybe a little bandwidth.
- **Prompt processing (prefill):** compute-bound at about 50 tok/s for the 1.5B model, and using only the **2
  P-cores**, because the equal-share split made everything wait for the 8 slower E-cores (Chapters 5, 6 and 8). Two
  ways to gain: work stealing, so all 10 cores help, and the CPU's AVX-VNNI integer instructions instead of converting
  every weight to float32. Prefill speed is the wait before the first word, which matters for long prompts, documents
  and retrieval.

**Prediction:** decode +0–10%; prefill **2–3×**. And a plan in small steps, each measured: first find out how the
existing C++ kernel scales with threads; then port the decode kernel to Rust with work stealing and check it
matches; then a prefill kernel, checking accuracy *before* speed (W8A8 had failed once already, Chapter 6); then use
it in the engine.

## 10.2 Measure first: how does the C++ kernel scale?

The fused gate+up matrix of Qwen-1.5B, 27.5 MB in int8, more than twice the L3 cache; minimum of several runs
(Step 31b):

| Threads | Decode, M=1 (ms) | Effective GB/s | Prefill, M=256 (ms) | GFLOP/s |
|---|---|---|---|---|
| 1 | 1.77 | 15.6 | 140.6 | 100 |
| **2** | 1.26 | 21.8 | **72.5** | **194** |
| 4 | 1.36 | 20.2 | 104.6 | 135 |
| 6 | 1.12 | 24.5 | 80.2 | 176 |
| 8 | 1.04 | 26.5 | 83.0 | 170 |
| 12 | **1.01** | **27.4** | 79.2 | 178 |

Three readings, two of them right:

1. **"Decode has more headroom than assumed":** 12 threads streamed **27.4 GB/s**, not 21. The explanation seemed
   sound: one core can't keep enough memory requests in flight to saturate RAM, so more cores, even slow ones, means
   more bandwidth. That would make decode worth ~25% more, and the prediction was raised to +15–25%. Section 10.6
   shows it was mostly wrong.
2. **Prefill is held back by static scheduling, exactly as suspected.** Two threads on the P-cores gave 194 GFLOP/s.
   Adding E-cores made it *slower* (4 threads: 135), because each thread gets an equal share and the P-cores then
   wait for the E-cores. On paper the 8 E-cores together have at least as much arithmetic as the 2 P-cores, so a kernel
   that shares work dynamically should clearly beat 194.
3. **4 threads is the worst case for both**: the 2 P-cores plus their own hyper-threads, all competing for the same
   arithmetic units.

## 10.3 A Rust crate that Python can call

The Rust code lives in `rust/`, a crate called `engine_rs`, built into a Python module:

- **PyO3** writes the Python bindings: a Rust function marked `#[pyfunction]` becomes callable from Python.
- **maturin** builds the crate into a wheel: `pip install ./rust` compiles it in release mode and installs it.
- **rust-numpy** reads NumPy arrays without copying. A PyTorch tensor and a NumPy array can share the same memory
  (`tensor.numpy()` is free), so weights loaded by the Python engine are read by Rust in place.
- **rayon** provides the thread pool.

```toml
[lib]
name = "engine_rs"
crate-type = ["cdylib", "rlib"]   # cdylib: the Python module; rlib: so `cargo test` can link it

[dependencies]
rayon = "1.12"
# The Python bindings are optional, so `cargo test` can test the kernels as plain Rust.
pyo3 = { version = "0.30", features = ["abi3-py310"], optional = true }
numpy = { version = "0.30", optional = true }

[features]
python = ["dep:pyo3", "dep:numpy"]

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
```

Making the Python bindings an **optional feature** was a small decision with a large effect: `cargo test` builds and
tests the kernels as plain Rust, with no Python involved, so kernel bugs are caught by fast Rust unit tests before any
Python test runs.

A binding is short. It checks shapes (a wrong shape becomes a Python `ValueError`, not a crash), borrows the arrays'
memory, and **releases Python's global interpreter lock** while computing, so the HTTP server's other threads keep
running during a long matmul:

```rust
#[pyfunction]
fn int8_linear<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    q: PyReadonlyArray2<'py, i8>,
    scale: PyReadonlyArray1<'py, f32>,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (m, k) = (x.shape()[0], x.shape()[1]);
    let n = q.shape()[0];
    if q.shape()[1] != k || scale.len() != n {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {:?}, q {:?}, scale {:?}", x.shape(), q.shape(), scale.shape())));
    }
    // as_slice fails (with a Python error) unless the array is contiguous.
    let (xs, qs, ss) = (x.as_slice()?, q.as_slice()?, scale.as_slice()?);
    let mut out = vec![0.0f32; m * n];
    // Release the GIL while computing: other Python threads (the HTTP server)
    // keep running.
    py.detach(|| kernels::int8_linear(xs, m, qs, ss, n, k, &mut out, chunk));
    Ok(Array2::from_shape_vec((m, n), out).expect("shape").into_pyarray(py))
}
```

## 10.4 SIMD in Rust

The decode kernel is the same algorithm as Chapter 6's C++: widen 8 int8 weights to floats, fused multiply-add with 8
activations, four independent accumulators. Rust exposes the same CPU instructions as **intrinsics** in
`std::arch::x86_64`, with the same names as in C++:

```rust
/// dot(w, x) for one weight row, 32 weights per loop iteration.
///
/// Safety: the CPU must support AVX2 and FMA, and `w.len() == x.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    let len = w.len();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    // Four independent accumulators: an FMA takes ~4 cycles to finish, so with
    // a single accumulator each FMA would wait for the previous one.
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut k = 0;
    while k + 32 <= len {
        // SAFETY: k + 32 <= len, so all 32 int8 and 32 floats are in bounds.
        unsafe {
            let w32 = _mm256_loadu_si256(wp.add(k) as *const __m256i);
            let lo = _mm256_castsi256_si128(w32);
            let hi = _mm256_extracti128_si256::<1>(w32);
            a0 = _mm256_fmadd_ps(i8x8_to_f32(lo), _mm256_loadu_ps(xp.add(k)), a0);
            a1 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128::<8>(lo)), _mm256_loadu_ps(xp.add(k + 8)), a1);
            a2 = _mm256_fmadd_ps(i8x8_to_f32(hi), _mm256_loadu_ps(xp.add(k + 16)), a2);
            a3 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128::<8>(hi)), _mm256_loadu_ps(xp.add(k + 24)), a3);
        }
        k += 32;
    }
    let mut sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for i in k..len {
        sum += w[i] as f32 * x[i]; // leftover tail
    }
    sum
}
```

Three Rust-specific pieces make this safe to use:

- **`#[target_feature(enable = "avx2,fma")]`** compiles this one function with AVX2 and FMA instructions, whatever
  the rest of the crate is compiled for. Running it on a CPU without them would crash, so the function is `unsafe` to
  call.
- **`unsafe` blocks are small and explained.** The raw pointer loads are the only operations the compiler can't check;
  each block carries a `SAFETY:` comment saying why it is in bounds.
- **A safe wrapper chooses at run time.** The public function checks the CPU once (the detection macro caches its
  answer) and falls back to plain Rust otherwise:

```rust
/// dot(w, x): AVX2 when the CPU has it, otherwise plain Rust.
#[inline]
pub fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len(), "dot: length mismatch");
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 + FMA checked just above; lengths checked by the assert.
        return unsafe { avx2::dot_i8_f32(w, x) };
    }
    dot_i8_f32_scalar(w, x)
}
```

The plain version, `dot_i8_f32_scalar`, is one line of iterator code. It is both the fallback and the **reference**
the SIMD version is tested against. That pattern (a simple, obviously correct version next to every fast one, and a
test comparing them) is used for every kernel in Part IV. The tests here check the SIMD dot product against the
scalar one for every tail length from 0 to 8,960, so the leftover loop after the last full 32 is covered, plus the
linear layer against a naive triple loop, and that wrong shapes are rejected.

## 10.5 Work stealing

The new part is how the work is shared. The C++ kernel split the output rows into one equal band per thread, so every
call waited for the slowest band. The Rust kernel cuts the output rows into **chunks of 64** and hands them to
rayon's pool:

```rust
/// out_t[n, m] = scale[n] * dot(q[n, :], x[m, :]), in parallel over row chunks.
fn rows_transposed(x: &[f32], m: usize, q: &[i8], scale: &[f32], k: usize,
                   out_t: &mut [f32], chunk: usize) {
    pool::get().install(|| {
        out_t.par_chunks_mut(chunk * m).enumerate().for_each(|(c, block)| {
            for (j, row_out) in block.chunks_mut(m).enumerate() {
                let r = c * chunk + j;
                let w = &q[r * k..(r + 1) * k];
                for (i, o) in row_out.iter_mut().enumerate() {
                    *o = scale[r] * dot_i8_f32(w, &x[i * k..(i + 1) * k]);
                }
            }
        });
    });
}
```

rayon's pool uses **work stealing**: each worker has its own queue of tasks, and a worker that runs out takes tasks
from another worker's queue. With many more chunks than threads, a fast P-core simply finishes more chunks than a slow
E-core, and all threads run out of work at about the same time. Nobody waits for a fixed share on the slowest core.

The chunk size is a trade-off written into the code: small enough that there are many more tasks than threads (so
stealing can balance them), large enough that handing out a task (about a microsecond) is cheap next to doing it.

```rust
/// Output rows per task. Small enough that there are many more tasks than
/// threads (so stealing can balance fast and slow cores), large enough that
/// handing out a task (~a microsecond) is cheap compared with doing it.
pub const DEFAULT_CHUNK: usize = 64;
```

## 10.6 The result, and a correction

Decode ($M = 1$) on Qwen-1.5B's shapes, C++ against Rust, milliseconds, best of 5 interleaved rounds
(`experiments/rust_int8_kernel.py`):

| | qkv | o | gate_up | down | lm_head (233 MB) |
|---|---|---|---|---|---|
| C++ 2 threads | 0.08 | 0.06 | 1.06 | 0.39 | 11.10 |
| C++ 12 threads | 0.05 | 0.04 | 0.94 | 0.21 | 10.48 |
| Rust 2 threads | 0.11 | 0.10 | 1.12 | 0.40 | 11.08 |
| Rust 6 threads | 0.07 | 0.05 | 0.94 | 0.30 | 10.74 |
| Rust 12 threads | 0.12 | 0.09 | 1.00 | 0.35 | 10.93 |
| Rust 12 threads, chunk 16 / 256 | 0.13 / 0.18 | 0.09 / 0.15 | 0.95 / 0.99 | 0.37 / 0.45 | 10.64 / 10.94 |

Rust and C++ agree (relative difference under 10⁻⁵) and run at the same speed. No surprise for the same instructions.
The surprise was in the last column.

**The 27 GB/s of Section 10.2 was partly the cache.** When the same 27.5 MB matrix is multiplied over and over, part
of it is still in the 12 MB L3 cache from the previous run, and more threads fetch that part faster. The output layer,
233 MB and far larger than any cache, is the honest test: 2 threads, 11.1 ms (21 GB/s); 12 threads, 10.5 ms
(22 GB/s). **Only ~6% more**, not 25%.

It was the same trap as in Chapter 6, in a subtler form: the matrix was bigger than the cache, but not big enough
for repeated runs to start cold. The lesson, written in the log: **when benchmarking a memory-bound kernel, make the
data much bigger than the caches, or you measure the cache.**

A second detail: on the tiny attention projections (`qkv` and `o`, about 3 MB), Rust was *slower* than C++ (0.10
against 0.05 ms). The fixed cost of a call (Python to Rust, allocating the output, waking 12 threads) dominates a
kernel that only takes tens of microseconds. That cost matters later, when the whole decode step moves into Rust
(Chapters 13 and 14).

## 10.7 What it meant

The conclusions in the build log redirected the rest of the project:

1. **Decode is at the memory roofline.** Neither Rust nor work stealing can make it meaningfully faster: the RAM
   delivers about 22 GB/s whoever asks for it. The only ways to speed up decode are **fewer bytes per token** (4-bit
   weights, Chapter 13) or **more tokens per read** (batching and speculation, Chapters 8 and 9).
2. **The Rust work should target prefill**, which is compute-bound and was using only 2 of the 10 cores.
3. **Small calls are expensive** across the Python–Rust boundary; fine for big matrices, a problem for small ones.

The decode kernel itself was a success in a different sense. It proved the toolchain (crate, bindings, SIMD, runtime
detection, the thread pool, plain-Rust tests) on a kernel whose correct answer was already known, before using it for
the kernels that matter. Chapter 11 uses all of it to process prompts with int8 arithmetic.

## Summary

- Rewriting in Rust is not a speed-up by itself. Ask where the roofline is first: decode was at ~90% of the RAM's
  bandwidth; prefill was compute-bound on 2 of 10 cores.
- The crate `engine_rs`: PyO3 bindings behind an optional feature, maturin to build, rust-numpy to share arrays with
  PyTorch without copying, rayon for threads. Release the GIL during long calls.
- SIMD in Rust: `std::arch` intrinsics in a `#[target_feature]` function, small documented `unsafe` blocks, a safe
  wrapper that checks the CPU at run time, and a scalar reference to test against.
- Work stealing: chunks of 64 rows on a rayon pool, so fast cores take more chunks.
- Rust matched C++ exactly. A 27.5 MB matrix still benefited from the 12 MB cache across repeated runs; the 233 MB
  output layer showed only ~6% from more threads. Use data much larger than the caches.
- Decode can only get faster with fewer bytes or more tokens per read. Prefill is where Rust can help.

**Next:** Chapter 11 processes prompts with int8 arithmetic on the CPU's AVX-VNNI instructions, after first proving
that rounding the activations is accurate enough this time.
