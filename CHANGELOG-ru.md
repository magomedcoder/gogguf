# Changelog

## dev
- CPU: Q8_0 GEMV квантует активации в Q8 один раз, затем 4-row Q8*Q8 (AVX-VNNI / AVX2); SIMD `QuantizeQ8_0`. Decode ~+20% на Qwen3 Q8_0 (i5-14400F).

## v0.1.1 - 16 декабря 2026

- CPU: fused `DotBlock` для квантов (Q2-Q8_K / Q4-Q5_0/1); LUT FP16->FP32; Q8_0 AVX2 dual-FMA.
- Prefill: `MatMulMat` dequant-once для Q8_0 / Q4_0/1 / Q5_0/1 / Q2-Q6_K / Q8_K.
- Tools: `profile` (разбивка wall-time по ops, prefill/decode, опциональный pprof); `bench --profile` / `--cpuprofile`.

## v0.1.0 - 12 декабря 2026

- Первая сборка.
