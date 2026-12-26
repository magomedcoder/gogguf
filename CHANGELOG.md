# Changelog

## dev
- CPU: Q8_0 GEMV quantizes activations to Q8 once, then 4-row Q8*Q8 (AVX-VNNI / AVX2); SIMD `QuantizeQ8_0`. Decode ~+20% on Qwen3 Q8_0 (i5-14400F).

## v0.1.1 - 16 December 2026

- CPU: fuse quant `DotBlock` paths (Q2-Q8_K / Q4-Q5_0/1); FP16->FP32 LUT; Q8_0 AVX2 dual-FMA.
- Prefill: `MatMulMat` dequant-once for Q8_0 / Q4_0/1 / Q5_0/1 / Q2-Q6_K / Q8_K.
- Tools: `profile` (op wall breakdown, prefill/decode, optional pprof); `bench --profile` / `--cpuprofile`.

## v0.1.0 - 12 December 2026

- Initial release.
