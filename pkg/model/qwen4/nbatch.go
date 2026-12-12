package qwen4

// Prefill uses Forward -> forwardPrefillChunks when nBatch>1: serial tokens inside each chunk so GDN SSM/conv, QSA KV, and PLE history stay consistent with startPos.
// True batched GDN/QSA GEMM is a future optimization.
//
// Context: GGUF may advertise up to 1M tokens. v1 does not promise full 1M without sliding-window / KV paging - cap practical ctx in deployment.
