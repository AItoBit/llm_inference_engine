# Paged CPU inference

Run a pretrained TinyStories decoder in stable Rust (1.85+). This implementation targets the legacy llama2.c Stories260K layout with five layers, eight query heads, four KV heads, RoPE, RMSNorm, SwiGLU and tied embeddings. The demo starts at BOS and greedily emits up to 128 vocabulary pieces. Byte fallback pieces appear literally. Arbitrary prompts, GPU execution and other architectures are outside this version.

## Reproduce from this directory

```sh
base=https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K
curl -fL "$base/stories260K.bin" -o stories260K.bin
curl -fL "$base/tok512.bin" -o tok512.bin
cargo test --release
cargo run --release -- stories260K.bin tok512.bin
cargo run --release -- stories260K.bin bench
```

Weights and tokenizer come from [Karpathy's TinyLlamas](https://huggingface.co/karpathy/tinyllamas). SHA-256 values for this run follow.

```text
b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696  stories260K.bin
037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312  tok512.bin
```

## Experiment

Four active requests share a fixed pool. Each scheduler tick advances each active request by one token sequentially on one CPU thread. Finished requests return pages before the next admission. Attention reads logical positions through each request's page table with online softmax. Tests exercise failed allocation, recycling and all 512 logits across fragmented and contiguous storage.

All 32 requests arrive together and start with BOS. Fixed decode budgets of 8, 64, 16, 24, 32, 8, 48 and 16 repeat four times, ignoring EOS. Page size 64 assigns one contiguous block per request. Page size 8 allocates incrementally. Both use the same attention code. Each pair asserts identical token streams. TTFT includes queueing and uses nearest-rank p95. Timing excludes model loading and pool construction.

Five paired rounds after warmup, Rust 1.100.1, shared CPU environment. Median throughput was 5845.0 tokens/s contiguous and 5841.2 paged. Median p95 TTFT was 127.59 ms and 127.65 ms respectively. Timing varied substantially. Peak assigned KV payload fell 43.75% while allocated KV capacity stayed constant. Neither metric measures process RSS.

Raw output including the initial eight-token warmup follows.

```text
page=8 tokens/s=3767.4 p95_ttft_ms=0.16 peak_assigned_KiB=10 reserved_KiB=40
page=64 tokens/s=6249.8 p95_ttft_ms=117.57 peak_assigned_KiB=320 reserved_KiB=320
page=8 tokens/s=6207.2 p95_ttft_ms=118.77 peak_assigned_KiB=180 reserved_KiB=320
page=8 tokens/s=5851.8 p95_ttft_ms=127.65 peak_assigned_KiB=180 reserved_KiB=320
page=64 tokens/s=6050.0 p95_ttft_ms=121.69 peak_assigned_KiB=320 reserved_KiB=320
page=64 tokens/s=5845.0 p95_ttft_ms=127.59 peak_assigned_KiB=320 reserved_KiB=320
page=8 tokens/s=5841.2 p95_ttft_ms=119.84 peak_assigned_KiB=180 reserved_KiB=320
page=8 tokens/s=328.6 p95_ttft_ms=2572.26 peak_assigned_KiB=180 reserved_KiB=320
page=64 tokens/s=2152.3 p95_ttft_ms=337.99 peak_assigned_KiB=320 reserved_KiB=320
page=64 tokens/s=1794.7 p95_ttft_ms=391.84 peak_assigned_KiB=320 reserved_KiB=320
page=8 tokens/s=1600.3 p95_ttft_ms=466.14 peak_assigned_KiB=180 reserved_KiB=320
```
