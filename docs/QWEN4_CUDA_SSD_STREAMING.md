# Qwen4-35B-A3B SSD Streaming on CUDA

[README](../README.md) · [SSD streaming](SSD_STREAMING.md) · [Qwen4-35B](QWEN4_35B.md)

This branch adds routed-expert SSD streaming for Qwen4-35B-A3B on a single
CUDA GPU. Upstream streams Qwen4 on Metal only; on CUDA it loads the whole
model as resident. With streaming, the Q4_K model runs on a 16 GB card: the
non-routed weights stay in VRAM and the routed experts are served from a
VRAM cache backed by the GGUF in the OS page cache.

Greedy output is unchanged: every expert row reads the same weight bytes
with the same arithmetic as the resident path. On the test machine below,
every streamed variant generated the same 1000 tokens as upstream `main`.

## Usage

```sh
make cuda CUDA_ARCH=sm_89     # your GPU's architecture
DS4_QWEN4_NO_VISION=1 DS4_CUDA_END_STREAM_SYNC=1 DS4_QWEN4_PREFILL_BOOST=4096 \
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --cuda --ssd-streaming \
      --ctx 32768 --prefill-chunk 1024
```

Long prompts are read in 4096-token chunks: the expert cache lends its tail
to the wider prefill buffers and gets it back, with its resident experts,
before generation.

`ds4-server` takes the same flags. The expert cache is sized automatically
from the VRAM that is still free once the non-routed weights, the context
and the prefill buffers are allocated, minus a 0.75 GiB reserve
(`DS4_QWEN4_CUDA_RESERVE_GB`) for prefill's compact expert copy and slack.
The startup log reports it, for example `3669 experts cached in VRAM (6.05 GiB)`.

The host needs enough RAM to keep the routed experts in the page cache
(about 17 GiB for Q4_K), otherwise every cache miss becomes an SSD read.

## How it works

- **Cache.** Three VRAM arenas (gate, up, down) hold one expert per slot.
  Eviction is approximate LFU: the least used of a few randomly sampled
  slots, with recency as a tie breaker (`DS4_QWEN4_CACHE_POLICY=lru` for
  plain LRU).
- **Direct DMA.** The routed expert tensors of each layer are page-locked in
  place with `cudaHostRegister` on first use, so a miss is one DMA from the
  model mapping. If registration fails, misses go through pinned staging
  buffers filled by a small thread pool (`DS4_QWEN4_COPY_THREADS`).
- **Decode, zero-copy** (default). A VRAM table holds, for every
  (layer, expert), the address of its weights: a cache slot when the
  expert is resident, otherwise the device-mapped model, read by the kernel
  over PCIe. One kernel resolves the router's choice through the table and
  counts uses, so a layer needs no host work and no synchronization. Once per
  token, after the last layer is queued, the host reads the counters and
  promotes up to 48 hot experts into slots on a side stream
  (`DS4_QWEN4_ZC_PROMOTE`).
- **Missing experts copied first.** In zero-copy decode, the selected
  experts that are not in the cache are copied into a VRAM staging area by
  the same kernel that resolves their addresses, with 16-byte loads spread
  over the whole GPU; the expert kernels then read VRAM only. Same bytes,
  same arithmetic. When nothing is missing the kernel exits at once
  (`DS4_QWEN4_ZC_FETCH=0` restores the direct reads over PCIe).
- **Decode, host path** (`DS4_QWEN4_ZC=0`). The host reads the router
  selection by polling mapped memory, copies the misses into slots and runs
  the unchanged resident kernels with the arenas as expert tensors.
- **Prefill** copies the distinct experts of each chunk into a compact
  buffer and uses the resident batched kernels.
- **Wider prefill** (`DS4_QWEN4_PREFILL_BOOST=N`, opt-in). The cache arenas
  live in one reserved CUDA virtual address range, mapped in 32 MiB chunks.
  A session prefill longer than `--prefill-chunk` unmaps the tail of the
  cache, resizes only the batch transients to N rows, prefills in N-token
  chunks, then restores the transients and maps the tail back. Slots stay
  contiguous for the in-place kernels and the experts outside the tail stay
  resident; the zero-copy tables are refilled after each resize. Without the
  variable the arenas use `cudaMalloc` as before.
- **No mid-token flush.** `ds4_gpu_flush_commands()` is a device-wide
  synchronization on CUDA, so the early flush that helps Metal only stalls
  the host; it is skipped when streaming on CUDA
  (`DS4_QWEN4_FLUSH_LAYER=N` still forces one). Resident CUDA is unchanged.
- **`DS4_QWEN4_NO_VISION=1`** leaves the built-in vision encoder unmapped.
  On CUDA it would take 0.84 GiB of VRAM that the expert cache can use;
  `/read image.png` then fails with `vision encoder is not loaded`.

## Measurements

Test machine: RTX 4080 SUPER 16 GB (driver 617.42), Core i5-12600K,
37 GiB of RAM given to WSL2 (kernel 6.18), model on a local NVMe SSD,
`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, page cache warm.

Each run generates 1000 tokens greedily with `--ctx 32768 --nothink
--temp 0 --prefill-chunk 1024` from the same prompt; the table reports the
generation speed printed by `ds4`. Runs of different variants were
interleaved.

| Build and settings | Runs (tokens/s) | Median |
| --- | --- | ---: |
| upstream `main` (`e87db23`), resident: the model does not fit and spills to host memory | 2.23 | 2.23 |
| this branch, `--ssd-streaming`, `DS4_QWEN4_NO_VISION=1 DS4_CUDA_END_STREAM_SYNC=1` | 61.50 61.94 62.89 57.49¹ 62.52 62.48 62.61 62.54 62.89 | 62.52 |
| same, `DS4_QWEN4_ZC=0` (host decode path) | 63.29 60.24 64.41 63.40 61.13 61.25 60.58 60.14 60.51 | 61.13 |
| same as the first row of this branch, vision encoder loaded | 58.35 58.65 58.87 | 58.65 |
| `--ssd-streaming` only, no environment variables | 57.69 58.91 57.90 | 57.90 |

¹ First run of its series.

All the rows of this branch produced the same 1000 tokens as upstream `main`.
Zero-copy decode is about 2% faster than the host path in the median and
varies less; the vision encoder costs about 6%, because its 0.84 GiB of
VRAM would otherwise hold about 500 more experts.

Checks run on this branch: `make cuda-regression` passes, and a 64-token
generation is identical to upstream `main` with zero-copy on, with
`DS4_QWEN4_ZC=0`, and with the vision encoder loaded. With
`DS4_QWEN4_NO_VISION=1`, `/read` of an image fails with
`vision encoder is not loaded`; without it the image is read.

`ds4-bench` on the same machine, `--prompt-file speed-bench/promessi_sposi.txt
--ctx-start 2048 --ctx-max 14336 --step-incr 4096 --gen-tokens 128
--prefill-chunk 1024`; this branch with the environment variables of the
first row above, upstream `main` resident:

| Frontier | Prefill t/s: this branch / `DS4_QWEN4_ZC=0` / upstream | Generation t/s: this branch / `DS4_QWEN4_ZC=0` / upstream |
| ---: | ---: | ---: |
| 2048 | 670 / 683 / 110 | 64.3 / 63.8 / 2.23 |
| 6144 | 1307 / 1418 / 110 | 64.2 / 62.4 / 2.23 |
| 10240 | 1552 / 1641 / 111 | 70.6 / 61.2 / 2.23 |
| 14336 | 1576 / 1642 / 112 | 71.5 / 61.3 / 2.24 |

With `--dump-frontier-logits-dir`, the full logits (248,320 values) at every
frontier are bit-identical to upstream `main`, with zero-copy on and off.
`make cpu` still builds without warnings.

### Long prompts: `DS4_QWEN4_PREFILL_BOOST`

Same machine, `DS4_QWEN4_NO_VISION=1 DS4_QWEN4_ZC=1 DS4_CUDA_END_STREAM_SYNC=1
--ssd-streaming --prefill-chunk 1024`, one run per side, idle disk. The prompt
is the first 112,000 characters of `speed-bench/promessi_sposi.txt`
(32,667 tokens), `--ctx 40960 --nothink --temp 0 -n 300`:

| | Prefill t/s | Generation t/s | Experts cached |
| --- | ---: | ---: | ---: |
| without the variable | 883 | 52.1 | 3915 |
| `--prefill-chunk 4096`, without the variable | 1490 | 45.7 | 2924 |
| `DS4_QWEN4_PREFILL_BOOST=4096` | 1830 | 52.6 | 2924, then 3814 |

With a short prompt the boost does not engage: 54.7 t/s without the variable,
54.6 with it, same 1000 tokens. `ds4-server`, a 16K request and then a 32K
request from the same text, temperature 0, 200 tokens each (the second one
shrinks a full, warm cache):

| | 16K request | 32K request |
| --- | ---: | ---: |
| without the variable | 23.6 s | 34.5 s |
| `--prefill-chunk 4096`, without the variable | 13.3 s | 18.2 s |
| `DS4_QWEN4_PREFILL_BOOST=4096` | 14.4 s | 18.5 s |

The boosted output is identical to the unpatched build at
`--prefill-chunk 4096` (the 32K CLI run, and both server requests). The
unpatched build itself can change text between chunk sizes (1024 and 2048
differ here), because a different batch rounds differently. `make
cuda-regression` and `make cpu` pass; `ds4_test --server`, `--long-context`
(boost engaged) and `--tool-call-quality` pass with and without the
variable, run with `DS4_TEST_SSD_STREAMING=1`. Not run: `--logprob-vectors`
(the vectors cover DeepSeek V4 Flash and GLM, not Qwen4) and a `ds4-bench`
sweep with the variable set (`ds4-bench` prefills through the same session
path, so the boost engages when a step is longer than `--prefill-chunk`).

### `--mtp`

CLI, the command of the first table, 1000 tokens, two runs per side
alternated: 56.9 and 57.2 t/s without `--mtp`, 82.5 and 80.7 with it, same
text byte for byte. `--mtp-draft 2` gives no further gain.

### Missing experts copied first

Same machine and command as the first table, `DS4_QWEN4_ZC_FETCH=0`
(before) against the default (after). Order fixed in advance: after,
before, before, after.

| | Before t/s | After t/s |
|---|---|---|
| CLI, 1000 tokens | 56.30 / 56.34 | 62.48 / 64.65 (+12.9%) |
| CLI, 1000 tokens, `--mtp` | 81.02 | 80.84 |
| `ds4-bench` sweep above, generation at 2048 / 6144 / 10240 / 14336 | 68.1 / 70.3 / 75.0 / 73.6 | 69.5 / 69.2 / 73.3 / 73.7 |

The text is identical in every run and the frontier logits are
bit-identical; `make cuda-regression` and `ds4_test --server`,
`--long-context`, `--tool-call-quality` pass. The gain depends on how many
experts miss the cache: about 9% of them in the CLI run, fewer in the
`ds4-bench` sweep, whose differences are within noise. With `--mtp` the
verification steps use the host path, so the copy does not apply.

### Smaller GPUs and a cold page cache (simulated)

CLI, 1000 tokens, same command. Smaller cards are simulated by reserving
VRAM with `DS4_QWEN4_CUDA_RESERVE_GB`, so the expert cache gets what a
12 GB or 8 GB card would leave. This keeps the PCIe 4.0 x16 link and the
compute of the RTX 4080 SUPER: real smaller cards often have a x8 link and
fewer SMs, so expect lower numbers there.

| | Experts cached | Before t/s | After t/s |
|---|---|---|---|
| 16 GB (real) | 4057, 91% hits | 56.9 | 65.2 |
| ~12 GB (`DS4_QWEN4_CUDA_RESERVE_GB=4.75`) | 1630, 74% hits | 34.3 / 34.4 | 45.1 / 45.2 |
| ~8 GB (`DS4_QWEN4_CUDA_RESERVE_GB=8.75`) | 0, host path | 24.6 / 24.5 | 25.5 / 24.4 |

With no room for a cache the host path serves every expert by DMA, and
the copy does not apply. Cold page cache, after dropping the GGUF with
`posix_fadvise`: a whole run takes 26.7 s cold and 21.3 s warm before,
23.3 s and 19.1 s after; generation is 53.8 and 56.9 t/s before, 60.5 and
65.2 after. Every run produced the same text. Less system RAM was not
tested.

### Comparison with llama.cpp

llama.cpp `e922afc` on the same machine and GGUF, with `--n-cpu-moe 18` at
32K context (lower values overflow the VRAM), two runs per side:

| | this branch | llama.cpp |
| --- | ---: | ---: |
| generation, 1000 tokens, ctx 32K | 56.9 / 57.2 | 54.9 / 54.8 (`llama-server`) |
| with MTP | 82.5 / 80.7, same text | 78.2 / 79.2, text changes |
| prefill, 32,667-token real text | 912 / 896 | 1067 / 1090 (`llama-completion`) |
| same, `DS4_QWEN4_PREFILL_BOOST=4096` | 1830 | |

Generation is a tie. With `--prefill-chunk 1024` alone llama.cpp reads a long
prompt 17-20% faster; with the boost this branch reads it about 1.7 times
faster.

## Options

| Variable | Default | Effect |
| --- | --- | --- |
| `DS4_QWEN4_NO_VISION=1` | off | do not load the vision encoder (more expert cache) |
| `DS4_QWEN4_ZC=0` | on | use the host decode path instead of zero-copy |
| `DS4_QWEN4_ZC_PROMOTE=N` | 48 | experts promoted per token in zero-copy decode |
| `DS4_QWEN4_ZC_LATE=0` | on | promote at the start of the next token instead of after the last layer |
| `DS4_QWEN4_CACHE_POLICY=lru` | sampled LFU | plain LRU eviction |
| `DS4_QWEN4_REGISTER=0` | on | do not page-lock the model; misses use staging buffers |
| `DS4_QWEN4_COPY_THREADS=N` | 4 | threads filling the staging buffers |
| `DS4_QWEN4_POLL=0` | on | read the router selection with a stream synchronization |
| `DS4_QWEN4_CUDA_CACHE_GB=X` | auto | cap the expert cache |
| `DS4_QWEN4_CUDA_RESERVE_GB=X` | 0.75 | VRAM kept outside the cache |
| `DS4_QWEN4_STREAM_STATS=1` | off | print hit rate and timing every 4000 calls |
| `DS4_QWEN4_PREFILL_BOOST=N` | off | prefill long prompts in N-token chunks using VRAM lent by the expert cache (CUDA virtual memory) |
| `DS4_QWEN4_ZC_FETCH=0` | on | read missing experts over PCIe inside the expert kernels instead of copying them first |

`DS4_CUDA_END_STREAM_SYNC=1` is an upstream option, used in the
measurements above.

## Limits

- Single CUDA GPU only; ROCm and multi-GPU streaming are not supported.
- Tested on one machine (above), under WSL2, with the Q4_K GGUF only. The
  BF16 GGUF and native Linux are untested. Smaller GPUs are only simulated
  (above). Less system RAM than the routed experts (about 17 GiB for Q4_K)
  is untested: misses would then be read from the SSD and speed will drop.
- `--mtp` is measured with the CLI only (above); the server with `--mtp` is untested.
- With `DS4_QWEN4_PREFILL_BOOST`, shrinking a full cache drops its tail slots
  regardless of how often they are used, so some hot experts are reloaded.
- Speed depends on how much of the routed experts fit in VRAM and on PCIe
  bandwidth.
- The CUDA expert cache ignores `--ssd-streaming-cache-experts` and the other
  cache-size flags: it takes the free VRAM minus the reserve. Cap it with
  `DS4_QWEN4_CUDA_CACHE_GB`.

## Related work

- Upstream CUDA already page-locks the model mapping with `cudaHostRegister`
  (mapped, read-only), and its kernels read weights that are not in VRAM over
  PCIe. The zero-copy reads here use the same mechanism.
- Upstream PR #1403 (opened before this work) caches Qwen4 decode weights and
  routed experts in VRAM behind `--cuda-qwen4-cache`, measured on an 8 GiB card.
  It already plans hits and misses on the GPU without a host round trip, with
  round-robin replacement, and a kernel copies misses from the registered host
  mapping into cache slots. Here the resolving kernel also copies misses, but
  into a staging area; cache slots are refilled once per token by promoting
  the most used experts.
- Upstream PR #1064 (DeepSeek V4, closed) copied streamed experts to the GPU by
  DMA from host memory registered with `cudaHostRegister`, as the expert copies
  here do (host decode path, per-token promotion, prefill).
- Upstream PR #1180 (DeepSeek V4.1, SSD streaming) keeps an expert-to-slot
  table on the GPU and resolves the router's choice with a kernel, skipping the
  per-layer host round trip, as the zero-copy decode path here does for Qwen4.
- [neutronstar](https://github.com/giannisanni/neutronstar) streams GLM and
  DeepSeek experts on a 16 GB CUDA card with LFU caching and prefetch.
