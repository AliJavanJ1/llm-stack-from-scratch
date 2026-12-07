# LLM Stack from Scratch

End-to-end modern language model stack built from first principles in PyTorch & Triton—covering BPE tokenization, Transformer training, FlashAttention-2 kernels, DDP/ZeRO-1 distributed training, Chinchilla scaling laws, Common Crawl data curation, and GRPO reasoning post-training.

- **Live Demo #1 (17M LLM + BPE Inspector):** `[Hugging Face Space — Deploy on Day 9]`
- **Live Demo #2 (GRPO Reasoning Explorer):** `[Hugging Face Space — Deploy on Day 47-50]`
- **Trained Weights & Model Cards:** `[Hugging Face Hub Link]`

---

## Architecture & Progress Map

| Module                                                                | Core Components                                                                                                           | Status                            |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| [`src/llm_stack/tokenizer/`](src/llm_stack/tokenizer/__init__.py)     | Byte-level BPE training, special-token handling, streaming encode/decode                                                  | `[x]` Move BPE code here on Day 1 |
| [`src/llm_stack/model/`](src/llm_stack/model/__init__.py)             | `Linear`, `Embedding`, `RMSNorm`, `SwiGLU`, `RoPE`, Causal MHA, `TransformerLM`, `AdamW`, cosine schedule, top-p decoding | `[ ]` Days 1–9                    |
| [`src/llm_stack/kernels/`](src/llm_stack/kernels/__init__.py)         | Tiled FlashAttention-2 (PyTorch reference + Triton forward/backward kernels), BF16 profiling                              | `[ ]` Days 13–17                  |
| [`src/llm_stack/distributed/`](src/llm_stack/distributed/__init__.py) | Naive DDP, Flat DDP, Overlapped/Bucketed DDP, ZeRO-1 `ShardedOptimizer`                                                   | `[ ]` Days 20–24                  |
| [`src/llm_stack/scaling/`](src/llm_stack/scaling/__init__.py)         | Chinchilla IsoFLOP extraction, power-law fitter ($N_{\text{opt}}, D_{\text{opt}}$), compute-budget extrapolator           | `[ ]` Days 29–30                  |
| [`src/llm_stack/data/`](src/llm_stack/data/__init__.py)               | Common Crawl HTML extraction, Language ID, PII masking, Gopher/NSFW/fastText filtering, Exact & MinHash/LSH dedup         | `[ ]` Days 34–38                  |
| [`src/llm_stack/posttrain/`](src/llm_stack/posttrain/__init__.py)     | Masked SFT, Expert Iteration, GRPO (`vLLM` rollouts + verifier rewards), DPO                                              | `[ ]` Days 41–48                  |

---

## Benchmark Results & Visual Proof

### 1\. Pre-Training & Architecture Ablations (TinyStories, 17M Params)

![TinyStories Loss & Ablations](assets/phase1_loss_ablations.png)

| Run Variant                                | Final Val Loss | Perplexity | Notes              |
| ------------------------------------------ | -------------- | ---------- | ------------------ |
| Baseline (Pre-Norm, RMSNorm, SwiGLU, RoPE) | `TBD`          | `TBD`      | Day 8 lean GPU run |
| Ablation 1 (No RMSNorm / Post-Norm)        | `TBD`          | `TBD`      | Day 9              |
| Ablation 2 (High LR instability)           | `TBD`          | `TBD`      | Day 9              |

---

### 2\. Systems Optimization: FlashAttention-2 & Distributed Training

![FlashAttention-2 Benchmark](assets/phase2_flashattn_bench.png)

| Attention Implementation (`seq_len = 512 .. 8192`) | Latency (ms) | Peak VRAM (MB) | Memory Scaling |
| -------------------------------------------------- | ------------ | -------------- | -------------- |
| Naive PyTorch Attention                            | `TBD`        | `TBD`          | $O(N^2)$       |
| Triton FlashAttention-2 (Tiled SRAM)               | `TBD`        | `TBD`          | $O(N)$         |

![Distributed Training Benchmark](assets/phase2_distributed_bench.png)

| Distributed Strategy (2× GPU)           | Step Time (ms) | Peak VRAM / GPU (GB) | Communication Overlap    |
| --------------------------------------- | -------------- | -------------------- | ------------------------ |
| Naive DDP                               | `TBD`          | `TBD`                | None                     |
| Bucketed + Overlapped DDP               | `TBD`          | `TBD`                | Async backward buckets   |
| Bucketed DDP + ZeRO-1 Sharded Optimizer | `TBD`          | `TBD`                | Optimizer states sharded |

---

### 3\. Compute-Optimal Scaling Laws (Chinchilla IsoFLOPs)

![Chinchilla IsoFLOPs Fit](assets/phase3_isoflops.png)

- Fitted power-law exponents: $N_{\text{opt}} \propto C^{\text{TBD}}$, $D_{\text{opt}} \propto C^{\text{TBD}}$ (target check at $10^{23}$ and $10^{24}$ FLOPs).

---

### 4\. Pre-Training Data Curation Pipeline (Common Crawl)

![Common Crawl Filtering Funnel](assets/phase4_data_funnel.png)

| Pipeline Stage                               | Docs Remaining | Survival % | Key Signal                                 |
| -------------------------------------------- | -------------- | ---------- | ------------------------------------------ |
| Raw WET/WARC HTML Extraction (`resiliparse`) | `TBD`          | 100%       | Boilerplate stripped                       |
| Language ID + PII Masking                    | `TBD`          | `TBD`      | Target language + emails/phones/IPs masked |
| Gopher Heuristics + NSFW + fastText Quality  | `TBD`          | `TBD`      | High-quality filter                        |
| Exact Line + MinHash/LSH Near-Dedup          | `TBD`          | `TBD`      | Near-duplicates pruned                     |

---

### 5\. Post-Training & Reasoning Alignment (`Qwen2.5-Math-1.5B` on MATH)

![MATH Accuracy & GRPO Curve](assets/phase5_grpo_math.png)

| Stage                                     | MATH Accuracy (%) | Mean Response Length | Notes                          |
| ----------------------------------------- | ----------------- | -------------------- | ------------------------------ |
| Zero-Shot (`r1_zero` prompt)              | `TBD`             | `TBD`                | `vLLM` baseline                |
| Supervised Fine-Tuning (SFT)              | `TBD`             | `TBD`                | Reasoning trace distillation   |
| Expert Iteration                          | `TBD`             | `TBD`                | Verified rollout bootstrapping |
| GRPO (Group Relative Policy Optimization) | `TBD`             | `TBD`                | Critic-free verifiable RL      |

---

## Engineering Gotchas & Lessons Learned

*(Log 2-line war stories here during your daily 65–72 min Feynman dump whenever you solve a tough bug.)*

### Tokenizer (BPE) Engineering Lessons
- **Fixing WSL out-of-memory crashes (`10 MB chunks` + `imap_unordered`):** At first I split files into 10 large (~210 MB) chunks and used `pool.starmap`, which held all ~1,137 chunk `Counter` objects in RAM at once and froze WSL on OpenWebText. Switching to smaller **10 MB chunks** cut TinyStories single-process peak RAM from **1.14 GiB to 109 MiB**, and switching to `pool.imap_unordered` let the main process merge and free one chunk at a time. With both changes, full OpenWebText (35k vocab) trained in **18m 24s** at ~8 GiB RAM with 0 swap.
- **Speeding up pre-tokenization (`222.9s → 46.6s`, 4.8×):** Running `%%prun` on `train_bpe` only showed the main process waiting on worker locks (`SemLock.acquire` / `epoll`), while `/usr/bin/time -v` showed CPU usage was only **158%**. Profiling `pre_tokenize` directly found **53.66M `Match.group()` calls on just a 10% chunk** (~536M for the whole file). Switching to **10 MB chunks** raised CPU usage from **158% to 726%**, and using `PAT.findall` with `Counter.update` (which counts in C) cut pre-tokenization from **222.9s to 46.6s**.
- **Speeding up BPE merges (`32.4s → 3.3s`, 9.8×):** `cProfile` showed that calling `max()` over all pair counts at every merge step ($O(P)$ per step) took most of the merge time. I replaced it with a `heapq` max-heap (using a small `__lt__` wrapper to keep tie-breaking deterministic), **lazy deletion** for outdated counts, and batching updated pair counts per merge so each changed pair is pushed at most once. That dropped the merge phase from **32.4s to 3.3s**.
- **Fixing encoding freezes and streaming memory:** Encoding froze on OpenWebText chunk 426/1137 because ordered `pool.imap` got stuck waiting on one worker caught in an $O(L^2)$ loop that only merged one pair at a time on very long repeated web tokens. Merging **all non-overlapping occurrences** of the lowest-rank pair in each pass fixed the stall. Together with `Pool(initializer=...)` (loading `BPETokenizer` once per worker) and streaming `np.uint16` directly to disk with `.tofile()`, full OpenWebText encoded in **55m 10s** (TinyStories in **1m 01s**). For memory limits, streaming `encode_iterable` chunk-by-chunk (splitting cleanly on reverse-regex boundaries) kept the 5 MB test under the **1 MB `RLIMIT_AS`** cap, while replacing `defaultdict` + unbounded `@cache` with `dict.get()` + `@lru_cache(maxsize=100_000)` prevented memory from growing forever on huge datasets like OpenWebText ($O(1)$ streaming memory).

---

## Quickstart

Install the environment and dependencies with [Pixi](https://pixi.sh/):

```bash
pixi install
```

Run the test suite:

```bash
pixi run pytest
```

*(Alternatively, without Pixi: `pip install -e ".[dev]"` then `pytest`.)*