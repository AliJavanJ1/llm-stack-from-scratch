# Portfolio Benchmarks

Each benchmark script imports `apply_portfolio_style` and `save_figure` from [`plot_style.py`](plot_style.py) to emit crisp PNG plots directly into [`assets/`](../assets/) for the main [`README.md`](../README.md).

| Phase | Planned Script | Output PNG in `assets/` | Target Day |
|---|---|---|---|
| Phase 1 (Basics) | `bench_phase1_tinystories.py` | `phase1_loss_ablations.png` | Day 9 |
| Phase 2a (Kernels) | `bench_phase2_flashattn.py` | `phase2_flashattn_bench.png` | Day 17 |
| Phase 2b (Distributed) | `bench_phase2_distributed.py` | `phase2_distributed_bench.png` | Day 24 |
| Phase 3 (Scaling) | `bench_phase3_isoflops.py` | `phase3_isoflops.png` | Day 30 |
| Phase 4 (Data) | `bench_phase4_data_funnel.py` | `phase4_data_funnel.png` | Day 38 |
| Phase 5 (GRPO) | `bench_phase5_grpo_math.py` | `phase5_grpo_math.png` | Day 47 |
