# Always-On \$0/Month Live Demos (Hugging Face Spaces CPU Tier)

Both demos run on Hugging Face's free CPU tier—zero ongoing GPU hosting cost.

## Live Demo #1 — From-Scratch 17M LLM & BPE Inspector (Ship on Day 9)
- **Where:** `demos/space_phase1_llm/app.py` (~40 lines of Gradio)
- **What it does:** Loads your trained 17M TinyStories weights + your from-scratch BPE tokenizer from Hugging Face Hub, lets visitors adjust `temperature` and `top-p`, generates continuations in real time on CPU, and renders color-coded BPE token boundaries.

## Live Demo #2 — GRPO Reasoning Emergence Explorer (Ship on Day 47–50)
- **Where:** `demos/space_phase5_grpo/app.py` (~50 lines of Gradio)
- **What it does:** Loads a compact static JSON of 20–30 real MATH test problems evaluated on Days 42, 43, and 47 so hiring managers can compare **Zero-Shot vs. SFT vs. GRPO** reasoning traces side-by-side alongside your accuracy and reward curves.
