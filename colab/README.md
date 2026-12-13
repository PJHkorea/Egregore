# Google Colab Step-by-Step Execution Tracks (15 GB T4 GPU)

This directory contains self-contained, sequential scripts (`01_` through `18_`) designed to reproduce all **Egregore + Wave-Bypass** benchmarks on a free **Google Colab T4 GPU (15 GB VRAM)** without modifying repository paths.

## Track Comparison & Recommended Entry Point

| Track | Architecture & Hijack Ratio | `MEM_FRACTION` | Peak VRAM (Long Context) | Post-480-Step CE Loss | Role & Recommendation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **[`gemma3_1b/`](./gemma3_1b)** | **5:1 Hybrid** (4/26 global layers) | `0.15` | `4.48 GB` @ 3.6K | `7.73 -> 0.91` | **Main Recommended Track** — Best balance of speed, O(1) memory, and fluent prose recovery |
| **[`gemma2_2b/`](./gemma2_2b)** | **1:1 Hybrid** (13/26 global layers) | `0.15` | `11.31 GB` @ 3.6K | `12.04 -> 1.38` | **2.6B Scale Track** — Validates dense 13-layer VJP distillation within tight 15 GB T4 margins |
| **[`tinyllama/`](./tinyllama)** | **Full-Layer** (22/22 all layers) | `0.35` | `4.29 GB` @ 1.8K (`+2.0%`) | `11.31 -> 4.62` | **Worst-Case Stress Track** — Proves strict O(1) VRAM invariance and 22-layer VJP stability |

---

## General Execution Rules (Applies to All Tracks)

1. **Select T4 GPU:** Open a new Google Colab notebook and set **Runtime > Change runtime type > T4 GPU**.
2. **Run Phase 1–4 Setup (`01_` → `16_`):** Create separate code cells and copy-paste each file in numerical order. Each script uses `sys.modules[__name__]` to share definitions cleanly across notebook cells.
3. **Restart Runtime Before Full Benchmarks (`17_` and `18_`):** Because serving profiles and VJP backpropagation require distinct XLA/PyTorch memory budgets, **restart the Colab runtime** before executing `17_` and again before executing `18_`.
