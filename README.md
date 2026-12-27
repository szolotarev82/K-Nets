# Kirchhoff Networks (`K-Nets`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25654471.svg)](https://doi.org/10.5281/zenodo.25654471)

Official PyTorch implementation and reproducible T4 GPU benchmarks for **Kirchhoff Networks (`K-Nets`)** — a circuit-theoretic deep learning framework derived from non-extensive Tsallis thermodynamics ($k = 1.5$) and Kirchhoff's conservation laws, eliminating `Softmax`, `LayerNorm`, `KV-caches`, and global backpropagation.

---

## Core Architecture (`K-Field` $\to$ `K-Tree` $\to$ `K-Flat`)

* **Grounded Group Kirchhoff Activation (`Grounded GKA`):** Replaces `Softmax` and `LayerNorm` with a scale-invariant nonlinear conductive flow divider bounded between circuit ground (`GND = 0 V`) and supply rail ($V_{\mathrm{ref}} = \gamma_N = \kappa\sqrt{N}$).
* **Hierarchical Kron Reduction (`K-Tree`)**, complexity $\mathcal{O}(T)$: Compresses long sequences into causal multiscale trees via Schur-complement coarse-graining, delivering **9.59× speedup** at $T = 8192$ in pure PyTorch without custom CUDA kernels.
* **Continuous RC-Memory Field (`K-Field`):** Stores multiscale temporal context directly across parallel node capacitances ($C_{g,i} > 0$) with $\mathcal{O}(1)$ persistent runtime memory.
* **Local Memristive Plasticity (`EqProp`, Zero `autograd`):** Trains networks strictly inside `torch.no_grad()` via two-phase local co-content shifts without `loss.backward()`.

---

## Reproducible Benchmarks (Run in One Click on T4 GPU)

1. **Long-Context Scaling (`T` up to `8192`)** — [`01_scaling_benchmark.ipynb`](notebooks/01_scaling_benchmark.ipynb)  
   * **9.59×** (`K-Tree`) and **5.80×** (`K-Field`) faster step latency than `Pre-LN Transformer` with lower peak VRAM (`2814.4 MB` vs `2971.9 MB`).  
   * [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/szolotarev82/K-Nets/blob/main/notebooks/01_scaling_benchmark.ipynb)

2. **Hierarchical Reasoning (`ListOps`, `T <= 512`)** — [`02_listops_reasoning.ipynb`](notebooks/02_listops_reasoning.ipynb)  
   * Matches `Pre-LN Transformer` accuracy (`18.50%` peak / `17.90%` final vs `19.10%` / `17.65%`) without `Softmax` or `LayerNorm` using **11.6% fewer parameters**.  
   * [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/szolotarev82/K-Nets/blob/main/notebooks/02_listops_reasoning.ipynb)

3. **Backprop-Free Learning (`Fashion-MNIST`)** — [`03_eqprop_fashion_mnist.ipynb`](notebooks/03_eqprop_fashion_mnist.ipynb)  
   * Reaches **80.73%** test accuracy strictly inside `torch.no_grad()`, while inserting `LayerNorm` breaks Jacobian symmetry (`Corollary 1`) and degrades convergence (`40.66%` vs `74.13%` at epoch 1).  
   * [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/szolotarev82/K-Nets/blob/main/notebooks/03_eqprop_fashion_mnist.ipynb)

4. **Calibration-Free `W4A4` Quantization (`WikiText-2`)** — [`04_wikitext2_int4_quantization.ipynb`](notebooks/04_wikitext2_int4_quantization.ipynb)  
   * Halves zero-calibration `W4A4` (`INT4`) degradation (**+10.0%** vs **+20.4%**) and suppresses peak-to-RMS activation outliers by **2.54×** (`6.91` vs `17.54`).  
   * [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/szolotarev82/K-Nets/blob/main/notebooks/04_wikitext2_int4_quantization.ipynb)

---

## Visual Results

<p align="center">
  <img src="assets/fig_scaling_benchmark.png" width="48%" />
  <img src="assets/fig_wikitext2_int4_quantization.png" width="48%" />
</p>
<p align="center">
  <img src="assets/fig_eqprop_layernorm_ablation.png" width="48%" />
  <img src="assets/fig_listops_accuracy.png" width="48%" />
</p>

---

## Citation

```bibtex
@article{zolotarev2026knets,
  title   = {Kirchhoff Networks: A Variational Circuit-Theoretic Foundation for Deep Learning},
  author  = {Zolotarev, Sergei},
  journal = {Zenodo Preprint (Version 3.0)},
  year    = {2026},
  doi     = {10.5281/zenodo.25654471},
  url     = {https://doi.org/10.5281/zenodo.25654471}
}
```
