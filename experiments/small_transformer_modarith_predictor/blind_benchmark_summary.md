# Phase 2 Blind Prospective PyTorch Benchmark — Ground Truth Summary

- **Total runs:** 90 across 7 hard out-of-sample blocks (`p ∈ {13, 19, 29, 37, 43}`, unseen width `d = 96`, combined OOD regimes)
- **Total wall-clock runtime:** `330.0s` (`5.50 min`, CPU 6 threads)
- **Phase distribution:** `grok`: **16**, `partial`: **54**, `memorize`: **12**, `collapse`: **8** | `best_grok`: **24**, `slingshot`: **1**
- **Artifacts:** [`blind_specs.json`](file:///Users/matthieu/.gemini/antigravity-cli/brain/52488eda-d871-4759-b6cd-a1c53d4faa29/scratch/smt_phase2/blind_specs.json) · [`blind_ground_truth.json`](file:///Users/matthieu/.gemini/antigravity-cli/brain/52488eda-d871-4759-b6cd-a1c53d4faa29/scratch/smt_phase2/blind_ground_truth.json)

## Block 1 — Unseen Prime × Coverage Phase Boundary (`StdCausalTF`, `p ∈ {13, 19, 29, 37, 43}`) (22 runs)

| `run_id` | arch | `p` | `d/H` | `norm/ffn` | `α_nom / α_u` | `bs` | `lr / wd` | phase | `T_mem` | `T_grok` | `bte / fte` | `F_diag` | `K` | `a_ph/mh` |
|---|---|---:|---|---|---:|---:|---|---|---:|---:|---|---:|---:|---|
| `b1_std_none_p13_a50` | `std_causal_tf` | 13 | 64/H4 | `none/ReLU` | 0.497/0.497 | full | 0.003/4.0 | **memorize** | 75 | — | 0.271/0.259 | 0.283 | 1 | 0.334/0.133 |
| `b1_std_none_p13_a65` | `std_causal_tf` | 13 | 64/H4 | `none/ReLU` | 0.651/0.651 | full | 0.003/4.0 | **partial** | 75 | — | 0.644/0.627 | 0.361 | 2 | 0.312/0.099 |
| `b1_std_none_p13_a80` | `std_causal_tf` | 13 | 64/H4 | `none/ReLU` | 0.799/0.799 | full | 0.003/4.0 | **partial** | 150 | — | 0.912/0.824 | 0.707 | 1 | 0.223/0.068 |
| `b1_std_none_p19_a40` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.399/0.399 | full | 0.003/4.0 | **memorize** | 150 | — | 0.069/0.069 | 0.095 | 2 | 0.302/0.135 |
| `b1_std_none_p19_a55` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.551/0.551 | full | 0.003/4.0 | **partial** | 150 | — | 0.586/0.586 | 0.354 | 2 | 0.346/0.089 |
| `b1_std_none_p19_a70` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.701/0.701 | full | 0.003/4.0 | **partial** | 100 | — | 0.935/0.926 | 0.764 | 3 | 0.316/0.060 |
| `b1_std_none_p29_a30` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.300/0.300 | full | 0.003/4.0 | **memorize** | 200 | — | 0.027/0.024 | 0.009 | 8 | 0.341/0.152 |
| `b1_std_none_p29_a45` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.449/0.449 | full | 0.003/4.0 | **partial** | 150 | — | 0.946/0.924 | 0.745 | 2 | 0.340/0.039 |
| `b1_std_none_p29_a60` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.600/0.600 | full | 0.003/4.0 | **partial** | 1000 | — | 0.917/0.917 | 0.407 | 1 | 0.306/0.141 |
| `b1_std_none_p37_a25` | `std_causal_tf` | 37 | 64/H4 | `none/ReLU` | 0.250/0.250 | full | 0.003/4.0 | **memorize** | 150 | — | 0.019/0.016 | 0.013 | 4 | 0.328/0.165 |
| `b1_std_none_p37_a38` | `std_causal_tf` | 37 | 64/H4 | `none/ReLU` | 0.380/0.380 | full | 0.003/4.0 | **memorize** | 150 | — | 0.097/0.097 | 0.289 | 2 | 0.358/0.123 |
| `b1_std_none_p37_a50` | `std_causal_tf` | 37 | 64/H4 | `none/ReLU` | 0.500/0.500 | full | 0.003/4.0 | **grok** | 200 | 500 | 1.000/0.997 | 0.943 | 1 | 0.310/0.060 |
| `b1_std_none_p43_a35` | `std_causal_tf` | 43 | 64/H4 | `none/ReLU` | 0.350/0.350 | full | 0.003/4.0 | **memorize** | 200 | — | 0.049/0.035 | 0.034 | 5 | 0.392/0.156 |
| `b1_std_none_p43_a45` | `std_causal_tf` | 43 | 64/H4 | `none/ReLU` | 0.450/0.450 | full | 0.003/4.0 | **partial** | 450 | — | 0.445/0.442 | 0.275 | 2 | 0.431/0.134 |
| `b1_std_rms_p13_a50` | `std_causal_tf` | 13 | 64/H4 | `RMSNorm/ReLU` | 0.497/0.497 | full | 0.003/1.0 | **partial** | 50 | — | 0.565/0.506 | 0.525 | 2 | 0.314/0.062 |
| `b1_std_rms_p13_a75` | `std_causal_tf` | 13 | 64/H4 | `RMSNorm/ReLU` | 0.751/0.751 | full | 0.003/1.0 | **partial** | 50 | 1300 | 1.000/0.881 | 0.896 | 2 | 0.106/0.021 |
| `b1_std_rms_p19_a40` | `std_causal_tf` | 19 | 64/H4 | `RMSNorm/ReLU` | 0.399/0.399 | full | 0.003/1.0 | **partial** | 50 | — | 0.747/0.433 | 0.531 | 2 | 0.293/0.075 |
| `b1_std_rms_p19_a60` | `std_causal_tf` | 19 | 64/H4 | `RMSNorm/ReLU` | 0.601/0.601 | full | 0.003/1.0 | **partial** | 50 | — | 0.903/0.847 | 0.668 | 2 | 0.302/0.080 |
| `b1_std_rms_p29_a30` | `std_causal_tf` | 29 | 64/H4 | `RMSNorm/ReLU` | 0.300/0.300 | full | 0.003/1.0 | **partial** | 50 | — | 0.404/0.402 | 0.569 | 2 | 0.288/0.102 |
| `b1_std_rms_p29_a50` | `std_causal_tf` | 29 | 64/H4 | `RMSNorm/ReLU` | 0.499/0.499 | full | 0.003/1.0 | **partial** | 50 | 750 | 0.983/0.905 | 0.717 | 3 | 0.323/0.052 |
| `b1_std_rms_p37_a25` | `std_causal_tf` | 37 | 64/H4 | `RMSNorm/ReLU` | 0.250/0.250 | full | 0.003/1.0 | **memorize** | 50 | — | 0.059/0.050 | 0.135 | 2 | 0.311/0.124 |
| `b1_std_rms_p37_a45` | `std_causal_tf` | 37 | 64/H4 | `RMSNorm/ReLU` | 0.450/0.450 | full | 0.003/1.0 | **partial** | 75 | 3200 | 0.959/0.946 | 0.790 | 2 | 0.318/0.095 |

## Block 2 — Unseen Prime × Coverage & FFN Variants (`Canonical SMT`, `p ∈ {13, 19, 29}`) (12 runs)

| `run_id` | arch | `p` | `d/H` | `norm/ffn` | `α_nom / α_u` | `bs` | `lr / wd` | phase | `T_mem` | `T_grok` | `bte / fte` | `F_diag` | `K` | `a_ph/mh` |
|---|---|---:|---|---|---:|---:|---|---|---:|---:|---|---:|---:|---|
| `b2_smt_p13_d26_a55` | `canonical_smt` | 13 | 26/H1 | `none/bilinear` | 0.550/0.550 | full | 0.01/0.3 | **partial** | 200 | — | 0.513/0.316 | 0.288 | 2 | 0.103/0.103 |
| `b2_smt_p13_d26_a80` | `canonical_smt` | 13 | 26/H1 | `none/bilinear` | 0.799/0.799 | full | 0.01/0.3 | **partial** | 75 | — | 0.882/0.706 | 0.533 | 2 | 0.040/0.040 |
| `b2_smt_p19_d38_a40` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.399/0.399 | full | 0.01/0.3 | **partial** | 50 | — | 0.553/0.535 | 0.520 | 2 | 0.049/0.049 |
| `b2_smt_p19_d38_a55` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.551/0.551 | full | 0.01/0.3 | **partial** | 50 | — | 0.821/0.747 | 0.595 | 2 | 0.036/0.036 |
| `b2_smt_p19_d38_a70` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.701/0.701 | full | 0.01/0.3 | **partial** | 50 | — | 0.907/0.815 | 0.594 | 2 | 0.046/0.046 |
| `b2_smt_p19_d38_a80` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.801/0.801 | full | 0.01/0.3 | **partial** | 50 | 1400 | 0.958/0.861 | 0.594 | 3 | 0.036/0.036 |
| `b2_smt_p19_d64_bilinear_a70` | `canonical_smt` | 19 | 64/H1 | `none/bilinear` | 0.701/0.701 | full | 0.01/0.3 | **partial** | 50 | — | 0.889/0.843 | 0.595 | 3 | 0.037/0.037 |
| `b2_smt_p29_d58_a40` | `canonical_smt` | 29 | 58/H1 | `none/bilinear` | 0.400/0.400 | full | 0.01/0.3 | **partial** | 50 | — | 0.719/0.632 | 0.530 | 2 | 0.064/0.064 |
| `b2_smt_p29_d58_a55` | `canonical_smt` | 29 | 58/H1 | `none/bilinear` | 0.551/0.551 | full | 0.01/0.3 | **grok** | 50 | 4600 | 0.981/0.981 | 0.774 | 3 | 0.043/0.043 |
| `b2_smt_p29_d58_a70` | `canonical_smt` | 29 | 58/H1 | `none/bilinear` | 0.700/0.700 | full | 0.01/0.3 | **partial** | 50 | 4700 | 0.952/0.921 | 0.558 | 3 | 0.027/0.027 |
| `b2_smt_p19_d38_relu_a60` | `canonical_smt` | 19 | 38/H1 | `none/ReLU` | 0.601/0.601 | full | 0.01/0.3 | **partial** | 200 | — | 0.917/0.868 | 0.688 | 3 | 0.012/0.012 |
| `b2_smt_p19_d38_silu_a60` | `canonical_smt` | 19 | 38/H1 | `none/SiLU` | 0.601/0.601 | full | 0.01/0.3 | **partial** | 800 | 3600 | 0.951/0.889 | 0.733 | 3 | 0.024/0.024 |

## Block 3 — Unseen Prime Two-Stage Collapse Cliff (`Canonical SMT` GD+WD & `StdCausalTF` AdamW / LN Slingshot) (17 runs)

| `run_id` | arch | `p` | opt | `lr` | `wd` | phase | `T_mem` | `T_grok` | `tr` | `bte / fte` | `F_diag` | `tot²` | `Wg²` | `Wr²` | flags |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `b3_smt_gd_p13_wd0p002` | `canonical_smt` | 13 | `gd_wd` | 0.3 | 0.002 | **partial** | 300 | — | 1.000 | 0.526 / 0.500 | 0.348 | 152.8 | 17.1 | 2.7 | — |
| `b3_smt_gd_p13_wd0p006` | `canonical_smt` | 13 | `gd_wd` | 0.3 | 0.006 | **partial** | 550 | — | 1.000 | 0.461 / 0.461 | 0.250 | 137.0 | 15.0 | 2.3 | — |
| `b3_smt_gd_p13_wd0p01` | `canonical_smt` | 13 | `gd_wd` | 0.3 | 0.01 | **collapse** | — | — | 0.366 | 0.026 / 0.000 | 0.020 | 113.0 | 0.0 | 18.3 | — |
| `b3_smt_gd_p13_wd0p015` | `canonical_smt` | 13 | `gd_wd` | 0.3 | 0.015 | **collapse** | — | — | 0.151 | 0.026 / 0.000 | 0.000 | 21.5 | 0.0 | 5.4 | — |
| `b3_smt_gd_p13_wd0p025` | `canonical_smt` | 13 | `gd_wd` | 0.3 | 0.025 | **collapse** | — | — | 0.075 | 0.079 / 0.079 | 0.000 | 0.0 | 0.0 | 0.0 | — |
| `b3_smt_gd_p19_wd0p001` | `canonical_smt` | 19 | `gd_wd` | 0.3 | 0.001 | **partial** | 400 | — | 1.000 | 0.401 / 0.395 | 0.420 | 281.8 | 30.5 | 6.5 | — |
| `b3_smt_gd_p19_wd0p0035` | `canonical_smt` | 19 | `gd_wd` | 0.3 | 0.0035 | **partial** | 750 | — | 1.000 | 0.481 / 0.475 | 0.376 | 207.9 | 23.0 | 3.1 | — |
| `b3_smt_gd_p19_wd0p0065` | `canonical_smt` | 19 | `gd_wd` | 0.3 | 0.0065 | **collapse** | — | — | 0.211 | 0.012 / 0.000 | 0.011 | 143.4 | 0.0 | 22.4 | — |
| `b3_smt_gd_p19_wd0p01` | `canonical_smt` | 19 | `gd_wd` | 0.3 | 0.01 | **collapse** | — | — | 0.080 | 0.019 / 0.019 | 0.000 | 0.0 | 0.0 | 0.0 | — |
| `b3_smt_gd_p19_wd0p016` | `canonical_smt` | 19 | `gd_wd` | 0.3 | 0.016 | **collapse** | — | — | 0.050 | 0.056 / 0.056 | 0.000 | 0.0 | 0.0 | 0.0 | — |
| `b3_std_none_p19_wd0p5` | `std_causal_tf` | 19 | `adamw` | 0.003 | 0.5 | **grok** | 75 | 4200 | 1.000 | 0.972 / 0.972 | 0.833 | 670.3 | 0.0 | 0.0 | BG |
| `b3_std_none_p19_wd2p0` | `std_causal_tf` | 19 | `adamw` | 0.003 | 2.0 | **grok** | 100 | 4600 | 1.000 | 0.979 / 0.951 | 0.667 | 407.8 | 0.0 | 0.0 | BG |
| `b3_std_none_p19_wd4p0` | `std_causal_tf` | 19 | `adamw` | 0.003 | 4.0 | **partial** | 150 | — | 1.000 | 0.917 / 0.910 | 0.788 | 323.6 | 0.0 | 0.0 | — |
| `b3_std_none_p19_wd8p0` | `std_causal_tf` | 19 | `adamw` | 0.003 | 8.0 | **partial** | 1200 | — | 1.000 | 0.806 / 0.792 | 0.576 | 353.4 | 0.0 | 0.0 | — |
| `b3_std_none_p19_wd15p0` | `std_causal_tf` | 19 | `adamw` | 0.003 | 15.0 | **collapse** | — | — | 0.429 | 0.417 / 0.292 | 0.428 | 131.7 | 0.0 | 0.0 | — |
| `b3_std_ln_p19_lr3e3_wd3` | `std_causal_tf` | 19 | `adamw` | 0.003 | 3.0 | **grok** | 50 | 350 | 1.000 | 0.979 / 0.951 | 0.691 | 216.7 | 0.0 | 0.0 | BG |
| `b3_std_ln_p19_lr1e3_wd3` | `std_causal_tf` | 19 | `adamw` | 0.001 | 3.0 | **partial** | 100 | — | 1.000 | 0.882 / 0.833 | 0.432 | 224.1 | 0.0 | 0.0 | — |

## Block 4 — Unseen IID With Replacement (`p = 19, 29`, Coupon-Collector Test) (8 runs)

| `run_id` | arch | `p` | `d/H` | `norm/ffn` | `α_nom / α_u` | `bs` | `lr / wd` | phase | `T_mem` | `T_grok` | `bte / fte` | `F_diag` | `K` | `a_ph/mh` |
|---|---|---:|---|---|---:|---:|---|---|---:|---:|---|---:|---:|---|
| `b4_smt_iid_p19_r060` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.601/0.446 | full | 0.01/0.3 | **partial** | 50 | — | 0.800/0.675 | 0.592 | 2 | 0.059/0.059 |
| `b4_smt_iid_p19_r100` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 1.000/0.623 | full | 0.01/0.3 | **partial** | 50 | — | 0.912/0.853 | 0.559 | 2 | 0.016/0.016 |
| `b4_smt_iid_p19_r150` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 1.501/0.770 | full | 0.01/0.3 | **partial** | 50 | 2500 | 1.000/0.916 | 0.385 | 2 | 0.039/0.039 |
| `b4_std_iid_p19_r055` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.551/0.413 | full | 0.003/4.0 | **memorize** | 100 | — | 0.189/0.151 | 0.464 | 1 | 0.338/0.090 |
| `b4_std_iid_p19_r085` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.850/0.573 | full | 0.003/4.0 | **partial** | 150 | — | 0.877/0.877 | 0.712 | 2 | 0.350/0.048 |
| `b4_std_iid_p19_r120` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 1.199/0.687 | full | 0.003/4.0 | **grok** | 150 | 300 | 1.000/1.000 | 0.979 | 1 | 0.295/0.043 |
| `b4_std_iid_p29_r050` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.499/0.384 | full | 0.003/4.0 | **memorize** | 150 | — | 0.282/0.282 | 0.081 | 4 | 0.388/0.144 |
| `b4_std_iid_p29_r080` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.800/0.554 | full | 0.003/4.0 | **grok** | 150 | 950 | 0.989/0.989 | 0.904 | 1 | 0.267/0.041 |

## Block 5 — Unseen Skewed / Structured / `Sym²` Symmetry Dissociation (`p = 19`) (12 runs)

| `run_id` | arch | `pos/H` | `α_u / α_sym` | `μ2 / μ2s` | `μ3 / μ3s` | `c_min` | `k_c/k_t` | phase | `bte / fte` | `seen / uns` | `F_diag` | `a_ph / a_mh` |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| `b5_diffarc_smt_p19` | `canonical_smt` | `rope/H1` | 0.526/1.000 | 0.605/0.000 | 0.605/0.000 | 1.00 | 0/0 | **grok** | 1.000/1.000 | — | 0.555 | 0.009/0.009 |
| `b5_diffarc_std_learned_H4_p19` | `std_causal_tf` | `learned/H4` | 0.526/1.000 | 0.605/0.000 | 0.605/0.000 | 1.00 | 0/0 | **memorize** | 0.000/0.000 | — | 0.042 | 0.132/0.091 |
| `b5_diffarc_std_nopos_H1_p19` | `std_causal_tf` | `none/H1` | 0.526/1.000 | 0.605/0.000 | 0.605/0.000 | 1.00 | 0/0 | **grok** | 1.000/1.000 | — | 0.624 | 0.070/0.070 |
| `b5_diffarc_std_nopos_H4_p19` | `std_causal_tf` | `none/H4` | 0.526/1.000 | 0.605/0.000 | 0.605/0.000 | 1.00 | 0/0 | **grok** | 1.000/1.000 | — | 0.991 | 0.272/0.027 |
| `b5_drop_2rows_smt_p19` | `canonical_smt` | `rope/H1` | 0.601/0.814 | 0.126/0.057 | 0.123/0.067 | 0.70 | 0/0 | **partial** | 0.806/0.715 | 0.745/0.632 | 0.431 | 0.073/0.073 |
| `b5_drop_2rows_std_p19` | `std_causal_tf` | `learned/H4` | 0.601/0.814 | 0.126/0.057 | 0.123/0.067 | 0.70 | 0/0 | **partial** | 0.750/0.715 | 0.736/0.658 | 0.598 | 0.325/0.055 |
| `b5_drop_2antidiags_smt_p19` | `canonical_smt` | `rope/H1` | 0.601/0.787 | 0.152/0.141 | 0.104/0.104 | 0.00 | 2/0 | **partial** | 0.667/0.646 | 0.877/0.000 | 0.385 | 0.022/0.022 |
| `b5_drop_2antidiags_std_p19` | `std_causal_tf` | `learned/H4` | 0.601/0.787 | 0.152/0.141 | 0.104/0.104 | 0.00 | 2/0 | **partial** | 0.556/0.549 | 0.745/0.000 | 0.407 | 0.342/0.085 |
| `b5_drop_2tokens_smt_p19` | `canonical_smt` | `rope/H1` | 0.601/0.742 | 0.145/0.135 | 0.148/0.135 | 0.88 | 0/2 | **partial** | 0.479/0.417 | 0.833/0.000 | 0.403 | 0.054/0.054 |
| `b5_drop_2tokens_std_p19` | `std_causal_tf` | `learned/H4` | 0.601/0.742 | 0.145/0.135 | 0.148/0.135 | 0.88 | 0/2 | **partial** | 0.458/0.438 | 0.875/0.000 | 0.281 | 0.300/0.146 |
| `b5_skew_g1_std_p19` | `std_causal_tf` | `learned/H4` | 0.601/0.817 | 0.227/0.112 | 0.137/0.056 | 0.44 | 0/0 | **partial** | 0.875/0.875 | — | 0.677 | 0.338/0.096 |
| `b5_skew_g2_std_p19` | `std_causal_tf` | `learned/H4` | 0.601/0.753 | 0.290/0.178 | 0.153/0.116 | 0.18 | 0/0 | **grok** | 1.000/1.000 | — | 0.925 | 0.312/0.052 |

## Block 6 — Unseen Label Noise (`p = 19, 29`) (8 runs)

| `run_id` | arch | `p` | `α` | `η` | phase | `tr_obs` | `tr_cln` | `n_mem` | `bte / fte` | `F_diag` | `K_eff` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| `b6_noise_std_p19_eta00` | `std_causal_tf` | 19 | 0.651 | 0.00 | **grok** | 1.000 | 1.000 | — | 0.992 / 0.960 | 0.835 | 2 |
| `b6_noise_std_p19_eta03` | `std_causal_tf` | 19 | 0.651 | 0.03 | **partial** | 1.000 | 0.970 | 1.000 | 0.817 / 0.817 | 0.687 | 2 |
| `b6_noise_std_p19_eta08` | `std_causal_tf` | 19 | 0.651 | 0.08 | **partial** | 1.000 | 0.919 | 1.000 | 0.476 / 0.429 | 0.519 | 1 |
| `b6_noise_std_p19_eta15` | `std_causal_tf` | 19 | 0.651 | 0.15 | **memorize** | 1.000 | 0.851 | 1.000 | 0.190 / 0.175 | 0.281 | 2 |
| `b6_noise_std_p19_eta25` | `std_causal_tf` | 19 | 0.651 | 0.25 | **memorize** | 1.000 | 0.749 | 1.000 | 0.079 / 0.056 | 0.067 | 4 |
| `b6_noise_smt_p19_eta05` | `canonical_smt` | 19 | 0.701 | 0.05 | **partial** | 1.000 | 0.949 | 1.000 | 0.880 / 0.843 | 0.467 | 3 |
| `b6_noise_smt_p19_eta15` | `canonical_smt` | 19 | 0.701 | 0.15 | **partial** | 1.000 | 0.850 | 1.000 | 0.546 / 0.519 | 0.332 | 3 |
| `b6_noise_std_p29_eta08` | `std_causal_tf` | 29 | 0.551 | 0.08 | **partial** | 1.000 | 0.920 | 1.000 | 0.680 / 0.677 | 0.705 | 2 |

## Block 7 — Unseen Combined OOD Regimes (IID+MiniBatch, MiniBatch×WD, Width `d=96` Timescale) (11 runs)

| `run_id` | arch | `p` | `d/H` | `norm/ffn` | `α_nom / α_u` | `bs` | `lr / wd` | phase | `T_mem` | `T_grok` | `bte / fte` | `F_diag` | `K` | `a_ph/mh` |
|---|---|---:|---|---|---:|---:|---|---|---:|---:|---|---:|---:|---|
| `b7_iid_mb_std_p19_wd1_bs64` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.850/0.573 | 64 | 0.003/1.0 | **partial** | 400 | — | 0.948/0.818 | 0.719 | 1 | 0.403/0.080 |
| `b7_iid_mb_std_p19_wd4_bs64` | `std_causal_tf` | 19 | 64/H4 | `none/ReLU` | 0.850/0.573 | 64 | 0.003/4.0 | **partial** | — | — | 0.604/0.565 | 0.564 | 1 | 0.357/0.184 |
| `b7_iid_mb_smt_p19_r100_bs32` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 1.000/0.623 | 32 | 0.01/0.3 | **partial** | 250 | 400 | 0.993/0.860 | 0.606 | 3 | 0.072/0.072 |
| `b7_iid_mb_smt_p19_r060_bs32` | `canonical_smt` | 19 | 38/H1 | `none/bilinear` | 0.601/0.446 | 32 | 0.01/0.3 | **partial** | 200 | — | 0.880/0.880 | 0.683 | 3 | 0.019/0.019 |
| `b7_mb_wd_std_p29_wd1_bsfull` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.499/0.499 | full | 0.003/1.0 | **partial** | 150 | — | 0.606/0.606 | 0.595 | 3 | 0.381/0.077 |
| `b7_mb_wd_std_p29_wd1_bs64` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.499/0.499 | 64 | 0.003/1.0 | **partial** | 2700 | — | 0.895/0.855 | 0.597 | 1 | 0.418/0.048 |
| `b7_mb_wd_std_p29_wd4_bsfull` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.499/0.499 | full | 0.003/4.0 | **grok** | 150 | 600 | 1.000/1.000 | 0.973 | 2 | 0.316/0.072 |
| `b7_mb_wd_std_p29_wd4_bs32` | `std_causal_tf` | 29 | 64/H4 | `none/ReLU` | 0.499/0.499 | 32 | 0.003/4.0 | **collapse** | — | — | 0.264/0.216 | 0.689 | 1 | 0.321/0.201 |
| `b7_w96_rms_p29_lr2e3_wd0p5` | `std_causal_tf` | 29 | 96/H4 | `RMSNorm/ReLU` | 0.551/0.551 | full | 0.002/0.5 | **grok** | 50 | 3800 | 0.992/0.979 | 0.686 | 4 | 0.212/0.054 |
| `b7_w96_rms_p29_lr4e3_wd0p5` | `std_causal_tf` | 29 | 96/H4 | `RMSNorm/ReLU` | 0.551/0.551 | full | 0.004/0.5 | **grok** | 50 | 1400 | 1.000/1.000 | 0.896 | 2 | 0.225/0.029 |
| `b7_w96_rms_p29_lr2e3_wd1p0` | `std_causal_tf` | 29 | 96/H4 | `RMSNorm/ReLU` | 0.551/0.551 | full | 0.002/1.0 | **grok** | 50 | 2100 | 1.000/0.997 | 0.814 | 3 | 0.203/0.035 |

