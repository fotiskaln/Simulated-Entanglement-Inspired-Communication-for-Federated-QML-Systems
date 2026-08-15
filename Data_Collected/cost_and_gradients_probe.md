## Output for: !python simulation_10.py --verify_gradients --batch_size 32

[*] run=c10_r15_t50_ar1.0_dirichlet_nfull_ps_20260815_003133
[*] live params=28 (dead: [28, 29, 30, 31]) | k_active=28 | predicted execs/step=1824
2026-08-15 00:31:33.372747: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)

  rate   k   max|d_ps - d_adj|    rel.err     t_ps    t_adj  speedup
   1.0  28            3.55e-15   2.87e-16    2.547    0.232    11.0x
   0.5  14            3.55e-15   2.87e-16    1.441    0.202     7.1x
  0.25   7            3.55e-15   2.87e-16    0.681    0.195     3.5x

[*] worst-case disagreement: 3.55e-15 (PASS at 1e-9)

---

## Output for: !python simulation_10.py --cost_probe --batch_size 32

[*] run=c10_r15_t50_ar1.0_dirichlet_nfull_ps_20260815_010903
[*] live params=28 (dead: [28, 29, 30, 31]) | k_active=28 | predicted execs/step=1824
2026-08-15 01:09:03.332395: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)

  rate   k   measured   (2k+1)*B  match   s/step  exec/step vs dense
   1.0  28       1824       1824     OK    5.549              1.000x
  0.75  21       1376       1376     OK    3.959              0.754x
   0.5  14        928        928     OK    3.020              0.509x
  0.25   7        480        480     OK    1.552              0.263x
 0.125   4        288        288     OK    0.928              0.158x

[*] written to /content/drive/MyDrive/Simulated-Entanglement-Inspired-Communication-for-Federated-QML-Systems/qintern2026_results/c10_r15_t50_ar1.0_dirichlet_nfull_ps_20260815_010903/cost_probe.json