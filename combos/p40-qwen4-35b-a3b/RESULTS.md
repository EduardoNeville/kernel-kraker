# RESULTS - p40-qwen4-35b-a3b

protocol: docs/PROTOCOL.md
card fingerprint, newest raw run (20261212T150919Z): {"arch": "x86_64", "arm": "baseline", "bin_path": "/home/eduardoneville/pkgs/src/llama.cpp-p40/build/bin", "clocks_mem": 405, "clocks_sm": 544, "combo": "p40-qwen4-35b-a3b", "compute_mode": "Default", "cpu": "Intel(R) Xeon(R) CPU E5-2690 0 @ 2.90GHz", "driver": "550.163.01", "engine": "llama.cpp", "engine_commit": "810c9b821", "gpu": "Tesla P40", "host": "phalanx", "hot": false, "kernel": "6.12.118+deb13-amd64", "kind": "fingerprint", "lib_sha": "9b8bf67100e7db5c621e2950e1548ad5b10b1e10f05d3f7d0abc113456df5227", "model": "/home/eduardoneville/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", "model_bytes": 27864673920, "model_sha": "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1,71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f,92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f", "persistence": "Disabled", "power_draw_w": 9.47, "power_limit_w": 250.0, "temp_c": 25, "ts": "20261212T150919Z", "utc": "2026-12-12T15:12:45Z", "vram_mib": 23040, "when": "start"}
generated from results/raw/ only - do not edit by hand

## p40-qwen4-35b-a3b
8 run(s) from results/raw/p40-qwen4-35b-a3b-20261212T150201Z.jsonl, results/raw/p40-qwen4-35b-a3b-20261212T150526Z.jsonl, results/raw/p40-qwen4-35b-a3b-20261212T150919Z.jsonl

arm       depth  median tps_tg  min    max    n  hot
--------  -----  -------------  -----  -----  -  ---
baseline  0      28.32          26.50  30.14  2  -

efficiency vs roofline (depth 0 decode, matrix.yaml roofline_tps=81.10)
arm       median tps_tg  roofline tps  % of roofline  verdict
--------  -------------  ------------  -------------  ---------------------------------
baseline  28.32          81.10         34.9%          structural: config before kernels
WARN arm baseline has 2 sample(s) (<3): PROTOCOL §3 requires >=3 interleaved reps before any claim under 5%
WARN one arm only (baseline): absolute numbers, no A/B ratio
