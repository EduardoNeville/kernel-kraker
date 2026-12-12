# 07 — GPU-optimization loop on rented hardware (Runpod primary)

Date of research: 2026-12-12. All prices below are on-demand list or cheapest-live-listing as read on
2026-12-12 (sources dated 2026-12-03…2026-12-12). Everything marked **[inference]** is my reasoning, not a
source statement. Section "Unverified / needs a test" lists what must be measured before it goes into the
harness.

---

## 1. Prices

### 1.1 Runpod (list price, 2026-12-03, [runpod.io/pricing](https://www.runpod.io/pricing))

Runpod publishes two tiers: **Secure Cloud** (Runpod-owned DCs) and **Community Cloud** (third-party hosts).
Prices are per GPU-hour, billed per second. Both numbers below come from the pricing page's own
`schema.org` offer blocks (`lowPrice` = Community, `highPrice` = Secure).

| Card | Community $/h | Secure $/h | VRAM |
|---|---|---|---|
| RTX A5000 | 0.16 | 0.27 | 24 |
| RTX 3090 | 0.22 | 0.50 | 24 |
| RTX A6000 | 0.33 | 0.69 | 48 |
| RTX 4090 | 0.34 | 0.89 | 24 |
| A40 | 0.35 | 0.59 | 48 |
| L4 | 0.44 | 0.69 | 24 |
| Pro 6000 MIG 24GB | 0.50 | 0.69 | 24 (1g slice) |
| RTX 5090 | 0.69 | 1.39 | 32 |
| L40 | 0.69 | 0.82 | 48 |
| RTX 6000 Ada | 0.74 | 1.09 | 48 |
| L40S | 0.79 | 1.09 | 48 |
| Pro 6000 MIG 48GB | 1.00 | 1.39 | 48 (2g slice) |
| A100 PCIe | 1.19 | 2.09 | 80 |
| A100 SXM | 1.39 | 2.19 | 80 |
| RTX Pro 6000 | 1.69 | 2.69 | 96 |
| H100 PCIe | 1.99 | 2.89 | 80 |
| H100 NVL | 2.59 | 3.19 | 94 |
| H100 SXM | 2.69 | 4.39 | 80 |
| H200 | 3.59 | 5.29 | 141 |
| B200 | 5.98 | 8.99 | 180 |
| B300 | 6.94 | 9.29 | 288 |

**Cards absent from that list: P40, P100, V100, T4, 3060, 4060 Ti, A4000, A10G, MI300X.** For our own
P40/P100 baseline that matters: the two cards the whole P40/P100 fork targets are no longer on Runpod's
public price sheet, so the legacy-card lane has to come from Vast.ai hosts ([inference] — the catalogue API
in §2.5 is the only trustworthy check; see "Unverified").

### 1.2 Vast.ai (marketplace; cheapest live listing, 2026-12-12, [computeprices.com/providers/vast](https://computeprices.com/providers/vast))

Vast has no list prices — hosts set them. The table is the cheapest on-demand listing per model plus the
number of configurations.

| Card | Vast cheapest $/h | | Card | Vast cheapest $/h |
|---|---|---|---|---|
| RTX 3060 | 0.05 | | RTX A5000 | 0.51 |
| RTX 4060 Ti | 0.08 | | A100 PCIe 40GB | 0.33 |
| RTX A4000 | 0.09 | | A100 PCIe 80GB | 0.80 |
| Tesla P40 | 0.11 | | A100 SXM 40GB | 0.43 |
| Tesla V100 | 0.12 | | A100 SXM 80GB | 0.96 |
| Tesla T4 | 0.13 | | H100 SXM | 1.60 |
| RTX 3090 | 0.16 | | H100 PCIe | 2.53 |
| L4 | 0.21 | | H200 SXM | 3.76 |
| A10 | 0.24 | | B200 | 6.65 |
| RTX 4090 | 0.31 | | HGX B300 | 10.00 |
| RTX A6000 | 0.40 | | RTX 5090 | 0.44 |
| L40S | 0.60 | | RTX PRO 6000 | 1.10 |

P100: two secondary aggregators put it at **$0.07–0.12/h** ([flopper.io](https://flopper.io/pricing/nvidia-p100),
[lowcostgpu.com](https://lowcostgpu.com/gpu/tesla-p100)) — no primary provider page confirmed. MI300X:
**$1.85 (Vultr spot) / $2.39–3.02 (on-demand median)** per
[computeprices Vultr](https://computeprices.com/providers/vultr/gpus/mi300x) and
[gloom.sh](https://gloom.sh/gpu-prices/mi300x).

### 1.3 Alternatives (spot-checked 2026-12-12)

* **Lambda** ([gpurentalprices.com/providers/lambda](https://gpurentalprices.com/providers/lambda)): V100
  16GB $0.79 (8-GPU node only), A10 $1.29, A6000 $1.09, A100 40GB $1.99, A100 80GB $3.19, H100 PCIe $3.79,
  H100 SXM $4.89, B200 $7.69. No spot; per-minute billing; **data in/out free**; storage not published.
* **Nebius** ([gpurentalprices.com/providers/nebius](https://gpurentalprices.com/providers/nebius)): L40S
  $1.35, RTX PRO 6000 $1.80, H100 $4.50, H200 $5.40, B200 $8.50, B300 $9.50. Per-second billing, spot tier
  exists, block storage **$0.0530/GiB/mo**, egress free for VM traffic, $0.015/GiB for object storage.
* **Modal / Hyperstack / Paperspace**: not verified this pass (see "Missing evidence"). Paperspace is the
  one that historically carried P5000/P6000/V100 cheaply; treat as an open lead, not a price.

### 1.4 Storage and egress

| Provider | Storage | Egress |
|---|---|---|
| Runpod container/volume disk | $0.10/GB/mo running, **$0.20/GB/mo stopped** | **"no fees for data transfer"** ([billing docs](https://docs.runpod.io/accounts-billing/billing.md)) |
| Runpod network volume | $0.07/GB/mo <1TB, $0.05/GB/mo >1TB; HP tier $0.14/GB/mo | same |
| Runpod global volume | first 100GB free, then $0.09/GB/mo + per-request charges | same |
| Vast | $/GB/**hour**, set per host; charged every second the instance exists, incl. stopped | $/**TB**, "every byte sent or received", per host ([Vast billing](https://docs.vast.ai/guides/reference/billing)) |
| Lambda | not published | free |
| Nebius | $0.053/GiB/mo | free (VM), $0.015/GiB (object) |

Two traps here. **(a)** A *stopped* Runpod pod with a volume disk bills storage at **double** the running
rate ($0.20 vs $0.10/GB/mo) — stopping to save GPU money costs more in disk. **(b)** On Vast, storage and
bandwidth are per-host line items; a cheap $0.05/h 3060 can carry $0.20/GB/mo storage and non-trivial
$/TB egress, and stopping the instance does **not** stop storage billing. **[inference]** For our workload
(a 10–20 GB quantized model plus a few GB of build artefacts) the storage line is $1–3/month per volume,
i.e. noise next to GPU time — but it is *not* noise if we forget a volume for a month across ten cards.

---

## 2. Runpod API for automation

### 2.1 REST v2 is the only live surface

REST **v1 is retired** (announced retirement 2026-11-15) and the **GraphQL API is being withdrawn**
(community reports "going away in January" 2027, [dstack#4400](https://github.com/dstackai/dstack/issues/4400)).
Base URL `https://api.runpod.io/v2`, `Authorization: Bearer $RUNPOD_API_KEY`, JSON, `RateLimit` headers,
`429` with `Retry-After`; full OpenAPI at `GET /v2/openapi.json` ([API v2 overview](https://docs.runpod.io/api-reference-v2/overview)).
Write automation against v2 only.

### 2.2 Lifecycle endpoints (verified paths)

| Purpose | Call |
|---|---|
| list / create pod | `GET /v2/pods`, `POST /v2/pods` → 201 |
| get / update / terminate | `GET /v2/pods/{id}`, `PATCH /v2/pods/{id}`, `DELETE` (or `terminate` action) |
| start / stop / restart | `POST /v2/pods/{id}/action` with `{"action":"start"\|"stop"\|"restart"\|"terminate"}` |
| logs | `GET /v2/pods/{id}/logs` (SSE, `source` query param, `Last-Event-ID` resume) |
| run one command, no SSH | `POST /v2/pods/{id}/exec`-style op ("Run a command in a pod") |
| queue for out-of-stock GPU | `POST /v2/pods` with `queue{}` → 202 + `Location: /v2/queued-pods/{id}` |
| GPU catalogue + stock | `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` |
| DC catalogue + stock | `GET /v2/catalog/datacenters?regions=EUROPE&include=GPU_AVAILABILITY` |
| network volume | `POST /v2/network-volumes` `{name,size,dataCenter}` |
| registry credential | `POST /v2/registries` (also ECR delegations under `/v2/registries/delegations`) |
| templates | `POST /v2/templates`, `GET /v2/catalog/templates` |

### 2.3 Create-pod body: the fields that matter to us

```json
{"name":"kk-p40-<hash>","image":"ghcr.io/me/kk-cuda:sm61-<gitsha>",
 "gpu":{"id":"NVIDIA GeForce RTX 4090","count":1,"minRamPerGpu":32,
        "minVcpuCountPerGpu":8,"allowedCudaVersions":["12.8"]},
 "cloud":"COMMUNITY","dataCenterIds":["US-KS-2"],
 "disk":40,"args":"/opt/kk/run.sh","env":{"KK_CARD":"4090"},
 "mounts":{"network":[{"volumeId":"vol_x","path":"/kk"}]},
 "stopAt":"2026-12-12T22:00:00Z","restarts":{"policy":"NEVER"}}
```

Verified semantics from [create-a-pod](https://docs.runpod.io/api-reference-v2/pods/create-a-pod.md):

* `gpu.id` is the catalogue string (`"NVIDIA GeForce RTX 4090"`), not a slug. Exactly one of `gpu`/`cpu`.
* `args` is the container command as one string — this is the startup-script hook. It also accepts
  `{"entrypoint":[...],"cmd":[...]}`. Custom docker images are plain `image:` refs; `registry:` takes a
  credential **ID** from `/v2/registries` (ECR is delegated instead, no ID).
* `gpu.allowedCudaVersions` / `minCudaVersion` pin the **host** driver CUDA. Exact matching: a version no
  host reports yields a capacity error, not a fallback. This is the single best reproducibility lever the
  API gives us.
* `stopAt` (RFC3339) auto-stops; `restarts.policy` = `ALWAYS|ON_FAILURE|NEVER` — set `NEVER` for benchmark
  pods so a crashed kernel doesn't silently restart and re-bill.
* `mounts.persistent` (volume disk) is **mutually exclusive** with `network`/`global`. Up to 4 network
  volumes, must be in the pod's DC.
* **Availability is not a reservation.** The documented pattern is read-then-create: narrow the catalogue,
  then call create once per candidate until one returns 201. `422` = fix request (never retry), `400` =
  capacity *or* rule violation (move to next candidate), `402` = no balance (stop), `409` = account limit,
  `413` = body >102400 bytes (including template expansion).
* Provisioning is async: `PROVISIONING → STARTING → RUNNING`. Poll `getPod`; do not assume create = ready.

### 2.4 Spot bidding: Runpod has none

The pricing page FAQ states plainly: *"Does Runpod offer spot or preemptible instances? No. Runpod sells
on-demand pods, billed per second … cannot be displaced by another customer."* There is **no bid field** in
the v2 API. The nearest thing is `queue` (deploy-when-available, scheduler retries ~every 5 min, expires at
`queue.expiresAt`) and reserved/Cluster capacity via sales. Bidding exists only on Vast: `vastai change bid`,
interruptible = "you set a bid price / can be stopped by higher bids … saves 50-80%", and on eviction
"your instance is stopped (killing running processes)", no 24h cap ([Vast rental-types
FAQ](https://docs.vast.ai/guides/reference/faq/rental-types)).

**[inference]** For our loop, bidding is a bad fit *for metric runs* (eviction mid-A/B invalidates the
pair) and a fine fit for *build/quantise* jobs, which are idempotent and restartable.

### 2.5 Timeouts and quotas

* **No pod idle timeout** was found in the pod API; the only automatic stops are `stopAt` and balance-zero.
  A forgotten pod bills forever — always set `stopAt`.
* **Usage tiers** (2026-11-18): free tier = **8 concurrent GPUs**, 64 vCPU, **$80/h spend limit**; $250 tier
  = 16 GPUs/$100/h; $750 tier = 48 GPUs/$200/h. A 4-GPU pod counts as 4
  ([usage tiers](https://docs.runpod.io/accounts-billing/usage-tiers.md)).
* Exceeding a limit returns `409` with `code: GPU_CONCURRENCY_EXCEEDED` (branch on `code`, not `detail`).
* **Minimum balance to deploy = one hour** of the chosen config. Balance hitting \$0 **stops** pods with a
  network volume and **terminates** pods without one — data unrecoverable. Billing sweep runs every 5 min.
* Network volumes are **Secure Cloud only**, 200–400 MB/s typical (up to 10 GB/s peak), size can grow but
  never shrink, and one volume pins you to one DC
  ([network volumes](https://docs.runpod.io/storage/network-volumes.md)).

**[inference]** The $80/h free-tier cap is the practical ceiling on sweep parallelism: 8×4090 Community =
$2.72/h, so we are quota-bound long before spend-bound. Fan-out to 8 pods is free; fan-out to 20 needs the
$250 tier.

---

## 3. Reproducibility hazards on rentals

### 3.1 What the platform can silently change under us

1. **MIG slices sold as cards.** Runpod sells "Pro 6000 MIG 24GB / 48GB" as *instances*. A 1g.24gb slice
   has a fraction of the SMs and shares the memory controllers of the parent. A "24GB card" row in a results
   table is then not one machine. `nvidia-smi -L` must be recorded; results from a MIG slice must never be
   pooled with a full card.
2. **PCIe vs SXM.** H100 PCIe ≈ 350 W / 2.0 TB/s vs H100 SXM ≈ 700 W / 3.35 TB/s
   ([gpuleaseindex](https://gpuleaseindex.com/compare/h100-sxm-vs-pcie)); Runpod prices them differently
   ($1.99 vs $2.69 Community) but the *catalogue id* `NVIDIA H100 PCIe` vs `NVIDIA H100 SXM` is the only
   guard. Same story for A100 PCIe (250 W) vs SXM (400 W).
3. **Host sharing / noisy neighbours.** The pricing FAQ guarantees the *GPU* is dedicated, not the host.
   Multiple pods per chassis share PCIe lanes, CPU, host RAM and page cache; a "dedicated" 4090 can lose
   5–15 % to a neighbour streaming a dataset **[inference — magnitude needs measurement]**. Community hosts
   are worse and unmonitored.
4. **Thermal and power throttling.** `nvidia-smi -q -d PERFORMANCE` reports `HW Thermal Slowdown` and
   `HW Power Brake` "on Pascal+" ([nvidia-smi docs](https://docs.nvidia.com/deploy/nvidia-smi/index.html.md)).
   A passively cooled P40 in a mining frame with no chassis airflow is the canonical failure: it throttles
   from 1531 MHz boost toward ~1100 MHz and every token/s number silently drops ~25 %.
5. **Driver / CUDA drift.** Host driver changes CUDA runtime availability; a rebuilt kernel for 12.8 may not
   load on a 12.4 host. Pin with `allowedCudaVersions`, and record `cudaVersion` from the pod object
   (retained across stop/start).
6. **Same-host resumption.** A *stopped* pod "keeps its machine assignment and resumes onto the same host"
   (documented on the `cudaVersion` field). So stop/start is **not** a way to draw a new card — if a host is
   bad you must terminate and create.

### 3.2 Clock and power pinning — and the Pascal trap

* **`nvidia-smi -lgc` (locked clocks) is "Supported on Volta+. Requires root."** Confirmed in the official
  nvidia-smi reference and independently: "GPU clock locking is supported on Volta-generation GPUs and later,
  but depending on the GPU model and driver, you may receive a Not Supported message"
  ([source check](https://vast-cow.github.io/en/posts/20260728-how-to-limit-nvidia-gpu-core-and-memory-clocks/)).
  **A P40 (sm_61) and a P100 (sm_60) cannot be clock-locked this way.** Any harness that assumes `-lgc`
  works will silently run un-pinned Pascal measurements.
* **What Pascal Teslas *do* support:** `-ac/--applications-clocks=MEM,GRAPHICS` — "Supported on Maxwell-based
  GeForce and from the Kepler+ family in Tesla/Quadro/Titan devices. Requires root" — plus `-rac` to reset,
  `-pl/--power-limit`, and `-pm 1` persistence mode (Linux only, does not survive reboot). Valid pairs must
  come from `nvidia-smi -q -d SUPPORTED_CLOCKS`; an arbitrary pair is rejected.
* **Practical Pascal recipe:** `-pm 1` → `-pl <TDP>` (fix the power ceiling, which fixes the boost ceiling far
  more reliably than any clock request) → optionally `-ac <mem>,<sm>` from supported clocks → record
  `clocks_throttle_reasons`, `temperature.gpu`, `power.draw` before *and* after each metric block. If
  `clocks_throttle_reasons.active` is anything but `0x0000000000000000` during a run, the run is void.
* **ECC:** `-e` "takes effect after the next reboot and is persistent"; on Tesla parts ECC is on by default
  and costs usable VRAM plus a slice of bandwidth. It cannot be toggled inside a rented pod without a host
  reboot — so **record** ECC mode rather than trying to change it.
* **Auto Boost** can only be modified when persistence mode is enabled ("which is NOT by default") — another
  reason to set `-pm 1` at container start.

### 3.3 The minimum metadata block the harness must record

Per run, before and after the measured interval, dump and hash:

```
nvidia-smi -L                                   # MIG layout / card identity
nvidia-smi --query-gpu=name,uuid,pci.bus_id,serial,driver_version,vbios_version,\
memory.total,ecc.mode.current,persistence_mode,clocks.max.sm,clocks.sm,clocks.mem,\
power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader
nvcc --version; cat /usr/local/cuda/version.json
```

plus: pod id, `dataCenterId`, `cloud`, `gpu.id`, `cudaVersion`, image digest (not tag), git SHA of the
kernel tree, the sha256 of the built binary/`.so`, model file sha256, quant type, `n_threads`, batch/ubatch,
context length, and the harness's own version. **[inference]** Without the binary hash and the throttle-reason
field, two runs on the "same" card are not comparable and the +36 %/+45–61 % claims we already published
become unreproducible by a third party.

---

## 4. Cost model per (model, card)

### 4.1 Effort assumptions

Anchored on our own harness: `tools/p40-matvec` is ~7 s per iteration; a 27B IQ2_XS end-to-end decode run is
minutes, not seconds. Ranges below are mine **[inference]**, to be replaced by the first measured combo.

| Phase | Volume | Wall time | Note |
|---|---|---|---|
| build + env | 1× | 0.7–1.0 h | nvcc build 5–10 min + quant/tokenizer fetch |
| microbench | 300 runs × (7 s + 3 s overhead) | 0.8–1.2 h | 5–10 % of total |
| end-to-end A/B | 20 pairs × 2 arms × 4 min | 2.5–3.5 h | dominant phase |
| correctness gates | 10 × (ppl + KLD + token-agreement) | 2.0–3.0 h | pinned corpus, 2–5 min each |
| orchestration | ~8 create/stop cycles × 3 min | 0.4 h | plus queue waits |
| **happy path** | | **6.5–9 h** | |
| × iteration factor 1.5–2 | | **10–17 GPU-h** | first pass on a card; 6–9 h on repeats |

### 4.2 Total cost per (model, card)

Using mid-range 11 GPU-h (first pass) and the 2026-12-12 rates:

| Card | $/h used | GPU cost | + storage/egress ≈ | ≈ total |
|---|---|---|---|---|
| RTX 3060 12GB | 0.05 | $0.55 | 0.50 | **~$1** |
| RTX 4060 Ti 16GB | 0.08 | $0.90 | 0.50 | **~$1.5** |
| Tesla P40 24GB | 0.11 | $1.20 | 0.50 | **~$2** |
| Tesla V100 16GB | 0.12 | $1.30 | 0.50 | **~$2** |
| Tesla T4 16GB | 0.13 | $1.45 | 0.50 | **~$2** |
| RTX A4000 16GB | 0.09 | $1.00 | 0.50 | **~$1.5** |
| RTX 4090 24GB | 0.31 | $3.40 | 0.60 | **~$4** |
| RTX 5090 32GB | 0.44 | $4.85 | 0.60 | **~$5.5** |
| RTX A6000 48GB | 0.40 | $4.40 | 0.60 | **~$5** |
| L4 24GB | 0.21 | $2.30 | 0.50 | **~$3** |
| L40S 48GB | 0.79 | $8.70 | 0.70 | **~$9** |
| A100 80GB PCIe | 1.19 | $13.10 | 0.80 | **~$14** |
| H100 PCIe | 1.99 | $21.90 | 1.00 | **~$23** |
| H200 | 3.59 | $39.50 | 1.20 | **~$41** |
| B200 | 5.98 | $65.80 | 1.50 | **~$67** |
| MI300X | 2.39 | $26.30 | 1.00 | **~$27** |

Sanity check on the program's economics: step 1 of the brief ("pick the best engine for model+card") plus
step 2 ("optimise as far as it goes") across, say, 12 cards lands at **$150–250 of GPU time for the whole
matrix**, of which the four 80GB+ cards are ~80 %. That is cheaper than one day of a human's attention.

### 4.3 What actually dominates

* **Cheap cards (≤$0.50/h): cost is not the GPU.** 11 h on a 4090 is $3.40; the real cost is one engineer-day
  of iteration plus the failure modes (image doesn't build, driver mismatch, model download stalls). **[inference]**
  Optimise *wall-clock and re-run count*, not $/h. Do not spend $50 of engineering to save $2.
* **Expensive cards (≥$2/h): the end-to-end A/B phase dominates** (~3 h of 11), because it is the only phase
  that must load the full model and run long context. Levers, in order: cap context and token counts to the
  claim being made; run A/B as *interleaved pairs inside one pod session* (which also satisfies the
  same-session requirement) instead of separate pods; `stopAt` every pod; never leave a H100 idle between
  phases at $2–4/h.
* **Model reload is the hidden tax.** A 10–20 GB quant load at 200–400 MB/s network-volume throughput is
  50–100 s; from a cold container disk on a community host it can be several times that. With "cold card per
  metric run" forcing restarts, reload dominates any phase that is not batch-shaped.

### 4.4 Savings from building once and caching

* **Build once** on a CPU pod or on the cheapest GPU that matches the target arch, store the binary + `.so`
  in a network volume keyed by `(arch, CUDA version, git SHA)`. Saves 5–10 min of nvcc per fresh pod plus the
  failure retries. At 8–10 pods per combo this is **0.7–1.7 h**, i.e. **~10–15 % of the 11 h**, and much more
  on a bad day.
* **Cache weights + reference outputs** (ppl corpus, KLD logits, token-agreement lists) in the same volume.
  Recomputing the fp32 reference for a 27B model is the single most expensive gate; cache it once per
  (model, quant) and every later card reuses it. **[inference]** This is the largest real saving — it can
  remove 1–2 h of the 2–3 h gate phase per card.
* **Keep a warm image.** Bake the toolbox into the image rather than `apt install` at boot; a 3-minute
  install per pod × 8 pods is $0.5 on a P40 and $8 on an H100.
* **Dollar terms:** caching saves ~15–25 % of GPU spend ($0.3 on a P40, $5 on an H100). **Comparability
  terms:** it saves much more — identical binary hash across cards is what makes the cross-card table a
  measurement rather than a set of anecdotes.

---

## 5. Terms-of-service / legal constraints worth knowing

1. **Crypto mining.** Vast ToS §22: "If you purchase credits for use of services on or through the Website
   using a credit card, you may not engage in any cryptocurrency mining" ([vast.ai/terms](https://vast.ai/terms)).
   The clause is tied to the payment method, which is an odd construction, but the practical rule is: don't
   run mining or mining-shaped workloads on rented GPUs, and don't use a hashrate-like kernel as a "free"
   thermal-soak test. **[inference]** A power-virus microbench is fine; a stratum client is not.
2. **Model licences travel with the weights.** Publishing a per-(model, card) bundle that contains quantized
   weights means redistributing the model. That is governed by the checkpoint licence (Apache-2.0 for some
   Qwen releases, a bespoke Qwen licence with commercial conditions for others, Llama community licence for
   Llama derivatives), not by llama.cpp's MIT licence. **Check the specific checkpoint's LICENSE before
   publishing any bundle with weights in it** — and note that a quant is a derivative work in most readings.
   The safe default: publish patches, build scripts, kernel sources, benchmark harness and *hashes*, and have
   the user fetch weights themselves.
3. **Binary redistribution.** Our fork's own code can be published; the CUDA toolchain cannot. Redistributing
   `libcudart`/`cuBLAS` blobs is only permitted for the specific runtime libraries the CUDA EULA lists as
   redistributable, and only as part of an application. **[inference]** Ship a Dockerfile + build script, or a
   container image built from public layers, rather than a tarball of `.so` files; and never bundle NVIDIA
   headers/toolkit.
4. **Spot eviction is a data-loss event, not a discount.** Vast interruptible: "your instance is stopped
   (killing running processes) … save work frequently … implement checkpointing". Design every long job to be
   resumable, and never let the only copy of a result live on the instance.
5. **Account-level terms that bite automation.** Runpod credits are **non-refundable**; balance reaching \$0
   terminates pods without a network volume; Vast credits are non-refundable and Coinbase-paid credits are
   non-refundable at all. Cap exposure: prepay small, use `stopAt`, and set low-balance alerts.
6. **Export/sanctions.** Both platforms carry export-compliance clauses (Vast ToS "EXPORT COMPLIANCE"
   section). Not a practical constraint for this work; do not route through sanctioned regions.

---

## Unverified / needs a test

Everything here is a claim I could not nail to a primary source on 2026-12-12, or that only a measurement
can settle. None of it should enter the harness or a published result unmeasured.

1. **Does Runpod still rent P40 / P100 / V100 / T4 / MI300X at all?** They are absent from the 2026-12-03
   price page, but third-party trackers list "Runpod T4" and one claims "MI300X $2.39 at Runpod" — which
   contradicts Runpod's own price sheet. **Test:** `GET /v2/catalog/gpus` with a real key and grep the ids.
   Do not quote a Runpod legacy-card price until then.
2. **P100 and MI300X cheapest-live prices** come from aggregators (flopper.io, tokenwatt, gloom.sh), not from
   a provider page. Re-check at the provider.
3. **Is the container disk really wiped on pod *restart*?** The v2 schema says "Container disk in GB
   (ephemeral, wiped on restart)" while the billing doc distinguishes it from the volume disk. If true, every
   `restart` action destroys the build cache — which changes the caching design entirely. **Test:** write a
   file, `POST /v2/pods/{id}/action {"action":"restart"}`, look for the file. Same test for stop→start.
4. **Cold-start time** (`create` → `RUNNING`, image pull included) per cloud/GPU. Not documented. Drives the
   orchestration line in §4.1 and the value of keeping a pod warm vs. paying idle GPU.
5. **Whether `-ac` actually pins P40 clocks in practice**, and which `(mem,sm)` pairs the rented hosts report
   in `SUPPORTED_CLOCKS`. Host VBIOS and driver vary. **Test:** on the first rented P40, dump
   `-q -d SUPPORTED_CLOCKS`, set `-ac`, run the matvec harness 20×, confirm `clocks.sm` is flat and
   `clocks_throttle_reasons.active == 0x0`. If it is not, fall back to `-pl` and report the power ceiling.
6. **Noisy-neighbour magnitude** on Community Cloud and on Vast community hosts. Needs an A/A test: same
   binary, same card model, N different hosts, report the spread. Until then, treat any <5 % delta as noise.
7. **ECC state on rented Pascal cards** and its effect on usable VRAM (24 GB vs ~23.x GB). Record only.
8. **Vast per-host storage and bandwidth rates for the specific cards we care about** — the mechanism is
   documented, the numbers are per-offer and were not sampled this pass.
9. **Modal, Hyperstack, Paperspace pricing** for the legacy cards (P100/P40/V100). Paperspace is the most
   likely remaining source of cheap Pascal/Volta; unverified.
10. **Whether Runpod permits sustained full-power burn-in** (power-virus for thermal characterisation) on
    Community hosts. Not addressed in the docs I read; ask support before doing it, and never on a shared
    host without checking.
11. **Qwen4-35B-A3B's actual licence** and whether quantized redistribution is permitted. Blocks any bundle
    that ships weights.

---

## Sources

**Kept**
- [Runpod pricing](https://www.runpod.io/pricing) — dateModified 2026-12-03; per-GPU Secure/Community rates, storage tiers, "no spot" FAQ. Primary.
- [Runpod API v2 overview](https://docs.runpod.io/api-reference-v2/overview) — v1 retired, GraphQL withdrawing, base URL, auth, rate limits.
- [Create a pod](https://docs.runpod.io/api-reference-v2/pods/create-a-pod.md) — full request schema, error taxonomy, read-then-create pattern, CUDA pinning.
- [Trigger a pod state transition](https://docs.runpod.io/api-reference-v2/pods/trigger-a-pod-state-transition.md) — action names, valid transitions, 409 semantics.
- [Stream pod logs](https://docs.runpod.io/api-reference-v2/pods/stream-pod-logs.md) — `GET /v2/pods/{id}/logs`, SSE + `Last-Event-ID`.
- [Usage tiers](https://docs.runpod.io/accounts-billing/usage-tiers.md) — 8/16/48 GPU concurrency, $80/$100/$200 hourly caps, `409 code`.
- [Billing overview](https://docs.runpod.io/accounts-billing/billing.md) — per-second billing, no data-transfer fees, \$0-balance termination, storage rates, 1-hour minimum balance.
- [Network volumes](https://docs.runpod.io/storage/network-volumes.md) — Secure Cloud only, 200–400 MB/s, DC pinning, S3 API.
- [nvidia-smi reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html.md) — `-lgc` "Supported on Volta+", `-ac` Kepler+/Tesla, `-pm`, `-e`, throttle-reason fields.
- [Vast billing](https://docs.vast.ai/guides/reference/billing) — storage $/GB/hr, bandwidth $/TB, stopped instances still bill storage.
- [Vast rental types](https://docs.vast.ai/guides/reference/faq/rental-types) — bid model, eviction behaviour, no 24h cap.
- [Vast ToS](https://vast.ai/terms) — §22 crypto-mining restriction tied to card payments.
- [computeprices: Vast](https://computeprices.com/providers/vast) — 72 models, "prices last updated December 12, 2026".
- [gpurentalprices: Lambda](https://gpurentalprices.com/providers/lambda), [Nebius](https://gpurentalprices.com/providers/nebius) — checked 2026-12-12, with their own fee citations.
- [H100 SXM vs PCIe](https://gpuleaseindex.com/compare/h100-sxm-vs-pcie) — 700 W/3.35 TB/s vs 350 W/2.0 TB/s.

**Rejected / deprioritised**
- `vast.ai/pricing/gpu/RTX-4090` — page currently reports "no current offers", i.e. JS-gated and empty; useless as a price source.
- Runpod marketing blog posts and `aitoolradar`/`gpuinsights` listicles — stale or duplicated numbers, no dates, SEO-driven.
- `docs.runpod.io/api-reference-v2/pods/overview.md` and `/create-pod.md` (unprefixed) — 404; the `.md`-suffixed path is the real one.
- `vast.ai/pricing` root and `vast.ai/pricing/gpu/A100|P40` — 404/empty; Vast does not publish per-model pages reliably.
- Vast `docs.vast.ai/guides/interruptible-instances` — 404; rental-types FAQ is the live page.
- `tokenwatt`/`gloom.sh`/`flopper.io` MI300X and P100 numbers — kept as secondary only, flagged unverified.

## Next steps

1. **One API call closes the biggest gap:** `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` with a
   real key, dumped to JSON. That settles legacy-card availability, real Community prices, per-DC stock and
   supported CUDA versions in a single request, and it is the only price source that is both primary and
   machine-readable.
2. **Run the three cheap pod tests** (§4.3 items 3–5) on one P40 and one 4090: restart-persistence, cold-start
   time, and `-ac` effectiveness. Each is <$1 and they determine the caching design.
3. **A/A noise test** across 8 hosts of one card model to establish the smallest reportable delta.

---

*Skipped: Modal, Hyperstack and Paperspace prices (no primary page read); Runpod ToS mining clause (searched,
not found — so not claimed either way); CUDA EULA redistribution annex (not read this pass). Risk: the Pascal
clock-pinning recipe in §3.2 is documented-supported but not yet measured on a rented P40 — if `-ac` turns out
to be ignored by the host driver, the P40 numbers must be reported with power-limit pinning only.*
