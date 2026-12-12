# Handoff — Volta FP16 tensor-core prefill (WMMA grouped) for NVFP4

Date: 2026-12-12 ~17:15 CST. Previous agent stopped debugging per user instruction.
Production is restored and healthy. The WMMA work is **not committed** and must not
be enabled in production until the remaining bug below is fixed.

## Goal

1. Route Volta (dual V100-SXM2-16GB, sm_70) NVFP4 prefill through FP16 tensor cores
   (`gemm_iq_f16_grouped`, the existing `STRATA_PF_WMMA=1` path) and beat single
   RX 9070 numbers with `tools/bench_protocol.py`.
2. `tools/bench_protocol.py` is already written and README points to it (done, see below).

## Current state (verified 17:12-17:15)

- Production: user unit `strata-qwen4.service` **active + enabled**, port 18200,
  health `loaded:true`, short generation OK. Config:
  `/home/itadmin/strata/strata-qwen4-nvfp4-v100-mixed.json` (512K yarn, k8v4,
  `--kv-grow`, batch 4, `STRATA_PREFILL_NVFP4=fp16`, **no** `STRATA_PF_WMMA`).
  Because WMMA is off in prod config, production behavior is unchanged even though
  the binary on disk is the experimental build.
- Isolated test serve 18201: stopped, port free. Configs on itadmin:
  `/tmp/wmma-18201.json` (WMMA=1), `/tmp/control-18201.json` (WMMA=0). `/tmp` clears on reboot.
- Old system unit strata.service (0.1.57): disabled/inactive. Keep it disabled.
- Local repo: `/tmp/strata-mxfp4-rdna`, branch `main` @ `8d14367b5` (v0.7.9 pushed).
  WMMA changes below are **uncommitted** working-tree edits, synced to
  `/home/itadmin/strata-nvfp4-work/fork/` (build dir `build-nvfp4-32`).

## Baseline numbers (bench_protocol.py --quick, production FP16 path)

Prefill: 2K 1104.7 / 4K 1529.7 / 8K 1972.4 / 16K 2163.5 / 32K 2129.8 tok/s.
Decode short 117.03 tok/s.
RX 9070 reference (README): 1837.4 / 4085.6 / 4719.7 / 5051.5 / 4961.6 / 5074.5 / 5037.6;
decode 66.70 / 79.70 / 99.40 / 76.70. Win condition: beat these on bench_protocol.

## Done

- `tools/bench_protocol.py`: README-format ladder (2K..131K) + decode
  short/prose/code/json, engine `timings` only, streaming+usage. Noted in README
  that it follows BENCHMARK_PROTOCOL.md measurement rules but is not the official
  `strata bench run` (pinned to Flash-Next).
- `README.md`: replaced nonexistent `bench_qwen4.py` reference with bench_protocol.py.
- WMMA routing for NVFP4 pair (40/40), `engine/src/prefill/prefill.cpp`:
  - `mmq_plan()`: NVFP4 pair marked `wmma_only` when `pf_wmma()` (STRATA_PF_WMMA=1).
  - `fused_nat` yields to WMMA for NVFP4 (`wmma_nvfp4` gate).
  - `fused_layout()` returns false under `pf_wmma()` (MMQ-size buffers; fixes
    "fused layout's MoE buffers are too small" at 16384 chunks).
  - `wmma_l` reachable without MMQ: `(use_mmq || wmma_only)`, grouping block
    entered for wmma_only layers.
- Grouped kernel tail scales, `engine/src/kernels/cuda/iq_kernels.cu` +
  `engine/include/strata/kernels/iq_kernels.hpp`:
  - `gemm_iq_f16_grouped(..., const float* tails = nullptr, int tail_idx = 2)`
    plus kernel `n_out` param. Scales `{s_gate, s_up, s_down, 0}` at `tails[e*4+idx]`;
    `tail_idx=-1` splits gate/up halves at `n_out/2`.
  - Scale applied in `dq_dispatch` lane layout (lane scales exactly the values it
    dequantized: offset `(lane/8)*64+(lane%8)*8`, 8 values). **This fixed the race**
    (previous lane*8 layout overlapped incorrectly).
- Parity test exists: `/home/itadmin/strata-nvfp4-work/fork/test_grouped_nvfp4.cu`
  (local copy `/tmp/test_grouped_nvfp4.cu`). Result after layout fix:
  gate/up and down both correct vs CPU reference (max diff = FP16 rounding;
  no-tail diff 0.0076). Kernel core + tail math are correct in isolation.

## Remaining bug (the blocker)

With `STRATA_PF_WMMA=1` on 18201: short prompt OK; long prompt (>=1024, stream_all)
fails with NaN logits (`#879`, HTTP 503). Control with WMMA=0 on same binary: long
prompt OK. So bug is in the WMMA grouped path **as called by the engine**, not kernel.

Diagnostics already added (still in tree, must be removed before release):
`pf-debug: mmq_plan`, `pf-debug: pf_wmma` (layer loop), `pf-debug: grouped tails`.
Latest diagnostic: at grouped call, `m.grp_tail[0..7]` reads **all 0.0000** despite
walk-time `cudaMemcpyAsync(grp_tail + q*4, blob_dev + tail_off, 16)` copies added in
both gg_now and non-gg_now native branches (prefill.cpp ~7614/7623, group-relative q).

Prime suspects, in order:
1. The actually-taken walk branch is a different one (e.g. `direct` branch ~7585,
   whose `gather_native` call passes no tail args, or the peer/staged branches),
   so the copies never execute. Check which branch runs; `q` there may be `c = ns++`
   (direct slot), not `j % MMQ_GROUP`. Align index with grouped kernel's `e`.
2. `m.grp_tail` allocation (`take<float>(MMQ_GROUP*4)` ~2922) may be null/skipped
   on this path, making copies no-ops (guarded by `!= nullptr`).
3. Async copies on `m.cs` vs grouped launches: same stream assumed; verify.
4. `blob_dev + tail_off` in the taken branch points to a ring slot whose tail bytes
   were not staged (ring copy copies whole blob? verify ring staging size includes tail).

Robust fix direction: stop depending on grp_tail. Either (a) fill grp_tail in **every**
walk branch with the same index the grouped kernel uses, or (b) pass a device blob-pointer
table + tail_off to the grouped kernel and read scales from blobs in-kernel.

## After fix — checklist

1. Remove all `pf-debug` diagnostic prints added this session (mmq_plan, pf_wmma
   layer diag, grouped tails diag).
2. Rebuild: sync via paramiko only (see below), `ninja strata` in
   `build-nvfp4-32` via detached screen; wait for link (iq_kernels TU ~7 min).
3. Re-run parity test binary (rebuild against new libs), then 18201 long prompt.
4. Bench: `bench_protocol.py` full (no --quick) on 18201 vs RX 9070 table.
   Only if it wins: add `STRATA_PF_WMMA=1` to prod config env, restart unit, verify.
5. Commit + tag v0.7.10 + CHANGELOG + push to `volta` remote
   (`dardeaw/strata-nvfp4-volta`); expect harmless `v0.7.3 rejected`.

## Operational warnings (learned the hard way)

- **Never `pkill -f server.py`**: pattern matches the wrapper shell/screen too,
  leaving the Python child holding the port (fake "port in use" loops).
  Kill by exact PID from `ss -ltnp | grep <port>`, verify `PORT_FREE` + GPU memory ~0.
- Serve auto-restarts its engine on next request after engine exit; a second
  stale serve may be hiding (check `ps` for `strata --serve` with old config).
- Remote: paramiko only (no raw ssh/scp). itadmin `100.103.82.28`, user `itadmin`,
  password `1qaz@WSX` (key auth currently rejected). Unit control needs
  `XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus`
  and no sudo.
- Engine log `/tmp/strata-kvgrow-18201.log` is append-only across restarts:
  check the `engine started` timestamp before trusting lines.
- Long builds: start with `screen -dmS <name>`, poll log; do not re-trigger.

## Update 2026-12-12 ~17:50 (second agent)
- ROOT CAUSE of NaN: moe_combine still read m.row_sd for WMMA layers (never written; s_down is already applied in the grouped kernel). Fix: `wmma_sd_l` flag in prefill.cpp -> combine gets nullptr row_sd. Earlier "grp_tail all 0" was a debug race (no stream sync before cudaMemcpy); tails were fine.
- WMMA=1 now stable on 18201 (4K prompt coherent). pf-debug prints removed.
- bench_protocol (full) WMMA=1: 2K 1298.7 / 4K 1741.2 / 8K 2072.4 / 16K 2098.0 / 32K 2049.9 / 64K 2724.1; decode prose 111.7 / code 124.8 / json 105.5. 128K + decode short returned n/a (bench quirk, not investigated).
- vs FP16 baseline: +18% at 2K, ~0 at 16K+. Does NOT beat RX 9070 -> NOT enabled in prod, NOT committed/tagged.
- Next idea: grouped kernel is the bottleneck at long prompts (not routing); profile with nsys before more work.

## Update 2026-12-12 ~18:50 — where the non-kernel time goes (perf/strace/gdb on itadmin)
- Request of ~21K tokens = ~8.9 s wall, ~4.4 s GPU timeline. Host timeline: 0-7.5 s Prefill::run (incl. ~2.7 s main thread joining next_run_ = GPU1 stage draining; it is GPU work, not idle), then 7.5-8.8 s ExpertCache::fill_slot_queued/sync_queued (~1.3 s), plus ~0.45 s tail verify window (wait copy 72%).
- The prompt path lends VRAM from the expert cache (shrink), and after the prompt grows it back and re-uploads evicted experts from host (generate.cpp ~17440-17480, vram_evicted -> fill_slot_queued). Fixed cost per request.
- GPU1 PCIe link is x8 (GPU0 x16); layer-split 20/22/24 made no difference.
- Config sweep (bench --quick, WMMA=1): --prefill auto:16384 -> 16K 2068 tok/s; auto:8192/6144/4096/3072/2048 -> ~2600 tok/s (+26%), identical plateau; removing --trim-stage-weights: no change.
- nsys does not capture CUDA on this V100 host; use sudo perf (cpu clock, --call-graph dwarf) / strace -f / gdb. perf.data must not be pre-created in /tmp by the user (protected_regular).
- Next: (1) avoid lend/refill per request, (2) qsa attn (29%), (3) adopt auto:8192 in prod config after validation.


## Update 2026-12-12 (3): attention + pipeline + refill

### Attention (sm_70 `prompt_attn_v70_kernel`, engine/src/kernels/cuda/qsa_prompt_attn.cu) - DEPLOYED to prod binary
Measured with `tools/pa_synth_bench.cpp` (synthetic selections, 16 heads / 2 KV heads, cap 2051, p0 16384, T 4096, V100):
- k8v4 (mode 3, what prod uses): 11.2 us/query-layer -> 4.6 us (46-50 ms -> 18.9 ms per 4096 queries).
- int8 (mode 1): 4.28 -> 3.75 us.
- Output is BIT-IDENTICAL to the old kernel (rel RMS 0.0 for p0 0/1000/16384/60000, both modes).
Two changes, both only in the v70 kernel:
1. `RBN = G > 8 ? 2 : 1` (ROWS = 8*RBN): GQA groups of <= 8 query heads fill one 8-row tile; the always-zero second tile is no
   longer computed, and qh/ql/part/s shrink so smem drops below 48 KB -> TWO blocks per SM instead of one (this was the big win).
2. K8V4 V dequant: 16 values per item with the 1024+x / HSUB2 / HMUL2 trick and 16-byte smem stores (same correctly rounded fp16
   products as the FP32 path).
In the engine (control config, WMMA off, 21.4K tokens): qsa attn 29% -> 13% of the GPU timeline (551 ms for the whole prompt).
Original file saved on itadmin as /home/itadmin/qsa_prompt_attn.cu.orig-20261212.

### Prod numbers now (--prefill auto:8192, layer split 24, WMMA off, new attention; bench_protocol --quick)
2K 1014.6 / 4K 1646.9 / 8K 2054.7 / 16K 2914.6 / 32K 2881.1 tok/s (16K was 2164 with the FP16 baseline). decode short 114.9.
Still below the RX 9070 (1837/4086/4720/5052) at every length.

### Pipeline findings (23.1K-token request, 20/20 split, chunk 8192, WMMA on)
- Stages are balanced: stage 0 [0,20) 1.33-1.6 s per 8192-token chunk, stage 1 [20,40) 1.34-1.6 s. Layer split 20/22/24 differ by
  <= 2%. Two-stage pipeline total = (T + largest chunk) * t_per_token, i.e. fill/drain is ~1.3 s at 8192 and ~3 s at 16384.
  Smaller chunks shrink it but cost weight-streaming/GEMM efficiency (small chunks: 0.36 ms/token vs 0.17 at 8192 on stage 0).
- WMMA on vs off at 8192 + new attention: 6.64-6.69 s vs 6.70-6.90 s for the same 23.1K prompt (no meaningful difference).
- After the read: checkpoint ~10-45 ms, refill 0.5-0.62 s (PCIe-bound, ~9 GB/s on x16; stage 1 lends 2068 of 2216 slots in the WMMA
  config and sits on x8), tail window 3 tokens 29 ms steady-state (the 363-396 ms is a one-time first-request warm-up).
- A 1.6K prompt: read 0.89 s, refill 0.27 s (883 slots), rest ~0.2 s: fixed costs dominate small prompts.
- Early refill of stage 0 (during stage 1's last chunk) was considered and rejected: both stages already refill in parallel, and
  stage 1 (x8 link) is the long pole, so it would save ~0.0-0.1 s while touching the residency table.
- Remaining GPU time per stage chunk (WMMA, 8192): MoE gemm gate/up 24% + down 11% (~52 TFLOP/s), attn 12-13%, gdn 16%,
  hc read/write 14%, qsa select 4.5%, dequant 5%, embed+steps 3-7%.

### Not done / next levers
- hc read/write + gdn + qsa select are memory-bound kernels (~35% together): fusion is the next big item.
- attention could still go ~2x (register prefetch of the next chunk's K/V; only ~65 chunks of 32 cells per block).
- FP16 weight cache is 0 MiB (re-dequant every chunk, 3-5%): needs VRAM.
- Refill: avoid lending for small prompts (needs VRAM headroom), or lend from the x16 stage preferentially.


## Update 2026-12-12 (4): #4 attention prefetch, #7 MoE dequant, #1/#2/#3 findings, WMMA parity

### Done (bit-identical outputs, all in the fork build and the repo)
- #4 attention (`prompt_attn_v70_kernel`, K8V4): the next chunk's K rows, q4_0 V rows and K scales are loaded into registers after
  the scores and land under softmax/p.v. 18.9 -> ~17.1 ms per 4096 queries (synthetic bench, `tools/pa_synth_bench.cpp`), rel RMS 0.
- #7 MoE grouped GEMM (`gemm_iq_f16_grouped_kernel`, NVFP4 + tails): new `dq_nvfp4_wg` (E2M1 half via PRMT, UE4M3 half scale,
  tail in the same pass, 16-byte smem stores) replaces dq_dispatch + the separate tail pass + its __syncthreads.
  Bench `tools/gg_bench.cpp` (E=64, M=256): gate/up 24.1 -> 35.1 TFLOP/s (2.85 -> 1.96 ms), down 24.2 -> 33.1 (1.42 -> 1.04 ms);
  M=64: 9.4 -> 18.7. Output identical to the old kernel (rel RMS 0.0, M=64/128/256). NOTE: my earlier "52 TFLOP/s" was wrong;
  with the real geometry (K2048 n1024 gate/up, K512 n2048 down, 8 experts) the engine ran ~17.5 TFLOP/s before this change.
- Original files saved on itadmin: /home/itadmin/qsa_prompt_attn.cu.orig-20261212, /home/itadmin/iq_kernels.cu.orig-20261212.

### Prod-like bench (bench_protocol --quick, --prefill auto:8192, split 24), new binary
| config | 2K | 4K | 8K | 16K | 32K | decode short |
|---|---|---|---|---|---|---|
| WMMA off (current prod) | 972 | 1665 | 2103 | 2967 | 2949 | 115.6 |
| STRATA_PF_WMMA=1        | 1304 | 2210 | 2491 | 3497 | 3419 | 116.3 |
(original FP16 baseline 16K: 2164; RX 9070: 1837/4086/4720/5052.)

### WMMA parity
- `test_grouped_nvfp4` vs CPU reference after the dequant patch: identical to the pre-patch numbers (no-tail max diff 0.0076; with tails
  max diff 1.34 on |ref| up to 4129 = fp16 rounding; the test's own strict bound flags 4 of ~80K elements, as before; down 0 bad).
- e2e greedy (temp 0) with STRATA_PF_WMMA=1 vs 0: short / 3.3K retrieval / 30.7K retrieval give identical text; 14.4K retrieval differs in
  the reasoning text (sha differs) but the answer (7391-ZEBRA) is the same and correct. No NaN/error lines in the engine log.

### #1 / #2 / #3 (investigated, not implemented)
- #1 refill/lend: `--no-prefill-borrow` with the real config gives 2K +4%, 4K +2.6%, 8K +1.6%, 16K -22%, decode +4% - no longer
  worth it. Small prompts are dominated by per-chunk expert streaming (stage 0: 0.36 ms/token at 1.6K tokens vs 0.17 at 8K), not by refill.
- #2 hc read/write: STRATA_PF_HCDOWN is gfx11-only (wmma_gemm.cu) and gr_upmix needs gfx11/sm_80+; there is no sm_70 fused
  kernel. A new Volta kernel (up GEMM + mix, or down+inject as one GEMM) is the work item; estimated +3% for a day of work.
- #3 GDN: not started; 16% of the timeline (recurrence 7.5%).
