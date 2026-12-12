# Changelog

## v0.7.10 — V100 prompt speed, --kv-resident, batch MTP — 2026-12-13

Source: `main` at this commit. Measured on dual Tesla V100-SXM2-16GB (sm_70) with `tools/bench_protocol.py --quick`.

### Changes since v0.7.9
- **perf(prompt)**: NVFP4 grouped experts on WMMA (`STRATA_PF_WMMA=1`) with a vectorized dequant (unrolled 8 rows),
  a faster `prompt_attn_v70_kernel` (vectorized V dequant, no second zero MMA tile for 8 query heads per KV head,
  register prefetch). Outputs are bit-identical to the old kernels in the bench harnesses (`tools/gg_bench.cpp`,
  `tools/pa_synth_bench.cpp`). Prefill 2K/4K/8K/16K/32K tok/s: 1292/2209/2492/3474/3359 -> 2265/2417/3205/3903/4396
  (with --kv-resident; 2152/2563/3636/4421/4840 with --kv-grow).
- **config**: `--prefill 6144`, `STRATA_SPLIT_SMALL_OWN=3072` + `STRATA_SPLIT_SMALL_MAX=9216` (small prompts read in the
  stages' own 3072-token buffers, nothing lent), `STRATA_SELECT_SIMT=1` (V100 block scorer, +2-3%).
- **config**: `--kv-resident 32768` replaces `--kv-grow`, `--max-context 262144`. Cold 131K/400K/520K prompts
  ran at 4128/2988/2634 tok/s with decode 109-118 tok/s; `--kv-grow` stopped at ~280K (`the K/V cannot grow to this
  prompt: no VRAM is left`) and its decode fell to ~54 tok/s at 250K.
- **config**: `STRATA_BATCH_MTP=1` with `--batch-groups 1`: slot drafters on CUDA1, 2 streams 133 -> 153 tok/s,
  4 streams unchanged (196), decode beside a 100K prompt read 36 -> 42 tok/s. `STRATA_BATCH_DECODE_SHARE=1`.
  Do not drop `--batch-groups 1`: the grouped pipeline runs no slot drafts and starves decode during a long prompt.
- **tools**: `tools/warm_after_start.sh` (systemd `ExecStartPost`): two tiny chat requests after start; the first
  2K prompt then reads at ~2150 tok/s instead of ~1530.
- **config**: `--rope-scaling yarn --rope-scale 2` removed: it only extends the trained 262144 context to 524288, and the
  context is now 262144. Production answers and speed unchanged on the bench set.
- **config**: `"reasoning_effort": "none"` in the run config: requests that name no thinking level run non-thinking (verified: 13 tokens, no reasoning; `low`/`high`/`xhigh` still think). `off` is rejected by the config parser, use `none`.
- **known**: the first short prompt after a very long one reads ~40% slower once.

## v0.7.9 — Elastic K/V (--kv-grow) on layer splits and --batch (per-device VMM) — 2026-12-12

Source: `main` at this commit. Verified on dual Tesla V100-SXM2-16GB (sm_70):
an isolated serve with `--kv-grow` (no `--kv-resident`) loads on both cards,
a 26k-token prompt grows the K/V from 16384 to 32768 cells by taking expert
cache chunks, concurrent hogs + a short request all complete, and the
reference deployment now runs `--kv-grow` in production (health
`max_context: 524288, loaded: true`). This is the Basalt-style dynamic K/V:
the expert cache keeps its slots for short contexts and gives whole chunks
to the K/V as the context grows (hot experts shuffle into colder slots;
given-up experts are recomputed from RAM), then takes them back and refills
from the profile on short requests.

### Changes since v0.7.8
- **fix(vmm)**: virtual memory is per-device. The entry points resolve once,
  but device support, granularity, chunk creation and access rights are now
  queried for the device each range belongs to (`VmmRange::device()`,
  `vmm_chunk_new_for(dev)`). Before, the first device seen was captured for
  every range: on a layer split the second stage's pools got device-0 chunks
  and access, driver calls reported success, and the first `cudaMemset`
  failed with `invalid argument` — the exact `--kv-grow` start failure on
  CUDA1. HIP gets the same per-device treatment.
- **feat(engine)**: `--kv-grow` is allowed with a layer split and `--batch`
  (was single-GPU, `--batch 0` only). The elastic K/V is split into lending
  parts, one per cache/device (CUDA0's main cache + each stage's cache):
  `kvg_ensure`/`kvg_trim` run per part under that part's device, move and
  refill only that cache's layers, and grow only the pools whose VMM range
  is on that device (`qsa_kv_elastic_pools_of`). Pool chunk arithmetic uses
  each pool's own device granularity. Batch slot sessions carve their pools
  the same way, so slot K/V grows with the same rules. Still excluded:
  `--kv-resident` streaming, `--vram-elastic`, `--peer-device`, a cache
  without its own VMM range, no profile, or experts not all in RAM.
- **config**: the reference deployment replaces `--kv-resident 20480` with
  `--kv-grow` (`STRATA_KV_GROW_INIT=16384`); freed K/V VRAM goes to expert
  slots instead of a pinned host copy.


## v0.7.8 — 512K config enables yarn rope scaling — 2026-12-12

Source: `main` at this commit. Corrects v0.7.7: the 524288-context config
now carries `--rope-scaling yarn --rope-scale 2`, verified on dual Tesla
V100-SXM2-16GB (start-up logs `rope scaling yarn, factor 2 ...`, health
`max_context: 524288, loaded: true`, generation works).

### Changes since v0.7.7
- **config**: add `--rope-scaling yarn --rope-scale 2` to the 512K default
  in `config/qwen4-nvfp4-v100.example.json` and the reference deployment.
  v0.7.7 shipped the 524288 context without scaling (positions past the
  trained 262144 were extrapolated and the engine warned at start-up);
  with yarn the full 512K window is in-distribution instead.

## v0.7.7 — Default serve config: 512K context, --batch 4, --kv k8v4 — 2026-12-12

Source: `main` at this commit. The reference deployment (dual Tesla
V100-SXM2-16GB, sm_70) now serves `--max-context 524288 --kv k8v4 --batch 4`;
health reports `max_context: 524288` and generation works on the k8v4 path.

### Changes since v0.7.6
- **config**: new `config/qwen4-nvfp4-v100.example.json` reference config for
  Qwen4-35B-A3B NVFP4 on dual V100 — 524288 context with
  `--rope-scaling yarn --rope-scale 2` (was 262144, no scaling),
  `--kv k8v4` (INT8 K + rotated Q4_0 V, 816 B/cell; was `int8`), plain
  `--batch 4` with `STRATA_BATCH_MTP=0`, `--pipeline-windows 2`,
  `STRATA_MIXED_PIECE=2048`. Batch stays 4 on purpose: the 5th concurrent
  request queues for a slot rather than widening every window.
- **notes**: 524288 is past the model's trained 262144 context, so the
  config enables `--rope-scaling yarn --rope-scale 2` (start-up logs
  `rope scaling yarn, factor 2 ... --max-context 524288 against a trained
  context of 262144`).

## v0.7.6 — Pipelined windows take the doorbell variant during a prompt loan + mixed prefill toggle — 2026-12-12

Source: `main` at this commit. Verified on dual Tesla V100-SXM2-16GB (sm_70):
a 34k-token prompt reading beside a decoding short request now completes
(64 tokens out, engine stays `loaded`) instead of dying with
`verify: layer 24 never rang (graph finished)`; the short request's
pre-existing chunk-boundary stalls (up to ~5.8 s gaps on a 34k cold read) are
unchanged and are not what this release fixes.

### Changes since v0.7.5
- **fix(engine)**: `Verifier::pl_launch` (pipelined `--pipeline-windows`
  decode) always launched the zero-doorbell (`exec_`) graph variant. When a
  prompt loan or an adaptive swap had experts out of VRAM, `capture_all` had
  recorded only the zero-doorbell variant, so the window waited on host
  doorbells nobody served and the engine died with `layer 24 never rang` as
  soon as a long prompt read beside a decoding slot. `pl_launch` now
  refreshes the residency state first and takes the doorbell (`exec_nr_`)
  variant while the stage is off-resident, recording it on demand if
  `capture_all` never did (`service()` already keyed its branch off the same
  state, so host service stays in step). This also fixes the same crash
  without `STRATA_MIXED_PIECE` — the loan path, not the toggle, was the bug.
- **feat(engine)**: `STRATA_MIXED_PIECE` (opt-in, serial path only) sizes the
  prompt-read pieces beside decoding slots on the buffer-chunk grid, with
  `STRATA_MIXED_DECODE_MIN_MS` as the decode-budget floor between pieces
  (`mixed_read_piece` / `mixed_decode_budget_ms` in `batch_read.hpp`, covered
  by `batch_read_test`). A piece is never forced below one buffer chunk —
  a smaller forced chunk desyncs the layer-split stage pipeline — and the
  residency state is refreshed at each piece boundary. Default off; unset,
  behaviour is unchanged.

## v0.7.5 — Plain batch on Volta + slot-claim fairness — 2026-12-12

Source: `main` at this commit (v0.7.4 plus the slot-claim patch below).
Verified on dual Tesla V100-SXM2-16GB (sm_70) under production load:
plain batch (no per-slot MTP drafts) serves 4-way concurrency at
ITL 18.7 ms / ~183 tok/s net vs serial `--batch-mtp`'s 32.9 ms / ~122 tok/s,
with the fair admission below keeping a short request from starving
(TTFT 1.04 s under a 4-request flood, vs 5.02 s before the fix);
`STRATA_PIPED_MTP` measured slower on this hardware (104.7 rows/s) and
stays off.

### Changes since v0.7.4
- **feat(serve)**: slot-claim fairness under `STRATA_ADMIT_FAIR=1` — the
  free-slot wait (`pick_slot` loop) now registers slot-waiters and gates
  the claim through `_slot_claim_ok` (same per-client round-robin as
  `_admit_next`: last-admitted client rotates to the back). Previously
  the claim loop ignored the rotation entirely, so under plain batching
  a flooding client re-took every freed slot and a short request waited
  out the flood (5.02 s TTFT measured). With the gate: 1.04 s, and
  4-client fairness holds (TTFT 0.19-0.61 s, uniform ITL).
- **ops(itadmin)**: production serve switched from serial `--batch-mtp`
  to plain batch (`STRATA_BATCH_MTP=0`, `--batch-groups 1`); the solo
  path keeps `--spec 4` MTP. `PIPED_MTP` needs
  `STRATA_BATCH_SELF_COMMIT=0` to engage at all (the CUDA parallel
  defaults set it to 1) — measured and rejected, documented in
  OPTIMIZATION.md.

## v0.7.4 — Volta DP4A fallback, f16 decode experiment, fair admission — 2026-12-12

Source: `main` at this commit (fork of `dardeaw/strata-mxfp4-rdna` v0.7.3 plus
the Volta decode/admission patches below). Verified on dual Tesla
V100-SXM2-16GB (sm_70): Qwen4-35B-A3B NVFP4 decode 133.6 tok/s (code 146.2 /
prose 122.0 with spec 4 + batch-mtp), vision working; TG ceiling on this
path is ~135-140 (measured three ways, see below).

### Changes since v0.7.3
- **fix(volta)**: fused NVFP4 prefill on sm_70 — the `native_kernel` body
  and helpers were wrapped in `#if __CUDA_ARCH__ >= 750`, so sm_70
  instantiated empty shells (setup passed, output uninitialized, NaN
  logits over ~400 tokens). Guards relaxed to `>= 700` for the kernel
  body, `convert`/`load_unit`, the kq_lean block and `ldsm4` (plain-load
  emulation via shuffles on sm_70), with DP4A (`__dp4a`) `mma16`/`mma32`
  replacing the sm_75+ s8 `mma.sync` (Volta has no `m8n8k16`, no `ldmatrix`).
  `setup_ww` gains `allow_ptx70` for sm_70 cubins, and `dev_info()` runs an
  independent Volta NVFP4 setup block regardless of the Q2_0 `d.ok` gate.
  NaN gone; fused DP4A prefill measures ~2009 tok/s at 3K (slower than the
  FP16 path's 2394 — PD is a tensor-core story, tracked separately).
- **feat(volta, experiment)**: HMMA.884 (`m8n8k4`) f16 tensor-core NVFP4
  gate/up + down decode kernels (`STRATA_NVFP4_F16_DEC=1`, register
  operands, quad-pair layout from `split/src/moe_mma.cuh`). Correct and
  NaN-free, but 126.0 tok/s — slower than DP4A's 133.6: decode's M per
  expert is ~1 (spec window of 5 tokens), so the 8x8 tile wastes 7/8.
  Kept env-gated for reference; production stays DP4A.
- **feat(serve)**: mbufo-style fair admission (`STRATA_ADMIT_FAIR=1`,
  adapted from gufo's `AdmissionQueue` client buckets) — per-client
  round-robin over the control-line queue (last-admitted client rotates
  to the back; `X-Client-Id` header, else source IP), with
  `STRATA_ADMIT_SHORT_FIRST` applying inside a bucket, due-decoder
  priority (a decoding continuation goes before a fresh arrival), and
  `STRATA_ADMIT_MAX_WAITING` bounding the queue (over-limit requests get
  an immediate 503 instead of unbounded waiting). Verified: a flooding
  client (4x256 tok) no longer starves a short request (TTFT 0.24 s);
  ITL stays uniform across clients.

## v0.7.3 — NVFP4 on Volta (sm_70) + Qwen4-35B-A3B NVFP4/MXFP8 converter — 2026-12-12

Release [`v0.7.3`](https://github.com/dardeaw/strata-nvfp4-volta/releases/tag/v0.7.3).
Source: `main` at this commit (fork of `dardeaw/strata-mxfp4-rdna` v0.7.2 plus
the Volta NVFP4 patches below). Verified on dual Tesla V100-SXM2-16GB
(sm_70): NVFP4 decode + fused W4A8 prefill serve Qwen4-35B-A3B NVFP4 at
code 146 / prose 122 tok/s with vision (own `strata-vision` + Qwen4 mmproj).

### Changes since v0.7.2
- **feat(engine)**: NVFP4 fused prefill on Volta — `moe_fused_iq.cu`
  `dev_info()` now admits sm_70 when `STRATA_PF_FUSED_NVFP4=1` (WW=2 setups
  for `T_NVFP4`), and `native_supported()` accepts NVFP4 there; the
  unguarded HIP-only `d_covered()` first clause is fenced for CUDA.
- **fix(engine)**: `qsa_prompt_attn.cu` CUDA build — expose the
  `WCH`/`PA_*`/`g_wmma_failed` definitions the RDNA4 WMMA block hid from
  the CUDA Q4 kernel, and guard the host-only `__builtin_trap()` out of
  `__device__` code.
- **feat(converter)**: Qwen4-35B-A3B ModelOpt checkpoints convert end to
  end — `Qwen4MoeForConditionalGeneration`/`Qwen4MoeForCausalLM` aliases
  in `conversion/__init__.py` + `qwen4exp.py` register routing, and
  `_generate_nvfp4_tensors` skips MXFP8 group-32 rows (ggml NVFP4 blocks
  are group-16) while `dequant_model` dequantizes them
  (`weight.float() * 2^(code-127)`, OCP E8M0) for Q8_0 output.
- **docs**: OPTIMIZATION handbook gains the V100 NVFP4 A/B record (spec 4
  + batch-mtp beats the RDNA sealed set; adapt is a no-op once every
  expert fits) and the vision wiring (Qwen4 mmproj + own `strata-vision`).


## v0.7.2 — Repeated-History Dedup & MAX_T=32 Source Preservation — 2026-12-11

Release [`v0.7.2`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.2).
Source: `main` at `8a2c51a43` plus this changelog commit; serve-layer dedup
running in production on RX 9070 (gfx1201, Nobara) via
`strata-qwen4-35b.service` (drop-in `zz-h23.conf`, exp-adapt-v2.json).
Engine binary unchanged (sealed `bin-p1b-base`); its MAX_T=32 patches are
now in-tree (below), so the sealed binary is reproducible from this tag.

### Changes since v0.7.1
- `bb9d33bf4` **feat(serve)**: repeated-history washing in `encode_prompt`
  (`serve/history_dedup.py`, toggle `STRATA_DEDUP_REPEATED_HISTORY=0`):
  consecutive identical tool call+result units — and verbatim two-step
  A-B-A-B cycles — collapse to the first occurrence plus a count note,
  breaking cross-turn repetition loops that sampling penalties cannot reach
  (presence penalty only counts tokens generated in the current reply).
  Signatures ignore per-call ids, argument key order, `description`
  labels, and trailing whitespace; system/developer turns and image
  messages never collapse, and a run reaching the end of the history keeps
  its last unit/cycle. Measured on the production service: a 100-repeat
  looping history drops from 5386 to 269 prompt tokens, while a legitimate
  polling history with changing results is untouched (457 = 457).
- `77b041da0` **feat(engine)**: `STRATA_WINDOW_MAX_T=32` is now a supported
  verify-window size (validation in `window_limits.hpp` / CMake, 32-wide
  kernels in `iq_kernels.cu` / `verify_kernels.cu`). These are the sealed
  production (`stable-c4-146-every8`) capability patches, preserved into
  the tree from the kvpool build checkout where they previously existed
  only as uncommitted changes.
- `d5b65af79` **test(serve)**: adversarial dedup coverage (false-positive
  guards, scale run, render-level pairing check) in
  `serve/test_history_dedup.py`.
- `8a2c51a43` **docs**: `docs/AGENT_CLIENTS.md` — configuring agent clients
  (OpenCode/DSH/generic): thinking controls, model-card sampling presets,
  repeated-history washing, and loop-safe settings; linked from README and
  `docs/AI_SETUP.md` §6.
- CI/test fixes merged since v0.7.1 (range `8fcb9c127`..`d296edf00` on main).

### Deployment note
- `main` is now the fork's default and only production branch. The former
  default `mxfp4-rdna` (v0.6.0 line, carrying the gfx11 commits) is archived
  at `archive/mxfp4-rdna-v0.6`; nothing is deleted.
- Production on the RX 9070 host runs this tag from the single
  `strata-q4lite-rdna` checkout; rollback is checkout of the previous tag
  plus a service restart. Engine binary is unchanged by this release.


## v0.7.1 — Serve Reasoning Metadata & Qwen4 Effort Remap — 2026-12-10

Release [`v0.7.1`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.1).
Source: sealed production engine (`a1f16e8f1`, `stable-c4-146-every8`) plus serve-layer changes;
running on RX 9070 (gfx1201) via `strata-qwen4-35b.service` (drop-in `zz-sealed.conf`, exp-adapt-v2.json).

### Changes since v0.7.0
- `845eb7a4c` **feat(serve)**: `/v1/models` now exposes per-model reasoning capability in two shapes —
  the rich native `reasoning` object (support/can_disable/can_select_effort/efforts/default/budget) and the
  models.dev-standard `reasoning_options` array (`[{type:"effort",values:[none,low,high,xhigh]},
  {type:"budget_tokens",min:1,max:1024}]`) — so OpenAI-compatible clients can build correct per-model
  effort menus without a provider table. Qwen4: efforts low/high/xhigh, budget 1..1024 (config
  `reasoning_budget_tokens`), default off (`reasoning_effort: none` in exp-adapt-v2.json).
- `0c8c165a8` **fix(qwen4)**: client effort word `high` now maps to template `xhigh` (`EFFORT` map),
  so TUI Low/Medium/High collapse to three distinct levels (low/high/xhigh) instead of duplicating;
  the Qwen4 template rejects `medium`/`max` anyway.

### Deployment note
- systemd unit now runs the sealed config via drop-in `/etc/systemd/system/strata-qwen4-35b.service.d/zz-sealed.conf`
  (ExecStart -> exp-adapt-v2.json); service enabled for boot persistence. The previous manual orphan
  process on :8081 was replaced by the unit.

## v0.7.0 — Qwen4-35B-A3B MXFP4 Sealed Production (stable-20261209-2) — 2026-12-10

Release [`v0.7.0`](https://github.com/dardeaw/strata-mxfp4-rdna/releases/tag/v0.7.0).
Source: `a1f16e8f1` on branch `exp/qsa-dynamic` — the sealed production build
(`stable-c4-146-every8`) running on RX 9070 (gfx1201, 16 GB), Core Ultra 7 265H.

### Sealed configuration (exp-adapt-v2.json)
- Model: Qwen4-35B-A3B-MXFP4_MOE + DFlash2 draft (`--spec 7 --spec-min-p 0.5 --draft-conf 0.5 --batch 4`)
- Adaptive expert cache: `--adapt-every 8 --adapt-decay 0.85 --adapt-swaps 256 --adapt-async 1`
- Draft skip: `STRATA_DRAFT_ADAPT_SKIP=1`, `STRATA_DRAFT_SKIP_ACC=0.35`
- Balancing: `STRATA_BALANCED_FILL=1` (baseline 96), `STRATA_BUS_DYN=1`, `STRATA_RANK_ACROSS=0`, `STRATA_COMMIT_ASYNC_BATCH=0`
- KV: `q4_0` + grow; prefill `auto:16384`; max-context 262144; VRAM reserve 1536 MiB

### Changes since v0.5.0
- `d785122df` perf(cpu): MXFP4 multi-token dot for CPU expert rows (opt-in `STRATA_MXFP4_MULTI=1`).
- `5b91a0803` WIP(hc): gfx12 spin-count barrier for the persistent HC read — not usable on gfx1201, kept as reference only.
- `86ae6a89b` perf(gpu): EXPDEC down kernel for MXFP4 (`n_ff=512`, opt-in `STRATA_EXPDEC_DOWN=1`); expdec_bench covers 39/39.
- `f6181e947` docs(expdec): MXFP4 gate/up is a float-order difference, not bit-identical.
- `2a7b75304` stable-20261209: BALANCED_FILL(96) + BUS_DYN + RANK_ACROSS=0 + COMMIT_SYNC=0; MXFP4 RDNA3 scale fix. c4 133 tok/s, c1p 94 tok/s.
- `a1f16e8f1` stable-20261209-2: DF2 per-slot adaptive skip (`STRATA_DRAFT_SKIP_ACC=0.35`). c4 135 tok/s, emit halved.

### Sealed benchmarks (fresh restart, RX 9070 gfx1201)
| scenario | tok/s (run 1 / run 2) |
|---|---|
| c4 prose | 149.97 / 139.32 |
| c4 struct | 154.69 / 155.05 |
| c1 prose | 94.39 / 94.85 |
| c1 struct | 130.23 / 129.19 |

Batch profile: avg ~4.1 rows, ~23 ms/window, cache hit 97.3–97.5%, commit ~1.8 ms, emit ~1.4–1.6 ms.

### Note on branch topology
`exp/qsa-dynamic` diverged from `main` / `mxfp4-rdna` at `ffa80d731` (2026-11-02).
It carries the q4_lite 0.1.75.1 port, RDNA3/RDNA4 prefill kernels, vision (v0.5.0 line)
and the 2026-12-09 stable tuning. `v0.6.0` remains on `mxfp4-rdna`; this tag marks the
sealed production line for Qwen4-35B-A3B MXFP4 on RX 9070.
