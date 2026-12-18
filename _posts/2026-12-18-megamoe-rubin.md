---
layout: post
title: "MegaMoE on Rubin: Kernel Flow, Shared Experts, EPLB and Tuning"
date: 2026-12-18 00:00:00 +0000
author: "Akaash Parthasarathy, Anerudhan Gopal"
body_class: technical-blog
toc: true
comments: true
excerpt: "## What this post covers"
---

## What this post covers

The [MegaMoE post](/2026/09/22/mega-moe.html) introduced FlashInfer's fused expert-parallel MoE layer and reported results on Blackwell (SM100 and SM103). Its architecture table listed SM107 as pending. This post covers Rubin (SM107):

- what the kernel does with a token between the layer's input and its output, which the earlier post summarized in one sentence;
- three additions since that post: a shared expert computed inside the kernel, route mapping for expert-parallel load balancing (EPLB) in input staging, and new tuning calls and default settings;
- layer and serving results on Rubin against DeepGEMM and the split path.

The kernels are CuTe DSL sources under `flashinfer/moe_ep/kernels/cutedsl_megamoe/`, and the Rubin kernels are in `sources/kernel_src/rubin/inference/mega/`.

## How the kernel works

MegaMoE has two kernel variants on both Blackwell and Rubin. Standard handles any batch up to 65,536 tokens per rank. GenPhase is specialized for small batches of at most 1,024 tokens per rank. The layer option `kernel_variant` selects `"inference"` (Standard), `"genphase"` or `"auto"`. This section follows the Standard variant first and then lists what GenPhase changes.

### Launches of one forward

A forward of the Standard variant is four launches per rank:

1. **Input staging.** One FlashInfer launch quantizes the BF16 input rows to the kernel's activation format and writes the rows, their scale factors, the top-k expert ids and the routing weights into the rank's buffers. Inputs that are already quantized skip the quantization.
2. **Router.** A small kernel sorts the rank's (token, top-k slot) routes by expert, exchanges per-expert row counts with the other ranks, and sends one 8-byte record per route to the rank that owns the expert.
3. **Fused kernel.** The transfer of activation rows between ranks, FC1, the activation function, FC2 and the return of results all run in this launch. It is launched as a dependent of the router, so it starts while the router is still running.
4. **Top-k reduction.** A kernel on the source rank sums the top-k result rows of each token into the output row. An option moves this sum into the fused kernel, and the fourth launch is then not built.

### One token through the Standard kernel

Take a token `t` on rank A whose top-k slot `j` selects an expert `e` that rank B owns.

1. Staging on A writes the quantized row of `t`, its scale row, the expert id and the routing weight.
2. The router on A counts its routes per expert and publishes the counts to every rank. Each rank sums the counts it receives. This gives the number of rows each expert will process and where each source rank's rows sit inside the expert's block.
3. The router on A stores a 64-bit route record at that position in B's metadata buffer, and the routing weight next to it. The record holds the token index, the top-k slot and the source rank. Only the record and the weight cross ranks in this step.
4. In the fused kernel on B, the transfer warps poll the record, compute the address of the row on A, load the row and its scale row from A, and store them in B's activation pool for expert `e`. The rank that owns the expert pulls the data. For every row stored, the transfer warps increment a readiness counter of the token tile the row belongs to.
5. FC1. When the counter of a token tile reaches the tile's row count, the tile is loaded and multiplied with a tile of `e`'s FC1 weights. The epilogue applies the activation function, multiplies by the routing weight, quantizes the result with block scale factors and stores it in a pool on B. It then increments a second counter for that token tile.
6. FC2. Once the second counter shows that all FC1 output of the token tile is stored, the FC1 output is loaded and multiplied with `e`'s FC2 weights.
7. Return. The epilogue writes the FC2 result row to A, into slot `j` of token `t` in a per-slot result buffer. The address comes from the route record.
8. On A, the reduction kernel sums the top-k slots of `t` into the output row. The routing weights were applied after FC1, so this is a plain sum.

The buffers that other ranks write to (per-expert counts, route records, routing weights and the per-slot result buffer) are in symmetric memory. The activation pool, the FC1 output pool and the counters are local to a rank. The record layout allows 256 ranks, 256 top-k slots and 65,536 tokens per rank.

### Inside one CTA

A CTA is a CUDA thread block. Every CTA of the fused kernel has 12 warps with fixed roles:

| Warps | Role |
| --- | --- |
| 0 to 3 | Epilogue: activation function, quantization, stores, result return |
| 4 | Matrix multiply (MMA) |
| 5 | Loads of weight tiles |
| 6 | Loads of activation tiles and their scale factors |
| 7 | Scheduler |
| 8 to 11 | Transfer: pull rows from the source ranks into the local pools |

The same CTAs do communication and compute. No CTA is reserved for either, so the transfer of later rows overlaps with the GEMMs of earlier ones.

The MMA takes the expert weights as its A operand and the activation rows as its B operand. A work tile is therefore described by M weight rows (output features), N tokens and K hidden-dimension elements. A tile moves through a CTA as follows:

1. The scheduler warp picks the next work tile (FC1 or FC2, expert, token tile, feature tile) and publishes it to warps 0 to 6 through a small queue in shared memory.
2. Warp 5 loads the weight tile. Warp 6 waits until the tile's input is ready (the counters of steps 4 and 5 above) and loads the activation tile and its scale factors. Both feed one multi-stage pipeline in shared memory.
3. Warp 4 issues the block-scaled multiplies and accumulates in FP32.
4. Warps 0 to 3 read the accumulator in subtiles of 64 tokens. For FC1 they apply the activation function (SwiGLU reads the gate and up halves of the weight tile, which are interleaved for this purpose), apply the routing weight, quantize and store to the FC1 output pool. For FC2 they convert to BF16 and write the result to the source rank.

### How CTAs choose work

CTAs are launched in clusters. The CTAs of one cluster take different feature tiles of the same token tile, so they share one activation tile. The cluster shape is a tuned setting: `(4, 1)` with a `(2, 1)` fallback for the streaming multiprocessors that a 4-wide cluster leaves over is the Rubin default.

A cluster obtains a work id in one of two ways. With `grid_stride` its first id is its index in the grid and it advances by the number of clusters. With `atomic_counter` the leader CTA of the cluster increments a global counter and passes the id to its peers. The schedule policy maps ids to tiles:

- `grouped`: one id stream. Experts are taken in groups, and inside a group all FC1 tiles precede the FC2 tiles.
- `phase_interleave`: separate id streams for FC1 and FC2. A cluster claims a number of FC1 tiles first and then alternates between FC2 and FC1, so that FC2 work is usually ready when it is claimed.
- `decode`: GenPhase only, described below.

The scheduler never waits for another tile to finish. The only wait between tiles is the one in step 6 of the token path: the activation load of an FC2 tile waits for the FC1 counter of its token tile. The FC2 weight load does not wait.

### Return path and reduction

By default the epilogue warps return the results, one bulk copy per row. Two other modes move the return to the transfer warps or to four additional warps. The payload sent back can be BF16, MXFP8 or NVFP4, and the layer output is BF16 in all three cases.

The reduction kernel accumulates in FP32 over the top-k slots and treats a slot without a route as zero. With in-kernel reduction, the epilogue adds each result row directly into the source rank's output buffer. That option requires routing weights applied after FC1, a BF16 payload and no shared expert.

### What GenPhase changes

GenPhase targets decode-sized batches, where an expert often holds a few tens of tokens while a token tile is 128 or 256 wide.

| Step | Standard | GenPhase |
| --- | --- | --- |
| Launches | Router, fused kernel, reduction | Communication kernel, FC1/FC2 kernel, reduction |
| Who moves activation rows | The owner rank pulls them inside the fused kernel | The source rank pushes them: the communication kernel writes each row into the peer's receive buffer |
| Round trips between ranks before FC1 | Count exchange, record push, row pull | One |
| Warps 8 to 11 | Transfer | Gather the rows of a tile from the receive buffer by row index |
| FC1 input | Per-expert pool filled by the transfer warps | The receive buffer, addressed through an index. No copy into a pool |
| FC1 wait | Per token tile | Once per rank for the payload, per expert for scale factors |
| Schedules | `grouped`, `phase_interleave` | The same two and `decode` |
| FC1 to FC2 hand-off | Counter per token tile | The same |
| Return | Three modes | Epilogue stores to the source rank |
| Limit | 65,536 tokens per rank | 1,024 tokens per rank |

The `decode` schedule orders the ids so that FC2 of a token block is claimed a fixed number of blocks behind FC1. With an FC1 lead `L`, the order is the FC1 tiles of the first `L + 1` token blocks, then pairs of (FC2 of block `s`, FC1 of block `s + L + 1`), then the remaining FC2 tiles.

### Rubin and Blackwell

The two architectures share the scheduler classes, the work-id modes, the FC1 to FC2 hand-off, the communication code, the tile rules, the fused input staging and the EPLB route staging. GenPhase exists on both, and the Rubin and Blackwell GenPhase kernels are close to each other. The differences that matter to a user are:

- **Formats.** Rubin has one backend that Blackwell lacks: MXFP4 for both weights and activations. Its other three are NVFP4, MXFP8, and MXFP8 activations with MXFP4 weights.
- **Shared expert.** On Rubin both variants can compute a shared expert, including GenPhase under the `decode` schedule. On Blackwell only GenPhase can.
- **Default settings.** The Rubin Standard default is a 4-wide cluster with a 2-wide fallback, `phase_interleave`, `atomic_counter` and bulk result stores. The Blackwell Standard default is a 2-wide cluster with `grouped` scheduling.
- **Tuned settings.** The Rubin search covers 12 settings for both variants. Blackwell covers 11 for Standard and 3 for GenPhase.

## Shared-expert fusion

Some models add a shared expert to each MoE block: a dense MLP that every token passes through, whose output is added to the routed experts' output. An engine can run it as a separate MLP after the MoE layer, or on a second CUDA stream next to it. FlashInfer can also compute it inside the fused kernel.

The shared expert is configured with `Sm107SharedExpertConfig(intermediate_size, kind)`. Its weights are MXFP8, and the intermediate size is a multiple of 128. Inside the kernel:

- The input rows are the rank's own tokens, staged into rank-local buffers. No dispatch is involved.
- The shared FC1 and FC2 are two more kinds of work tile, claimed by the same CTAs through the same scheduler.
- Shared FC1 does not depend on routing. The scheduler starts on it before the per-expert counts have arrived, which is time the routed work would spend waiting.
- Shared FC2 tiles run early when there are few of them and after the routed work otherwise.
- The output is a BF16 row per token in a rank-local buffer. The reduction kernel adds it as one more term after the top-k sum.

Fusion requires a hidden size that is a multiple of 128 and the separate reduction launch.

The table shows how much layer time the shared expert adds on four Rubin GPUs, for the three ways of running it. The layer is DeepSeek-V4.1-Flash's, with MXFP8 activations and MXFP4 expert weights.

| Tokens per rank | Side stream (µs) | Fused (µs) | Same stream (µs) |
| ---: | ---: | ---: | ---: |
| 32 | 8.5 | 11.9 | 15.8 |
| 128 | 7.0 | 12.0 | 16.8 |
| 512 | 12.6 | 17.3 | 24.0 |
| 2,048 | 42.5 | 29.0 | 70.5 |
| 8,192 | 158.0 | 85.5 | 232.0 |

Running the shared expert as a separate MLP on the same stream adds the most at every size. A side stream adds the least up to 512 tokens per rank. From 2,048 tokens fusion adds the least, and at 8,192 it adds about half of what the side stream adds. An engine cannot always use the side stream: vLLM turns it off when EPLB is on, and SGLang uses it only under CUDA graphs.

Staging the shared expert's input is one launch as well ([#9916](https://github.com/flashinfer-ai/flashinfer/pull/9916)). At 32 tokens per rank that took a forward on four Rubin GPUs from 227.7 µs to 188.1 µs.

Fusion for Standard and GenPhase came with [#9426](https://github.com/flashinfer-ai/flashinfer/pull/9426), the `decode` schedule with [#10326](https://github.com/flashinfer-ai/flashinfer/pull/10326), and [#10764](https://github.com/flashinfer-ai/flashinfer/pull/10764) limits the shared work to the tokens that are in the forward.

## EPLB

With EPLB, the engine tracks the load of each expert, places replicas of hot experts in spare slots, and routes each token to one replica. FlashInfer takes the engine's placement as an `EplbRouting` argument to `forward`: a map from logical expert to its physical replicas, the replica count per expert, and a buffer in which the load is recorded.

The mapping runs in the input staging launch, the same one that writes the routes. For each route it picks a replica from a hash of the token's row index modulo the replica count, and it adds one to the logical expert's load when recording is on. The kernel itself sees physical expert ids only, so EPLB adds no launch and no code path in the kernel. On Rubin, EPLB requires the fused staging launch and fixed settings (`knobs="auto"` is rejected).

The table compares a layer with EPLB against the same layer with a static placement, on four Rubin GPUs. The static layer has 384 experts, 96 per rank. The EPLB layer has 32 spare slots in addition, filled by vLLM's default placement policy. Imbalance is the token count of the busiest rank divided by the mean over ranks. The output is bitwise equal in both.

| Workload | Tokens per rank | Imbalance | Change in layer time |
| --- | ---: | ---: | ---: |
| Captured decode step | 96 | 1.22 | +8.8% |
| Decode expert frequencies | 512 | 1.18 | +2.4% |
| Decode expert frequencies | 2,048 | 1.19 | -0.9% |
| Decode expert frequencies | 8,192 | 1.19 | -12.6% |
| Zipf popularity, exponent 0.8 | 512 | 2.62 | -8.9% |

With the expert frequencies of a real decode step, EPLB is slower at decode sizes and 12.6% faster at 8,192 tokens per rank. The slowdown comes from the replicas: a hot expert's tokens are split over two or three slots, so each rank has more active experts that hold only a few tokens. The same placement without replicas ran at the same time as the static one. Under stronger skew EPLB is faster at 512 tokens as well.

Three things limit what this table shows. The Zipf row puts the most popular experts on one rank, which is a stress case. For the captured decode step the placement is computed from the measured batch itself, the best case for EPLB. The weights are synthetic, so moving weights when the placement changes costs nothing here.

Route staging with EPLB came with [#10024](https://github.com/flashinfer-ai/flashinfer/pull/10024).

## Tuning

The [autotuner v2 post](/2026/09/22/autotuner-v2.html) describes the tuner. This section covers what changed for MegaMoE since then.

### Defaults

A layer built with `knobs=None` used to get one fixed set of launch settings. Since [#10441](https://github.com/flashinfer-ai/flashinfer/pull/10441) (MXFP8 activations with MXFP4 weights) and [#10974](https://github.com/flashinfer-ai/flashinfer/pull/10974) (the other block-scaled formats), a multi-rank Standard layer on Rubin with SwiGLU gets settings chosen from its capacity:

| Setting | Earlier fixed value | Default now |
| --- | --- | --- |
| Cluster shape | `(2, 1)` | `(4, 1)` with `(2, 1)` fallback |
| Schedule | `grouped` | `phase_interleave` |
| Work ids | `grid_stride` | `atomic_counter` |
| FC2 result store | Vector stores | Bulk copy per row |
| Token tile width | 128 | 128 below 1,024 tokens per rank, 256 from there (from 2,048 for MXFP8 with MXFP4 weights) |

The table shows kernel time in µs with `knobs=None` before and after #10974, for the DeepSeek-V4-Flash layer in NVFP4 on four and eight Rubin GPUs. The last column is the best setting an offline search found for that size.

| GPUs | Tokens per rank | Before | After | Change | Tuned |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 512 | 141.5 | 108.9 | -23.0% | 110.6 |
| 4 | 1,024 | 206.9 | 118.9 | -42.5% | 118.7 |
| 4 | 2,048 | 317.2 | 161.2 | -49.2% | 161.3 |
| 4 | 4,096 | 603.2 | 274.6 | -54.5% | 276.6 |
| 4 | 8,192 | 1,095.2 | 504.0 | -54.0% | 504.0 |
| 8 | 512 | 130.3 | 82.9 | -36.4% | 82.5 |
| 8 | 1,024 | 197.7 | 113.9 | -42.4% | 110.6 |
| 8 | 2,048 | 356.8 | 180.1 | -49.5% | 179.7 |
| 8 | 4,096 | 634.5 | 317.2 | -50.0% | 317.1 |
| 8 | 8,192 | 1,178.6 | 578.7 | -50.9% | 578.8 |

The new defaults are within 3% of the tuned settings in every row. The other formats take 2% to 62% less time than before over the same sizes (#10974). For MXFP8 activations with MXFP4 weights, #10441 measured three captured vLLM batches on four GPUs with a fused shared expert: 175 to 132 µs, 247 to 185 µs and 89 to 74 µs.

### Selecting a plan before allocation

`tune_workspace()` ([#10528](https://github.com/flashinfer-ai/flashinfer/pull/10528)) selects a variant and its settings for one capacity before any workspace is allocated. It returns a configuration whose `kernel_variant` and `knobs` can be passed to `create_workspace()`. `create_workspace_group()` ([#10262](https://github.com/flashinfer-ai/flashinfer/pull/10262)) builds several workspaces that share one scratch allocation per rank, for engines that keep a small workspace for decode and a full one for prefill.

```python
from flashinfer import autotune_v2

profiles = [
    dict(max_tokens_per_rank=1024),   # decode batches
    dict(max_tokens_per_rank=8192),   # prefill batches
]
with autotune_v2(mode="tune", cache_scope="context", cache_root=cache_root):
    for profile in profiles:
        winner = layer.tune_workspace(sample_batch, profile["max_tokens_per_rank"])
        if winner is not None:
            profile.update(kernel_variant=winner.kernel_variant, knobs=winner.knobs)

small, full = layer.create_workspace_group(profiles)
```

With `kernel_variant="auto"`, the default of `tune_workspace()`, the tuner searches the settings of each eligible variant and keeps the variant with the lowest median time of the complete forward.

### Delegated tuning

A MegaMoE launch is collective: every rank launches at the same time, and the ranks have to agree on the candidate list, its order and the winner. The autotuner's own measurement loop times one process. [#6534](https://github.com/flashinfer-ai/flashinfer/pull/6534) added `AutoTuner.choose_with_protocol(custom_op, protocol)`, which runs a caller-supplied protocol under the tuner's lock and cache. The protocol owns candidate generation and measurement and returns the chosen value. Rubin registers one protocol for the settings of a variant and one for the choice between variants. Blackwell uses the same design since [#10009](https://github.com/flashinfer-ai/flashinfer/pull/10009).

### What tuning gains

The table shows layer time in µs with default and with tuned settings, for the three MoE layers of a DeepSeek-V4.1-Flash deployment with a draft model on four Rubin GPUs.

| Layer | Tokens per rank | Default | Tuned | Change |
| --- | --- | ---: | ---: | ---: |
| Target model, prefill step | 95 on one rank, 6 on the others | 157.7 | 146.7 | -7.0% |
| Target model, decode step | 96 | 182.1 | 170.1 | -6.6% |
| Draft model, decode step | 80 | 79.6 | 71.5 | -10.2% |

The tuner picked GenPhase for all three layers. A cold search took 90 to 97 seconds per layer and capacity. The result is cached, so the search can run offline.

## Results

### Layer time against DeepGEMM and the split path

Each row is a model layer, a GPU count and a format (activations x weights). The first three columns are MegaMoE's layer time in µs at 64, 512 and 8,192 tokens per rank, with tuned settings. The other columns give the change against DeepGEMM 2.8.1, DeepGEMM 2.9.4 and the split path at the same size. A negative value means MegaMoE is faster.

DeepGEMM has no NVFP4 kernel, so in the NVFP4 rows it runs FP8 activations with MXFP4 weights. Two DeepGEMM versions are listed because 2.9.4 is faster at small sizes and 2.8.1 at 8,192 tokens. The split path is the one from the earlier post, with dispatch, the expert GEMMs and combine as separate kernels.

| Model | GPUs | Format | 64 | 512 | 8,192 | vs DG 2.8.1: 64 | 512 | 8,192 | vs DG 2.9.4: 64 | 512 | 8,192 | vs split: 64 | 512 | 8,192 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash | 4 | NVFP4 x NVFP4 | 94 | 99 | 512 | -15% | -17% | -10% | -8% | -12% | -17% | -11% | -26% | -16% |
| DeepSeek-V4-Flash | 8 | NVFP4 x NVFP4 | 62 | 74 | 584 | -21% | -19% | -9% | -12% | -18% | -13% | -15% | -33% | -26% |
| DeepSeek-V4-Pro | 8 | NVFP4 x NVFP4 | 158 | 170 | 874 | -9% | -12% | -31% | -6% | -15% | -38% | -10% | -28% | -39% |
| Qwen3-30B-A3B | 4 | NVFP4 x NVFP4 | 33 | 48 | 365 | -28% | -31% | -24% | -23% | -33% | -27% | -19% | -25% | +10% |
| DeepSeek-V4-Flash | 4 | MXFP8 x MXFP4 | 90 | 98 | 572 | -18% | -17% | +1% | -11% | -13% | -7% | -9% | -36% | -33% |
| DeepSeek-V4-Flash | 8 | MXFP8 x MXFP4 | 60 | 78 | 659 | -24% | -15% | +3% | -14% | -13% | -2% | -18% | -43% | -36% |
| DeepSeek-V4-Pro | 8 | MXFP8 x MXFP4 | 151 | 173 | 1,206 | -13% | -11% | -4% | -10% | -14% | -18% | -10% | -38% | -38% |
| Qwen3-30B-A3B | 4 | MXFP8 x MXFP4 | 34 | 51 | 405 | -27% | -28% | -16% | -21% | -30% | -20% | -17% | -36% | -9% |
| DeepSeek-V4.1-Flash | 4 | MXFP8 x MXFP4 | 157 | 168 | 677 | -12% | -13% | -3% | -9% | -11% | -16% | -4% | -32% | -38% |
| DeepSeek-V4.1-Flash with shared expert | 8 | MXFP8 x MXFP4 | 113 | 130 | 776 | -7% | -10% | -7% | -1% | -7% | -16% | -14% | -41% | -46% |
| DeepSeek-V3 | 16 | MXFP8 x MXFP4 | 59 | 127 | 1,418 | -24% | -11% | -7% | -18% | -13% | -10% | -37% | -50% | -41% |

MegaMoE is faster in 96 of the 99 comparisons, by up to 38% against DeepGEMM and up to 50% against the split path. The three exceptions are at 8,192 tokens per rank: DeepSeek-V4-Flash with MXFP8 x MXFP4 is 1% and 3% behind DeepGEMM 2.8.1, and Qwen3 with NVFP4 is 10% behind the split path.

### Kernel sweep with default settings

The layer table uses tuned settings. The two tables below use the defaults (`knobs=None`) on eight Rubin GPUs, in the layout of the kernel tables in the earlier post. Values are kernel time in µs. The number in brackets is DeepGEMM's time divided by the column's, so a value above 1 means FlashInfer is faster.

- `dg`: DeepGEMM 2.9.4, FP8 activations with MXFP4 weights.
- `nvfp4 bf16`: the FlashInfer NVFP4 kernel returning BF16 results.
- `+ikr`: the same with the top-k reduction inside the kernel.
- `+combine_nvfp4`, `+combine_mxfp8`: the same returning NVFP4 or MXFP8 results.
- `mxfp8`: the FlashInfer kernel with MXFP8 weights and activations.

DeepSeek-V4-Flash:

| Tokens per rank | dg | nvfp4 bf16 | +ikr | +combine_nvfp4 | +combine_mxfp8 | mxfp8 |
| ---: | ---: | --- | --- | --- | --- | --- |
| 8 | 60.7 | 61.2 (0.99x) | 62.5 (0.97x) | 64.9 (0.93x) | 64.6 (0.94x) | 84.7 (0.72x) |
| 64 | 69.5 | 68.8 (1.01x) | 69.5 (1.00x) | 73.7 (0.94x) | 73.6 (0.94x) | 97.8 (0.71x) |
| 512 | 88.9 | 82.0 (1.08x) | 83.4 (1.07x) | 93.1 (0.95x) | 85.4 (1.04x) | 110.6 (0.80x) |
| 1,024 | 121.3 | 112.6 (1.08x) | 111.2 (1.09x) | 124.9 (0.97x) | 101.2 (1.20x) | 129.5 (0.94x) |
| 2,048 | 199.3 | 178.7 (1.12x) | 176.9 (1.13x) | 198.1 (1.01x) | 144.9 (1.38x) | 197.8 (1.01x) |
| 4,096 | 352.6 | 316.5 (1.11x) | 306.6 (1.15x) | 337.1 (1.05x) | 232.6 (1.52x) | 348.2 (1.01x) |
| 8,192 | 658.8 | 578.0 (1.14x) | 557.7 (1.18x) | 607.3 (1.08x) | 416.7 (1.58x) | 653.8 (1.01x) |

DeepSeek-V4-Pro:

| Tokens per rank | dg | nvfp4 bf16 | +ikr | +combine_nvfp4 | +combine_mxfp8 | mxfp8 |
| ---: | ---: | --- | --- | --- | --- | --- |
| 8 | 131.7 | 130.9 (1.01x) | 131.1 (1.00x) | 136.8 (0.96x) | 134.7 (0.98x) | 214.7 (0.61x) |
| 64 | 165.2 | 165.9 (1.00x) | 167.1 (0.99x) | 174.8 (0.95x) | 172.3 (0.96x) | 277.4 (0.60x) |
| 512 | 198.4 | 177.7 (1.12x) | 176.6 (1.12x) | 195.4 (1.02x) | 194.3 (1.02x) | 294.3 (0.67x) |
| 1,024 | 235.6 | 194.3 (1.21x) | 195.6 (1.20x) | 222.6 (1.06x) | 215.0 (1.10x) | 309.8 (0.76x) |
| 2,048 | 397.2 | 273.4 (1.45x) | 278.9 (1.42x) | 326.5 (1.22x) | 295.3 (1.35x) | 441.0 (0.90x) |
| 4,096 | 619.6 | 456.0 (1.36x) | 493.1 (1.26x) | 534.1 (1.16x) | 412.7 (1.50x) | 697.5 (0.89x) |
| 8,192 | 1,335.5 | 862.3 (1.55x) | 930.0 (1.44x) | 995.6 (1.34x) | 689.0 (1.94x) | 1,292.3 (1.03x) |

With default settings the NVFP4 kernel returning BF16 is level with DeepGEMM at 8 and 64 tokens per rank and 8% to 55% faster from 512. Returning quantized results costs 2% to 7% against DeepGEMM at small sizes and gains the most at large ones. The MXFP8 kernel is behind DeepGEMM below 2,048 tokens per rank for Flash and below 8,192 for Pro. At 8,192 tokens of Pro the DeepGEMM time varied by 7% between launches, so the first NVFP4 ratio there ranges from 1.49x to 1.59x.

### Serving in vLLM

Throughput in vLLM on four Rubin GPUs, with FlashInfer MegaMoE and with DeepGEMM as the MoE backend on the same checkpoint (MXFP8 activations, MXFP4 expert weights). FlashInfer is tuned at startup, shares scratch between its two workspaces and computes the shared expert in the kernel. DeepGEMM also computes the shared expert in its kernel.

The GSM8K rows are output tokens per second with speculative decoding from a draft model. The other rows are total tokens per second, input plus output, without speculation.

| Model | EPLB | Workload | FlashInfer (tok/s) | DeepGEMM (tok/s) | Change |
| --- | --- | --- | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash | Off | GSM8K, 64 in flight | 20,028 | 19,297 | +3.8% |
| | | GSM8K, 128 in flight | 31,379 | 32,405 | -3.2% |
| | | Decode 1K | 119,412 | 114,544 | +4.2% |
| | | Prefill 8K | 655,371 | 646,620 | +1.4% |
| | | 100K in and 1K out | 280,417 | 277,775 | +1.0% |
| | | 32K in and 32 out | 614,922 | 592,517 | +3.8% |
| DeepSeek-V4.1-Flash | On | GSM8K, 64 in flight | 19,491 | 18,777 | +3.8% |
| | | GSM8K, 128 in flight | 31,334 | 31,080 | +0.8% |
| DeepSeek-V4-Flash | Off | Decode 1K | 130,930 | 128,341 | +2.0% |
| | | Prefill 8K | 385,797 | 379,868 | +1.6% |
| | | 100K in and 1K out | 185,725 | 187,518 | -1.0% |
| | | 32K in and 32 out | 328,677 | 322,885 | +1.8% |

FlashInfer is 1 to 4% ahead in 10 of the 12 rows. GSM8K with 128 in flight is 3.2% behind, in both launch orders, and the 100K row of DeepSeek-V4-Flash is 1.0% behind. Throughput varies by up to 14% between rounds of a GSM8K launch and by up to 2.4% in the other rows, so a difference of 1 or 2% in a GSM8K row is inside the spread.

The MoE layer is one part of a serving step, which is why the layer-level differences above are larger than these.

## How we measured

All numbers are from Rubin GPUs with synthetic weights and inputs and uniform routing, unless a table says otherwise.

Layer time is one complete forward of the MoE layer, from BF16 input to BF16 output, replayed under a CUDA graph. We take the slowest rank's time in each replay and report the median over 100 replays. Kernel time covers the routed experts only, with the inputs quantized and staged beforehand, and is the median of 50 calls.

| Table | Settings | Notes |
| --- | --- | --- |
| Shared expert, EPLB | Tuned | Shared-expert values are differences from the routed-only layer in the same process |
| Defaults | `knobs=None` | Slowest rank. Mean of two runs in opposite order. Before and after ran in separate jobs |
| Tuning, layer times | As labelled | Mean of two rounds in opposite order, in one job |
| Kernel sweep | `knobs=None` | Rank 0. Median of three launches in different orders. Outputs checked against a PyTorch reference |
| Serving | Tuned at startup | Both backends in one job on one node, in both orders. Mean of two launches |

FlashInfer is `main` from mid-December 2026. The serving stack is vLLM `main` with the four open pull requests listed below and a local adapter change that passes the shared expert to the FlashInfer kernel. DeepGEMM is version 2.9.4.

| Layer | Hidden size | Intermediate size | Routed experts | Top-k |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash | 4,096 | 2,048 | 256 | 6 |
| DeepSeek-V4.1-Flash | 5,120 | 2,304 | 384 | 6 |
| DeepSeek-V4-Pro | 7,168 | 3,072 | 384 | 6 |

In the tuning table the target model's layer has 416 expert slots, and the draft model's layer has 128 experts with top-3 routing.

| Serving workload | Requests | Input tokens | Output tokens |
| --- | --- | ---: | ---: |
| GSM8K | 256 questions, 64 or 128 in flight | | up to 256 |
| Decode 1K | 1,024 | 128 | 256 |
| Prefill 8K | 256 | 1,024 | 1 |
| 100K in and 1K out | 32 | 100,000 | 1,024 |
| 32K in and 32 out | 32 | 32,768 | 32 |

The GSM8K rows use speculative decoding with five draft tokens per step, of which about 3.7 are accepted. Answer accuracy was not measured in these launches.

## Availability and limits

The kernels, shared-expert fusion, EPLB route staging and the tuning calls are on FlashInfer `main`. Release 0.7.8 contains shared-expert fusion for Standard and GenPhase, the fused staging and `create_workspace_group()`. It does not yet contain `tune_workspace()`, the default settings of #10441 and #10974, or fusion under the `decode` schedule (#10326, #10764).

The serving rows depend on engine changes that are open pull requests, and on the local adapter change named above: for vLLM a GenPhase workspace for small batches ([#71994](https://github.com/vllm-project/vllm/pull/71994)), startup tuning ([#73705](https://github.com/vllm-project/vllm/pull/73705)), shared scratch ([#73706](https://github.com/vllm-project/vllm/pull/73706)) and EPLB on SM107 ([#71844](https://github.com/vllm-project/vllm/pull/71844)). SGLang has the matching changes open: MegaMoE on Rubin ([#57345](https://github.com/sgl-project/sglang/pull/57345)), shared-expert fusion ([#59218](https://github.com/sgl-project/sglang/pull/59218)), startup tuning ([#57346](https://github.com/sgl-project/sglang/pull/57346)) and shared scratch ([#57347](https://github.com/sgl-project/sglang/pull/57347)).

Limits to know about:

- GenPhase handles at most 1,024 tokens per rank. Larger batches use Standard.
- A fused shared expert needs MXFP8 shared weights, a hidden size that is a multiple of 128, and the separate reduction launch.
- In-kernel reduction requires a BF16 result payload and no shared expert.
- EPLB on Rubin requires the fused staging launch and fixed settings.
- The default settings chosen from capacity apply to multi-rank Standard layers with SwiGLU. Other layers keep the earlier fixed values unless they are tuned.
