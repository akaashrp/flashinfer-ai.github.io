---
layout: post
title: "FlashInfer for RL: Batch‑Invariant and Phase‑Consistent Attention (part 2)"
date: 2026-12-15 00:00:00 +0000
author: "Ka-Hyun Nam, Vincent Tombari, Brian K. Ryu"
body_class: technical-blog
toc: true
comments: true
excerpt: "Batch-invariant and phase-consistent softmax and linear attention kernels for RL: the same bits in prefill, decode, and training, at a small performance cost."
---

One source of divergence between training and inference during reinforcement learning is kernel level numerics. [Part 1](https://flashinfer.ai/2026/11/17/rl-ready-kernels.html) showed how FlashInfer introduced new GEMM kernels to support performant bitwise identical kernel results across rollout and training. This post covers FlashInfer's new batch-invariant and phase-consistent attention kernels.

## Making Attention RL Ready

<a id="phase-consistency"></a>

[Part 1 of our FlashInfer for RL series](https://flashinfer.ai/2026/11/17/rl-ready-kernels.html) discussed what has to stay equal for a rollout engine and a trainer to agree on the log-probability of a token. This includes: (1) determinism, the same result on repeated runs of the same inputs; (2) bitwise batch invariance, the same result for a token however it is batched; and (3) phase consistency, the same result across different execution paths for the same logical operation, such as prefill and decode. Part 1 also gave the method: fix a numerical class, which is the exact sequence of rounded operations that produces an output element, and treat every other choice as a placement of that arithmetic.

For a GEMM, requirement (3) adds little beyond requirement (2). A GEMM is stateless: each output row depends only on its own input row and the weights, so prefill and decode differ mainly in how many rows a call has. Within one numerical class, a batch-invariant GEMM is already consistent across them.

Attention is different, because the output of a token depends on the earlier tokens of its sequence and an inference engine does not process a sequence in one call. A prompt is prefilled, sometimes in pieces when the scheduler cuts it. Generated tokens are then decoded one at a time, or several at a time under speculative decoding. A trainer scores the same sequence in a single teacher-forced pass. Each kind of call is usually served by its own code path, tuned for its own shape, and context is carried from one call to the next. For the trainer and the rollout engine to agree, a token must get the same bits whichever kind of call computed it, and whichever calls processed the tokens before it. This is requirement (3), **phase consistency**: bitwise-identical results across prefill, chunked prefill, decode and multi-token decode, in addition to run-to-run determinism and batch invariance.

![Four ways to serve the same 12 tokens: one prefill call, a prefill cut by the scheduler, a prefill followed by decode steps, and a prefill followed by multi-token steps.](/assets/imgs/rl-ready-attention/linear-phase-consistency.svg)

*Phase consistency: one sequence served by four call schedules. Token counts are illustrative. A phase-consistent kernel returns the same bits for every token under each schedule.*

How a layer meets this requirement depends on what it carries between calls. Softmax attention carries a KV cache, which holds the keys and values of earlier tokens. These are inputs to the kernel and do not depend on which call wrote them, so the work is in the kernel itself: how it reduces over the sequence must not depend on the shape of the call. Linear attention carries a state that is itself the result of earlier arithmetic, so its calls also have to agree on how that state is computed. The two subsections below take them in turn.

## Phase-Consistent Softmax Attention

### Why Phase Consistency Is Hard for Softmax Attention: The KV Split

For each query, flash attention walks the keys and values one KV tile at a time, and keeps running statistics for the online softmax as it goes. For better performance, some kernels split the KV length across CTAs, and others walk it on one CTA. Prefill and decode kernels usually make different choices.

**Prefill** has many query tokens for each request. The kernel spreads the Q tiles over CTAs, and each CTA usually walks the whole KV length. The online softmax statistics carry through from the first key to the last.

![Prefill drawn as the two attention matmuls. Four CTAs each take one Q tile and walk the whole KV length.](/assets/imgs/rl-ready-attention/softmax-kv-split-prefill.svg)

*Prefill: each CTA takes one Q tile and walks the whole KV length.*

**Decode** typically has very few query tokens for each request, often only one. Giving each query token its own CTA would leave most of the GPU idle at small batch sizes. So a regular decode kernel splits the KV length into parts, runs each part on its own CTA with its own statistics, and merges the parts at the end. This is the **KV split**.

![Decode drawn as the two attention matmuls, without and with the KV split. Without the split, one CTA walks the whole KV length. With the split, the KV length is cut into four parts, one per CTA, and the four partial outputs are merged across CTAs.](/assets/imgs/rl-ready-attention/softmax-kv-split-decode.svg)

*Decode without and with the KV split: the split turns one unit of work into several, each with its own statistics, and adds a merge across CTAs.*

The two choices clash. A regular kernel picks the number of splits from the batch size and the KV length, so the statistics reset at different keys in different calls. For the same query token, the sum over the keys is then taken in a different order in decode than in prefill, and in a batch of 8 than in a batch of 64. A different order rounds differently, so the output bits can differ.

### Reaching Phase Consistency: The Same Chunks in Every Phase

The common fix is to disable the KV split, but then decode loses its parallelism. In contrast, our kernels reset the online softmax statistics after a fixed number of keys (512), in both prefill and decode. We call each piece a chunk, and its length the chunk size. Every chunk is independent, so the number of CTAs that a request's chunks run on can vary from call to call. The result is the same, as long as we merge the chunks in a consistent order. Decode keeps its parallelism, and prefill pays one merge for every chunk.

For each chunk, a CTA produces a partial output for its Q tile: the output so far, with the running max and sum that online softmax keeps. The partial outputs of a Q tile are then merged in chunk order. When the chunks run on several CTAs, each CTA writes its partial output to global memory, and the partial outputs are merged by a second kernel, or by the last CTA to finish. The order and the arithmetic are the same either way.

![Four chunks merged in chunk order in two ways: one CTA walks every chunk and keeps a running merged state, or four CTAs write their partial outputs to global memory and a second kernel or the last CTA to finish merges them. Both give the same bits.](/assets/imgs/rl-ready-attention/softmax-merge-order.svg)

*Merge order: a running state takes the partial outputs in one at a time, in chunk order, on one CTA or on many.*

**Note:** FlashInfer's regular FA2 kernels already have a `fixed_split_size` option, which is the same idea. It makes a call batch invariant, but the prefill and decode kernels still compute each split differently, so it is not sufficient for bitwise identity across phases. The batch-invariant mode also fixes the arithmetic inside each chunk, as the next section describes.

### Fixed Kernel Knobs

![Flash attention as two matmuls, with the kernel knobs that the numerical class fixes](/assets/imgs/rl-ready-attention/attention-parameters.svg)

*Flash attention and its kernel knobs.*

Our kernels split the Q sequence into "Q tile size" segments. Each CTA takes one piece of work at a time: a Q tile, paired with one or more of its KV chunks (see the upper half of the figure above). Within a chunk, the CTA walks one KV tile at a time. For each KV tile, it computes the two matmuls as a series of MMA instructions, where each instruction covers "MMA step size" elements of the feature dimension (see the lower half of the figure above).

Softmax attention reduces over two dimensions: the feature dimension (as a GEMM does) and the sequence. The following, as pictured in the kernel knobs figure, impact these reductions:

- chunk size - the number of KV tokens per chunk
- KV tile size - the number of KV tokens per tile within a chunk
- MMA step size (and accumulation order) - the K dimension of the MMA instruction

A change in any of these can result in values being summed in a different ordering. The KV tile size matters for a second reason: online softmax rescales its running sum and output each time a tile raises the max, so a different tile size rounds at different points. Thus, our numerical classes (as defined in part 1) include these values in the class keys to guarantee that identical class keys give bitwise identical outputs.

![The same 256 scores walked as two KV tiles of 128 keys and as one KV tile of 256 keys. With two tiles, the state after the first tile is rescaled for the second, which is one more rounding, so the final states can differ.](/assets/imgs/rl-ready-attention/softmax-online-softmax.svg)

*Online softmax and the KV tile size: the tile size sets where the running state is rescaled and rounded.*

In addition to fixing the chunk size, we need to make sure that a token's chunk assignment never changes. There are many ways to cut a sequence into chunks, and not all of them have this property. For example, if we cut from the end of the sequence (right to left) with a chunk size of 512, then the first token shares its chunk with different tokens at a sequence length of 512 and at a sequence length of 513. Thus, our kernels always cut from the beginning of the sequence (left to right), so a token's chunk depends only on its position.

![Chunks of 512 keys cut left to right and right to left, for sequences of 512 and 513 keys. Cut left to right, key 0 stays in the same chunk. Cut right to left, it moves to a chunk of its own.](/assets/imgs/rl-ready-attention/softmax-chunk-assignment.svg)

*Chunk assignment: cut from the start of the sequence, a key never changes chunk as the sequence grows.*

### Free Kernel Knobs

Anything not impacting the reduction axis can be adjusted. This leaves four knobs open for tuning to the problem shape (batch size, number of query tokens, and KV length):

**The Q tile size.** A Q tile only groups query rows that are computed together. A reduction never happens across rows within a tile, so the tile size does not change any row's bits. The tile size can be any size the MMA instruction allows for the dimension that holds the query rows.

**Swapping the A and B inputs of the MMA.** The `tcgen05` MMA instructions limit the M dimension to 64 or 128. Meanwhile, the N dimension of the `tcgen05` instructions is more flexible, ranging from 8 to 256. If our MMA instructions are always executed with M being aligned with the query dimension, we will have to apply padding when the number of query rows (one row per query token and query head that share a KV head) is not a multiple of M. In decode cases, there are often 8 or fewer query rows, and most of the computation would be on padded values, since we have to pad to 64 or 128.

To enable smaller Q tile sizes and less padding, we can swap the A and B inputs of the MMA instruction. This makes the query dimension align with the N dimension of the MMA, and the KV length align with the M dimension of the MMA. Swapping inputs A and B in the MMA produces the transpose of the same result, with identical bits in every element, since the step size (K dimension) and step order stay the same. When the problem shape has 8 or fewer query rows per shared KV head, we swap the inputs. The query rows are then padded to 8 instead of to 128. The cost of swapping is that the scores for one query row are now spread across multiple threads, so we have to reduce across threads to compute each row's max and sum. This is a by-product of which TMEM lanes the MMA instruction writes out to. With more query rows, the swap saves less padding and still requires this communication. Therefore, with enough query rows, we do not swap the inputs. Our kernels use Q tiles of 8 rows with swapped inputs, and 128 rows without.

![The scores in TMEM for a decode Q tile of 8 query rows and a KV tile of 128 keys, without and with the swap. Without the swap, the query rows are on the M dimension and are padded to 128 rows, each query row is one TMEM lane, and its max and sum are reduced within one thread. With the swap, the query rows are on the N dimension with no padding, each query row is one column across every TMEM lane, and its max and sum are reduced across threads.](/assets/imgs/rl-ready-attention/softmax-mma-swap.svg)

*Swapping the MMA inputs: the query rows move to the N dimension, and the scores are transposed in TMEM.*

**The number of CTAs we split the KV length across.** As described above, every chunk is independent, so the chunks of a request can be spread over as few or as many CTAs as fills the GPU best.

**Pairing Q tiles.** A CTA can process two Q tiles at once against the same KV tiles, instead of one. Each KV tile is then loaded once and used for both. Each Q tile keeps its own online softmax statistics, so its bits do not change.

## Phase-Consistent Linear Attention

Linear attention differs from softmax attention in how it weights earlier tokens. Softmax attention computes a token's output as a weighted sum of the values of all tokens up to it, with weights given by a softmax over the dot products between the token's query and the keys (Equation 1). Linear attention drops the softmax and uses the dot products directly as the weights (Equation 2).

$$
\begin{aligned}
\text{softmax attention:} \quad & o_t = V_t^\top \, \mathrm{softmax}(K_t \, q_t) = \sum_{i \le t} \frac{\exp(k_i^\top q_t)}{\sum_{j \le t} \exp(k_j^\top q_t)} \, v_i && (1) \\[6pt]
\text{linear attention:} \quad & o_t = V_t^\top \, (K_t \, q_t) = (V_t^\top K_t) \, q_t = S_t \, q_t, \qquad S_t = \sum_{i \le t} v_i k_i^\top && (2) \\[6pt]
\text{state update:} \quad & S_t = S_{t-1} + v_t k_t^\top && (3)
\end{aligned}
$$

Here $$q_t$$, $$k_t$$ and $$v_t$$ are the query, key and value of token $$t$$, and $$o_t$$ is its output. $$K_t$$ and $$V_t$$ are the matrices whose rows are the keys and the values of the tokens up to $$t$$.

In Equation 1, the softmax sits between the keys and the values. The exponential of a dot product does not split into a finite number of products of a key-only factor and a query-only factor, so keys and values cannot be summarized before the query is known. The layer keeps every key and value in a KV cache, and each new token reads all of them. The work per token grows with the context, and the total work for a sequence grows with the square of its length.

Equation 2 has no nonlinearity between the keys and the values, and because matrix multiplication is associative, the two can be multiplied together before the query is applied. Their product, the state $$S_t$$, does not depend on the query. It is a matrix of fixed size that replaces the KV cache as what the layer carries, and each token adds one term to it (Equation 3).

![Softmax attention appends entries to a KV cache that grows by one entry per token. Linear attention writes every token into one fixed-size state matrix per sequence and head.](/assets/imgs/rl-ready-attention/linear-state-vs-kv-cache.svg)

*Softmax attention stores K and V per position and only appends to them. Linear attention carries a state that every token overwrites, so a rounding difference at one token is part of every later token's input.*

The plain sum of Equation 3 only accumulates: nothing in the state is ever forgotten or corrected. The linear attention layers in current models keep the fixed-size state and change how a token rewrites it. Gated DeltaNet (GDN), used in the Qwen3.5 family and later, and Kimi Delta Attention (KDA), used in Kimi K3.1 and GLM-5.3-Flash, both first decay the old state (Equation 4). They then write with a delta rule, which subtracts what the decayed state already returns for the new key before adding the new value (Equation 5).

$$
\begin{aligned}
\text{decay:} \quad & S'_t = \begin{cases} a_t \, S_{t-1} & \text{GDN: one scalar } a_t \text{ per token and head} \\ S_{t-1} \, \mathrm{diag}(a_t) & \text{KDA: a vector } a_t \text{ with one entry per key channel} \end{cases} && (4) \\[6pt]
\text{delta-rule write and read:} \quad & S_t = S'_t + b_t \, (v_t - S'_t k_t) \, k_t^\top, \qquad o_t = S_t \, q_t && (5)
\end{aligned}
$$

In this recurrence, GDN and KDA differ only in the decay. GDN forgets the whole state at one rate per token and head, and KDA forgets each of the 128 key channels at its own rate. The delta-rule write, with its write strength $$b_t$$, and the read are the same in both. In both, each (sequence, head) pair owns one 128 x 128 matrix that every token reads and rewrites. In the text and figures that follow, $$S'$$ is the decayed state of Equation 4.

For a deeper introduction to the delta rule and its chunkwise parallel form, see [DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) by Songlin Yang, an author of Gated DeltaNet.

### Why Phase Consistency Is Hard for Linear Attention: Two Algorithms for the Same Math

[Phase consistency](#phase-consistency) is hard for linear attention because **the state, unlike a KV cache of stored inputs, is itself computed by the kernel**, so its bits depend on which calls produced it. Those calls do not share one algorithm. Prefill and decode are usually served by two, which are mathematically equivalent but perform different floating-point operations, at different precisions and in a different order, so they do not produce the same bits.

**Decode** uses a **recurrent state update**, which applies the recurrence above literally. One token arrives per sequence, and the kernel decays the state, forms the prediction $$S' k_t$$ with ordinary FP32 arithmetic, applies the rank-1 update, reads the output, and stores the state. The work is small and dominated by moving the state through the SM.

**Prefill** uses a **chunkwise parallel form**. Applying the recurrence to a prompt would take thousands of dependent rank-1 updates per sequence and leave the tensor cores idle, so this form processes a chunk of C tokens at once. Each token's update depends on the earlier tokens of its chunk and on none of the later ones, which makes the chunk a triangular system of C equations. The kernel computes the chunk's key-key and query-key products ($$K K^\top$$, $$Q K^\top$$) and its projections of the incoming state with tensor-core GEMMs, solves the C x C system, and applies all C updates to the state as one rank-C GEMM. This form is what makes linear attention fast on long prompts.

![The recurrent state update applies one rank-1 update per token and rewrites the state after every token. The chunkwise parallel form solves one triangular system per chunk of C tokens and applies a single rank-C update.](/assets/imgs/rl-ready-attention/linear-two-algorithms.svg)

*Decode rewrites the state after every token. Prefill updates it once per chunk.*

Two of the differences between the forms are specific to linear attention. Either one alone is enough to change the bits of the state, and with them every later output.

**1. Where the state is rounded.** The chunkwise form keeps the state in FP32 and rounds it to BF16 once per chunk, when it becomes a tensor-core operand. The rounded values are a copy used as an operand, and the FP32 state itself is kept. A per-token kernel has no separate operand copy: it reads the stored state, updates it and writes it back, so if the stored state is BF16, all 16,384 elements of a head's state are rounded after every decode step. With an FP32 stored state the direction reverses: the per-token kernel reads the full FP32 state, and the chunkwise form reads a BF16 copy of it. Either way the two round the state at different points.

![An illustrative state element that receives 2^-10 from each of 16 tokens. Rounded to BF16 after every token it stays at 1.0; accumulated in FP32 and rounded once per chunk it becomes 1.015625.](/assets/imgs/rl-ready-attention/linear-rounding-points.svg)

*Illustrative: the same updates, rounded at different points.*

**2. How the system inside a chunk is solved.** The tokens of a chunk depend on each other through a triangular system. A per-token kernel never forms it: applying the recurrence one token at a time is row-by-row substitution in FP32. The chunkwise form computes the inverse of the triangular matrix hierarchically and applies it with one more product. It inverts small diagonal blocks first and then merges pairs of blocks with tensor-core products, and the operands of each merge are rounded to a 16-bit format. Like the first difference, this rounds intermediate values to 8 significant bits in BF16 or 11 in FP16, against 24 in FP32, so it is not a last-bit effect.

![The triangular system of one chunk solved in two ways: row by row, where each row reads all earlier rows, and by a hierarchical inverse that merges triangular diagonal blocks of 8, 16 and 32 rows into one of 64.](/assets/imgs/rl-ready-attention/linear-solve-methods.svg)

*Illustrative: one 64-token GDN chunk. Row-by-row substitution takes 64 sequential steps in FP32 arithmetic. The hierarchical inverse takes three levels of merges, each with rounded operands; the darker squares are the part each merge computes.*

The two forms also add the terms of each dot product in different orders, the effect part 1 described for GEMMs. It changes only the last bits, and it is still a different result.

Separately from the phase difference, the regular operators also depend on the batch. To use an idle GPU well, they choose among several kernel variants (routes) by how much parallel work the call contains. For example, GDN splits one long sequence across the GPU when little else is in the call. Each route reduces in a different order, so a request's bits can depend on what shares its call.

None of this is a bug, and upstream test suites compare the two paths with tolerances. For RL it means that the log-probability of a sampled token, computed step by step during rollout, is in general not bit-identical to the log-probability the trainer computes for the same token in one teacher-forced pass.

No amount of tuning within either algorithm closes this gap: bitwise agreement across phases requires a single algorithm that serves both.

<a id="linear-one-algorithm"></a>

### Reaching Phase Consistency: One Algorithm for Every Phase

Following part 1, the batch-invariant mode fixes one numerical class per operator and treats everything else as placement. For linear attention the question is which algorithm to fix: the recurrent update that decode uses, or the chunkwise form that prefill uses. We built and measured six candidates. Together they show **the trade-off between the two phases from the implementation side: an algorithm shaped for decode makes prefill pay in scalar work per token, and an algorithm shaped for prefill makes decode pay in the bytes each step has to read.** None of the six avoids that trade-off. The [appendix](#appendix-linear-approaches) describes each one.

![The six approaches with their cost in the decode step and in prefill, and what became of each.](/assets/imgs/rl-ready-attention/linear-approaches.svg)

*The six approaches we built. Green: no cost added on top of the class kernel. Amber: a bounded cost. Red: the cost that ruled the approach out.*

We chose the chunkwise prefill arithmetic, with every choice pinned, because a trainer's forward pass and a long prompt are both prefill-shaped, and a per-token recurrence cannot be moved onto the tensor cores without changing its bits. Chunks are 64 tokens for GDN and 16 for KDA, and chunk boundaries sit at fixed token positions counted from the start of the sequence. The state is kept in FP32, in a tensor the caller owns with one slot per sequence (the **pool**), and is rounded to BF16 only when it is an input to a tensor-core product.

**A decode step is computed as one row of the prefill.** Each token in a chunk is one row of the chunk's computation, so the class's arithmetic for token $$p$$ is row $$p$$ of the chunk that contains it, and a decode step has to produce exactly that row without recomputing the chunk. The pool slot holds the FP32 state at the sequence's last chunk boundary. The tokens that have arrived since then form the **open chunk**, a chunk that is not yet full. Next to the pool, the class caches what the earlier rows of the open chunk have already computed and later rows read. These are intermediate results and not the raw inputs: each token's normalized key and gates, its row of the chunk's triangular solve, and its update row, together with a BF16 copy of the boundary state. One kernel launch per decode step computes the new row from the boundary state and that cache. The row that completes a chunk also commits the whole chunk to the state and writes the next boundary state, in the same launch.

![A decode step in the batch-invariant class: the pool slot holds the state at the last chunk boundary, the cached rows of the open chunk are the filled part of the chunk's triangular system, and the decode step computes only row p.](/assets/imgs/rl-ready-attention/linear-decode-row.svg)

*A decode step computes row $$p$$ of the open chunk from the boundary state and the cached rows. The state in the pool changes only when a chunk completes.*

Bit-exactness rests on three properties:

- **Same reduction, different instruction.** The prefill computes its large matrix products with the tensor-core instruction family built for large GEMMs (`tcgen05`). A single row is too small to pay that pipeline's fixed latency, so the decode step uses the register-based tensor-core instruction (`mma.sync`) with the same operands, order and starting value. In our tests on SM100, SM103 and SM107 the two return identical FP32 bits at every shape the classes use.
- **Rows that have not arrived are exact zeros.** A row is one token's row of the chunk's triangular system, and an open chunk is the full chunk with zero rows for the tokens that have not arrived. A zero row contributes nothing, so computing only the rows that exist changes which elements are computed and not how any of them is reduced.
- **Scalar work is repeated operation for operation.** Between the GEMMs, the decode step performs the prefill's scalar operations in the prefill's order, and a multiply and an add are fused only where the prefill fuses them. The class's tests compare the decode step with the prefill bit for bit.

Calls between a single decode step and a full prefill are placements of the same arithmetic. A few tokens per sequence go through the decode kernel, which appends them as several rows in one launch. Whole chunks go through the prefill kernel, and the remainder is left as an open chunk. The shape of the call selects the placement and never the bits.

Most of the cost of this choice falls on decode, where each step reads the open chunk's cached rows in addition to the state. It is largest at one request and shrinks with the batch. Prefill is not entirely free either: pinning the class removes the regular operator's route selection, so a single long sequence is no longer spread over idle parts of the GPU, and the mode adds host work per call. The performance section measures each of these.

### Speculative Decoding: Verify Without Recomputation

Models with multi-token prediction (MTP) heads or a drafter verify several tokens per step and keep a prefix of them. For a stateful layer this needs a rollback that lands in the class: after a step keeps $$n$$ of its tokens, the layer must be in exactly the state that $$n$$ single decode steps would have left. For KDA, a verify round appends the new token and the drafted tokens to the open chunk in one launch, and each row it returns is bit for bit the row a single decode step would have returned. When the server reports how many tokens were accepted, the class keeps those rows and discards the rest without recomputing anything.

![KDA multi-token verify in three stages: the open chunk before the round, after appending the new token and five drafted tokens in one launch, and after settling with two drafts accepted.](/assets/imgs/rl-ready-attention/linear-mtp-verify.svg)

*A KDA verify round: append the new token and five drafts, then keep the accepted prefix.*

### The Training Side: Scoring Whole Sequences

Rollout is one half of the RL loop. The trainer then scores each finished sequence in a single teacher-forced pass, and its log-probabilities have to match the ones rollout produced. For this, the same entry points have a stateless form: whole sequences from the zero state, outputs only, no pool. A sequence's outputs are bit for bit the ones the calls with a pool return for it during rollout, whatever else is in the call. The guarantee covers forward values only: the classes define no backward pass.

## Usage

Each numerical class has a fingerprint, returned by `flashinfer.batch_invariant.fingerprint(...)`, so the rollout and training sides can assert that they run the same class. The guarantee has the same scope as in part 1: the same inputs, class, library version, and GPU architecture.

### Softmax Attention

Batch-invariant softmax attention is exposed through the **`batch_invariant=True`** flag from part 1, on FlashInfer's existing attention wrappers. The flag goes on the constructor, and `plan()` and `run()` keep their usual arguments:

```python
import torch
import flashinfer

prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
    workspace, "NHD",
    backend="auto",
    batch_invariant=True,
)
prefill.plan(
    qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
    num_qo_heads, num_kv_heads, head_dim, page_size,
    causal=True,
    q_data_type=torch.bfloat16,
    kv_data_type=torch.bfloat16,
)
out = prefill.run(q, paged_kv_cache)
```

Decode uses the same flag. A token gets the same bits from decode as from the prefill call above:

```python
decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
    workspace, "NHD",
    batch_invariant=True,
)
decode.plan(
    paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
    num_qo_heads, num_kv_heads, head_dim, page_size,
    q_data_type=torch.bfloat16,
    kv_data_type=torch.bfloat16,
)
out = decode.run(q, paged_kv_cache)
```

The mode validates its arguments. It raises `flashinfer.batch_invariant.BatchInvariantUnsupportedError` when it cannot support the given operation.

The flag is available in v0.7.7 and later on these wrappers:

- `BatchPrefillWithPagedKVCacheWrapper`: prefill on a paged KV cache
- `BatchPrefillWithRaggedKVCacheWrapper`: prefill on a ragged KV cache
- `BatchDecodeWithPagedKVCacheWrapper`: decode on a paged KV cache

All of them take BF16 queries and return BF16 outputs, at head dimensions 64, 128, and 256, on SM100, SM103, and SM107. They support BF16, FP8, and packed NVFP4 KV caches, causal and non-causal masks, custom masks, attention sinks, and the log-sum-exp output.

For example, the fingerprint of a prefill class is `flashinfer.batch_invariant.fingerprint("BatchPrefillWithPagedKVCacheWrapper", head_dim=128, causal=True)`.

### Linear Attention

Batch-invariant linear attention is exposed through the same **`batch_invariant=True`** flag on FlashInfer's two existing linear attention APIs:

| Public API | Layer | Chunk | Covered by the mode |
| --- | --- | --- | --- |
| `chunk_gated_delta_rule` | GDN | 64 tokens | Prefill, chunked prefill, decode, multi-token append |
| `recurrent_kda` | KDA | 16 tokens | Prefill, chunked prefill, decode, multi-token verify with rollback |

Both take BF16 `q`, `k` and `v` (GDN's gate and `beta` are FP32) and an FP32 state at head dimension 128, on SM100, SM103 and SM107; GDN needs a PyTorch build for CUDA 13. The state lives in a caller-owned FP32 pool with one slot per sequence, and the same call serves prefill, chunked prefill and decode. For GDN:

```python
import flashinfer

out, pool = flashinfer.chunk_gated_delta_rule(
    q, k, v, g, beta,
    initial_state=pool,           # FP32 [slots, value heads, 128, 128]
    state_indices=slots,          # one slot per sequence
    cu_seqlens=cu_seqlens,
    prefix_lens=prefix_lens,      # optional: tokens each sequence consumed before this call
    use_qk_l2norm_in_kernel=True,
    gate_domain="log",
    output_final_state=True,
    batch_invariant=True,
)
```

`g` and `beta` are the decay and write gates (`a_t` and `b_t` above). `flashinfer.recurrent_kda` is called the same way, with the slot argument named `ssm_state_indices`, following its existing signature. For speculative decoding it also takes the draft count (at most 15 drafts per round) and, on the next round, the number of tokens each slot kept:

```python
rows, _ = flashinfer.recurrent_kda(
    q, k, v, g, beta,                 # the new token and S drafts per request; q, k, v are [N, 1 + S, H, 128]
    num_spec_tokens=S,
    num_accepted_tokens=accepted,     # kept from each slot's previous round
    initial_state=pool,
    ssm_state_indices=slots,
    batch_invariant=True,
    **kda_args,                       # the layer's other arguments; the mode requires beta_is_logit=True and use_gate_in_kernel=True
)
```

Without `initial_state`, both functions run the stateless training-side forward described above. The stateless call and the pool call can both export the per-chunk boundary states, so a trainer can pair this forward with its own differentiable implementation of the same recurrence.

The mode validates its arguments; anything it cannot honor, such as another state dtype, another head dimension or an explicit backend, raises an error and never falls back to a kernel with other bits. Slot indices are not checked on a decode step, so the caller passes valid, distinct slots.

The fingerprints of the two classes are `flashinfer.batch_invariant.fingerprint("chunk_gated_delta_rule")` and `fingerprint("recurrent_kda")`. The guarantee holds for finite inputs; a NaN or an infinity inside a chunk is outside it.

Because the state advances in whole chunks, three rules apply:

- **Move a sequence only at a chunk boundary.** A sequence can change slots, or enter a prefix cache, at a multiple of 64 tokens for GDN and 16 for KDA. A chunked prefill cuts at those multiples. GDN can also cut anywhere if the caller passes `prefix_lens`.
- **Start a reused slot with a prefill.** A one-token call always continues the sequence the slot already holds, so the first call of a new request must be a prefill (for KDA, of more than one token).
- **Run one eager call before capturing a CUDA graph.** A decode step is a single kernel launch and can be captured once the pool has seen one eager call. For GDN, the first step after a prefill that leaves an open chunk also runs eagerly.

## Performance

### Softmax Attention

**Key results**

- **Against the batch-invariant mode vLLM uses today, FlashInfer is 2.7x faster for decode and 3.5x faster for prefill on average.** vLLM's mode runs its own FlashAttention-2 kernel with one split.
- **Against FlashInfer's regular kernels, the batch-invariant mode runs at 0.88x for decode at a batch size of 256 and 0.77x for prefill on average.** Each is the geometric mean over all shapes, against the fastest regular backend for each shape. Decode is at 0.75x at a batch size of 16 and 0.83x at a batch size of 64.

We measure at the attention shapes of three models that run dense softmax attention. Qwen3-8B and Qwen3-30B-A3B are widely used dense models, and Nemotron-3.5-Lightning is used in recent RL work with vLLM. Together they cover 4, 8, and 16 query heads per KV head. All three use head dimension 128. Head dimension 256 is still being tuned, and its numbers are in the appendix.

| Model | Query heads | KV heads | Query heads per KV head | Head dimension |
| --- | --- | --- | --- | --- |
| Qwen3-8B | 32 | 8 | 4 | 128 |
| Qwen3-30B-A3B | 32 | 4 | 8 | 128 |
| Nemotron-3.5-Lightning (30B-A3B) | 32 | 2 | 16 | 128 |

Measurements are per layer call on one GPU of an NVIDIA Vera Rubin NVL4 system and of an NVIDIA GB300 system, with FlashInfer v0.7.8, BF16 queries, a BF16 KV cache, a causal mask, and page size 16. Ratios follow part 1's convention: **comparator latency / FI batch-invariant latency, so values above 1x favor the FlashInfer batch-invariant mode.** The [softmax appendix](#appendix-softmax-other) has the timing procedure and the software versions.

In the charts, BI is batch invariant. Each bar is a geometric mean over the shapes of its panel, and bars above 1x favor the FlashInfer batch-invariant mode. An average in the text is the geometric mean over the shapes it names, on both systems. The workloads are:

- **Decode** is one new token per request, at batch sizes of 16, 64, and 256, over KV lengths of 1024, 4096, 8192, and 32,768 tokens. We leave out smaller batch sizes, because a reinforcement learning rollout runs many requests at once.
- **Prefill** covers nine shapes. Six start from an empty cache: 1 sequence of 1024, 4096, 8192, or 32,768 tokens; 8 sequences of 2048 tokens; and 32 sequences of 1024 tokens. Three add new tokens after a cached prefix: 2048 new tokens after 6144 or 30,720 cached tokens, and 8 sequences of 1024 new tokens after 1024 cached tokens.

The [softmax appendix](#appendix-softmax-other) has these results as tables of geometric means, and the same comparison for FP8 and NVFP4 KV caches and for page size 1.

**Comparison with Regular and Batch-Invariant Alternatives**

We compare with two alternatives. The first is the fastest non-batch-invariant FlashInfer backend. It shows what the guarantee costs. The second is vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`), which runs vLLM's own FlashAttention-2 kernel with the number of KV splits fixed to one. That disables the KV split.

![Bar chart of the softmax decode ratio on Vera Rubin NVL4 and GB300 for three models, with vLLM's FlashAttention-2 with one split and the fastest regular FlashInfer backend each over the FlashInfer batch-invariant mode.](/assets/imgs/rl-ready-attention/softmax-decode-bars.svg)

*Decode. Each grey or green bar is the geometric mean over the KV lengths. The appendix has the heat map of every shape.*

**Decode: 0.88x of the fastest regular backend at a batch size of 256, and 0.75x and 0.83x at batch sizes of 16 and 64.**

The ratio improves as a call has more work. Nemotron-3.5-Lightning is the furthest behind: on average, it is at 0.59x at a batch size of 16, 0.60x at 64, and 0.79x at 256. Its lowest results are at the shortest KV length (1024 keys). This model has 16 query rows per KV head, which is more than 8, so it uses the 128-row tile without the swap, which has a higher fixed cost per call. That cost shows most when a call has little work.

Qwen3-8B and Qwen3-30B-A3B are closer to the regular backends. Their decode tiles have 4 and 8 query rows, so our kernel swaps the MMA inputs and pads to 8 rows. Over all three batch sizes, Qwen3-8B is at 0.94x of the fastest regular backend on average, and Qwen3-30B-A3B is at 0.90x.

![Bar chart of the softmax prefill ratio on Vera Rubin NVL4 and GB300 for three models, with vLLM's FlashAttention-2 with one split and the fastest regular FlashInfer backend each over the FlashInfer batch-invariant mode.](/assets/imgs/rl-ready-attention/softmax-prefill-bars.svg)

*Prefill. Each grey or green bar is the geometric mean over the prefill shapes. The appendix has the heat map of every shape.*

**Prefill: 0.77x of the fastest regular backend on average.**

The three models are close to each other, at about 0.77x each. A single 1024-token sequence is close to parity.

**FlashInfer is faster than vLLM's batch-invariant mode in every case: 2.7x on average for decode and 3.5x for prefill.**

With one split, one CTA walks the whole KV length of a request. That is what makes it batch invariant, but it leaves most of the GPU idle at small batch sizes. Our kernels split the KV length into fixed-size chunks, so a long request can spread over many SMs and still give the same bits. The gap is largest at a batch size of 16, at 4.9x on average. At a batch size of 256, it is 1.8x.

These numbers are for v0.7.8. FlashInfer is moving toward calling cuDNN's batch-invariant attention kernels, which bring further performance gains.

### Linear Attention

**Key results**

- **Against other phase-consistent open-source kernels the class is faster in most cells**, by 2.9x to 18x against the default KDA path of zero-mismatch-rl. At one request it is level with the fastest phase-consistent GDN decode kernel and behind zero-mismatch-rl's FP32-state KDA decode kernels (0.81x to 0.89x). The vLLM Triton GDN decode kernel, which is not phase-consistent, is about 2x faster at one request.
- **Against FlashInfer's own regular kernels, which are not batch invariant, decode is where the guarantee costs the most.** At one request a batch-invariant step runs at 0.42x to 0.56x the speed of the regular kernel. From 64 requests, KDA at full head counts is 1.23x to 1.42x faster than the regular kernel. GDN stays behind (0.61x to 0.80x).
- **Prefill runs the same arithmetic as the regular operator, and what it loses is host time.** KDA prefill is 0.85x to 0.99x of the regular operator in kernel time and 0.29x to 0.86x by span, because a batch-invariant call spends a fixed host time between its launches that dominates short calls.
- **KDA multi-token verify is 1.7x to 1.8x faster than six single batch-invariant decode steps at one request.** The regular speculative path with a BF16 state is still faster in most cells.

Linear attention kernels are sized by the number of heads and the batch, not by a KV length, so we measure at the layer shapes of current models that use GDN or KDA. All of them use head dimension 128. The batch-invariant class is measured with an FP32 state, which the Qwen and Kimi configurations state and which we assume for GLM-5.3-Flash.

| Model | Layer | Heads per layer call | Speculative tokens |
| --- | --- | --- | --- |
| Qwen 4 (35B-A3B) | GDN | 16 key x 32 value | 3 (MTP head) |
| Qwen3.8 (27B, Flash-Next) | GDN | 16 key x 48 value | 3 (MTP head) |
| Kimi K3.1 Pro | KDA | 96; 12 per rank at tensor parallelism 8 | 5 (external drafter) |
| GLM-5.3-Flash | KDA | 64; 16 per rank at tensor parallelism 4 | 5 (MTP head) |

Shapes are read from the model configurations published on Hugging Face on 2026-12-07, and tensor-parallel layouts and speculative token counts from the vLLM recipes for those models. GLM-5.3 (non-Flash) has no linear attention layers and is not part of this section.

#### Comparison with Other Implementations

Several open-source projects now address numerical consistency for linear attention; the appendix has a [functional comparison](#appendix-linear-functional). We timed the ones whose kernels build for our hardware, at the same layer shapes and on the same GPU as FlashInfer. A bar is labelled **phase-consistent** when its decode and prefill return the same bits for the same tokens, and **not phase-consistent** when they are different kernels that agree only to a tolerance. We verified each label by comparing layer outputs bit for bit. The gray bars are FlashInfer's own regular kernels, which are not batch invariant, and show what the guarantee costs against the fastest path FlashInfer has without it.

Measurements are per layer call on one GPU, in kernel time: the sum of the durations of a call's kernels. The FlashInfer numbers, for the batch-invariant class and for the regular kernels, are measured on v0.7.8. Decode steps are replayed as CUDA graphs, as in part 1. Prefill calls run eagerly, so their kernel time leaves out the host time between launches, which the third "Key results" bullet gives for KDA. Ratios follow part 1's convention: **comparator latency / FI batch-invariant latency, so values above 1x favor the batch-invariant mode.** The numbers are from a GB300 system, the one on which every implementation we compare builds. The [linear attention appendix](#appendix-linear-methodology) has the timing procedure, the source revisions, and a heat map for every measured cell on Vera Rubin NVL72, Vera Rubin NVL4, GB300 and GB200.

The chart also shows the trade-off behind this design: a phase-consistent implementation has to choose one algorithm for both phases, shaped either like prefill or like decode. The two GDN paths of zero-mismatch-rl are a clear example. Its chunk replay keeps the chunkwise prefill arithmetic, so its prefill is close to ours and its decode step, which re-runs the open chunk, is several times slower. Its serial kernel keeps the per-token recurrence, so its decode step is close to ours and its prefill is many times slower.

![Geometric mean and range of the time ratio of other linear attention kernels against FlashInfer's batch-invariant class on GB300, per layer and phase: the batch-invariant class itself as the 1.00x reference bar, FlashInfer's regular kernels in gray, phase-consistent open-source paths in green, and the vLLM Triton kernels, which are not phase-consistent, in blue.](/assets/imgs/rl-ready-attention/linear-comparison-bars.svg)

*Each kernel's time / FlashInfer batch-invariant time, per layer call. The first bar of each panel is the FlashInfer batch-invariant class itself, at 1.00x; a shorter bar is a faster kernel and a longer bar a slower one. Each other bar is the geometric mean over 1 to 256 requests per decode step (or the prefill shapes of the appendix) and both layer shapes of the operator; the whisker spans the lowest and highest cell.*

The appendix has the comparison with FlashInfer's regular kernels [cell by cell](#appendix-linear-vs-regular), the chart [bar by bar](#appendix-linear-oss-bars), including where the class is behind, and what the timings cover. They are layer calls on random inputs on one node, not end-to-end serving numbers.

<a id="appendix-softmax-other"></a>

## Appendix: Softmax Attention Methodology and Full Results

**Methodology and software.** Each system is measured on one GPU: Vera Rubin NVL4 (SM107, 212 SMs) and GB300 (SM103, 152 SMs). The software is FlashInfer v0.7.8 in the vLLM 0.35.0 container, with PyTorch 2.14.0, CuTe DSL 4.8.1, cuDNN 9.26.0.51, and CUPTI Python 13.5.0. Planning and compilation happen before timing. Each sample is one CUDA graph replay of the call, with the L2 cache flushed before it and outside the measured time. The time of a call is the span from the start of its first kernel to the end of its last kernel, read with CUPTI, as in part 1. The order of the kernels under test is shuffled across three rounds of up to 50 samples each, and a cell is the median of the three round medians. Clocks are not locked. Every output is checked against an FP32 reference at every shape, and a kernel that fails the check is left out of that cell.

These tables use the same systems, timing, and columns as the softmax part of the Performance section. Each cell is the comparator latency over the batch-invariant latency, so values above 1x favor the FlashInfer batch-invariant mode. Each cell is the geometric mean over the shapes of its column.

In the table headers, FI is FlashInfer, BI is batch invariant, and FA2 is vLLM's FlashAttention-2 kernel. The tag [BI] or [non-BI] says whether the comparator is batch invariant.

**BF16 KV cache, page size 16.** These tables give the geometric means behind the Performance section, with two more shapes added: gpt-oss-20b (64 query heads, 8 KV heads, head dimension 64) and Qwen3.8-27B (24 query heads, 4 KV heads, head dimension 256). gpt-oss-20b uses a sliding window on half of its layers; we time its shape with full causal attention. The heat maps under the tables show every shape.

| Fastest FI regular [non-BI] / FI BI | Decode, batch size 16 | Decode, batch size 64 | Decode, batch size 256 | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Vera Rubin NVL4** | | | | |
| Qwen3-8B | 0.93x | 0.95x | 0.88x | 0.83x |
| Qwen3-30B-A3B | 0.83x | 1.06x | 0.87x | 0.84x |
| Nemotron-3.5-Lightning | 0.59x | 0.57x | 0.77x | 0.83x |
| gpt-oss-20b | 0.71x | 0.88x | 0.90x | 0.81x |
| Qwen3.8-27B | 0.86x | 1.07x | 0.98x | 0.57x |
| **GB300** | | | | |
| Qwen3-8B | 0.93x | 0.97x | 0.99x | 0.71x |
| Qwen3-30B-A3B | 0.73x | 0.95x | 0.98x | 0.71x |
| Nemotron-3.5-Lightning | 0.59x | 0.63x | 0.81x | 0.73x |
| gpt-oss-20b | 0.84x | 0.86x | 0.91x | 0.85x |
| Qwen3.8-27B | 0.78x | 0.93x | 0.93x | 0.62x |

| FA2 with one split [BI] / FI BI | Decode, batch size 16 | Decode, batch size 64 | Decode, batch size 256 | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Vera Rubin NVL4** | | | | |
| Qwen3-8B | 4.75x | 2.62x | 1.68x | 3.53x |
| Qwen3-30B-A3B | 6.13x | 2.79x | 1.98x | 3.57x |
| Nemotron-3.5-Lightning | 6.62x | 2.89x | 2.14x | 3.56x |
| gpt-oss-20b | 3.54x | 2.59x | 1.93x | 2.59x |
| Qwen3.8-27B | 4.16x | 2.11x | 1.48x | 2.27x |
| **GB300** | | | | |
| Qwen3-8B | 3.08x | 1.83x | 1.67x | 3.42x |
| Qwen3-30B-A3B | 4.24x | 1.82x | 1.86x | 3.41x |
| Nemotron-3.5-Lightning | 5.35x | 2.11x | 1.53x | 3.42x |
| gpt-oss-20b | 2.90x | 1.72x | 1.65x | 2.61x |
| Qwen3.8-27B | 2.96x | 1.38x | 1.25x | 2.43x |

<details markdown="1">
  <summary>Heat maps: every decode and prefill shape, against FlashInfer's regular backends and against FlashAttention-2 with one split</summary>

![Heat map of the softmax decode ratio on Vera Rubin NVL4 and GB300, fastest regular FlashInfer backend over the batch-invariant mode, for five model shapes, three batch sizes, and four KV lengths.](/assets/imgs/rl-ready-attention/softmax-decode-vs-regular-heatmap.svg)

*Decode: fastest FI regular backend / FI batch-invariant latency, per layer call. Columns are the KV length within each batch size.*

![Heat map of the softmax prefill ratio on Vera Rubin NVL4 and GB300, fastest regular FlashInfer backend over the batch-invariant mode, for five model shapes and nine prefill shapes.](/assets/imgs/rl-ready-attention/softmax-prefill-vs-regular-heatmap.svg)

*Prefill: fastest FI regular backend / FI batch-invariant latency, per layer call.*

![Heat map of the softmax decode ratio on Vera Rubin NVL4 and GB300, FlashAttention-2 with one split over the FlashInfer batch-invariant mode.](/assets/imgs/rl-ready-attention/softmax-decode-vs-fa2-heatmap.svg)

*Decode: FlashAttention-2 with one split / FI batch-invariant latency, per layer call.*

![Heat map of the softmax prefill ratio on Vera Rubin NVL4 and GB300, FlashAttention-2 with one split over the FlashInfer batch-invariant mode.](/assets/imgs/rl-ready-attention/softmax-prefill-vs-fa2-heatmap.svg)

*Prefill: FlashAttention-2 with one split / FI batch-invariant latency, per layer call.*

</details>

For every table, the comparator is the fastest regular backend that runs. Not every regular backend supports these cases. With an FP8 KV cache, `cute-dsl` does not run, `cudnn` runs only prefill (at head dimension 128, and on Vera Rubin NVL4 also at head dimension 64), and `trtllm-gen` runs only decode. With an NVFP4 KV cache, only `fa2` runs. At page size 1, `cute-dsl` and `trtllm-gen` do not run, and on Vera Rubin NVL4 `cudnn` is not included for decode at head dimension 128.

**FP8 (E4M3) KV cache, page size 16.** Prefill is 1.32x to 2.60x faster than the regular backends. Decode is slower (0.41x to 0.89x), with the lowest cells at head dimension 256.

| Fastest FI regular [non-BI] / FI BI | Decode, batch size 16 | Decode, batch size 64 | Decode, batch size 256 | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Vera Rubin NVL4** | | | | |
| Qwen3-8B | 0.85x | 0.68x | 0.69x | 1.53x |
| Qwen3-30B-A3B | 0.67x | 0.89x | 0.69x | 1.49x |
| Nemotron-3.5-Lightning | 0.62x | 0.79x | 0.71x | 1.50x |
| gpt-oss-20b | 0.75x | 0.68x | 0.69x | 1.93x |
| Qwen3.8-27B | 0.64x | 0.86x | 0.57x | 2.01x |
| **GB300** | | | | |
| Qwen3-8B | 0.74x | 0.73x | 0.73x | 1.35x |
| Qwen3-30B-A3B | 0.70x | 0.72x | 0.73x | 1.32x |
| Nemotron-3.5-Lightning | 0.65x | 0.63x | 0.71x | 1.32x |
| gpt-oss-20b | 0.65x | 0.70x | 0.70x | 2.60x |
| Qwen3.8-27B | 0.51x | 0.49x | 0.41x | 2.00x |

**Packed NVFP4 KV cache, page size 16.** The comparator is `fa2`, the only regular backend that runs. At head dimension 128, prefill is 2.0x to 2.1x faster and decode is at 0.84x to 1.11x. Decode is weaker at head dimension 64 (0.48x to 0.73x) and weakest at head dimension 256 (0.36x to 0.53x).

| Fastest FI regular [non-BI] / FI BI | Decode, batch size 16 | Decode, batch size 64 | Decode, batch size 256 | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Vera Rubin NVL4** | | | | |
| Qwen3-8B | 0.98x | 1.05x | 0.89x | 2.03x |
| Qwen3-30B-A3B | 1.06x | 1.11x | 0.96x | 2.04x |
| Nemotron-3.5-Lightning | 1.08x | 0.94x | 1.03x | 2.00x |
| gpt-oss-20b | 0.73x | 0.65x | 0.58x | 2.16x |
| Qwen3.8-27B | 0.48x | 0.53x | 0.36x | 1.17x |
| **GB300** | | | | |
| Qwen3-8B | 0.93x | 0.86x | 0.87x | 2.08x |
| Qwen3-30B-A3B | 0.97x | 0.84x | 0.94x | 2.07x |
| Nemotron-3.5-Lightning | 0.93x | 0.89x | 0.85x | 2.08x |
| gpt-oss-20b | 0.61x | 0.48x | 0.48x | 2.19x |
| Qwen3.8-27B | 0.51x | 0.46x | 0.44x | 1.42x |

**BF16 KV cache, page size 1.** With one key per page, every key needs its own page-table lookup. Our kernels take 1.1x to 4.9x of their page size 16 time. The regular backends that still run slow down as well, so some cells are closer to parity than at page size 16. At head dimension 128, the decode rows of the two systems have different comparators, because `cudnn` is not included on Vera Rubin NVL4. Use a larger page size where the serving framework allows it.

| Fastest FI regular [non-BI] / FI BI | Decode, batch size 16 | Decode, batch size 64 | Decode, batch size 256 | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Vera Rubin NVL4** | | | | |
| Qwen3-8B | 0.50x | 0.50x | 0.37x | 0.76x |
| Qwen3-30B-A3B | 0.55x | 0.51x | 0.41x | 0.75x |
| Nemotron-3.5-Lightning | 0.46x | 0.38x | 0.38x | 0.75x |
| gpt-oss-20b | 0.59x | 0.60x | 0.59x | 0.62x |
| Qwen3.8-27B | 0.26x | 0.41x | 0.33x | 1.06x |
| **GB300** | | | | |
| Qwen3-8B | 1.00x | 0.88x | 0.92x | 0.71x |
| Qwen3-30B-A3B | 0.62x | 0.86x | 0.97x | 0.71x |
| Nemotron-3.5-Lightning | 0.42x | 0.40x | 0.34x | 0.69x |
| gpt-oss-20b | 0.87x | 0.70x | 0.78x | 0.68x |
| Qwen3.8-27B | 0.65x | 0.89x | 0.99x | 0.85x |

<a id="appendix-linear-methodology"></a>

## Appendix: Linear Attention Methodology and Software

All linear attention numbers in the Performance section and in this appendix were measured on 2026-12-15 with FlashInfer v0.7.8 on one GPU of each system, with no other process on that GPU at the start or the end of a run.

| System | Architecture | SMs | NVIDIA driver |
| --- | --- | ---: | --- |
| Vera Rubin NVL72 | SM107 | 212 | 620.70.10 |
| Vera Rubin NVL4 | SM107 | 212 | 620.70.10 |
| GB300 | SM103 | 152 | 620.70.02 |
| GB200 | SM100 | 152 | 580.95.05 and 580.159.04 (two nodes) |

<details markdown="1">
  <summary>Exact software versions and source revisions</summary>

| Software | Measured version |
| --- | --- |
| CUDA compiler | 13.4.59 |
| PyTorch | 2.15.0+cu134 |
| CuTe DSL | 4.8.0 |
| Triton (for the vLLM kernels) | 3.9.0 |
| CuTe DSL and PyTorch for the zero-mismatch-rl FP32-state kernels | 4.8.1 (its pin), 2.14.0 |
| FlashInfer source | v0.7.8: branch `release-v0.7.8` at `d8ae394bbd0c11f6cb3ed3440cfc9e0d4da0774c` (tag `v0.7.8rc4`) |
| FlashInfer class fingerprints | `gdn-bf16-c64-8c2a86f63f97db0e`, `kda-bf16-c16-engine-f322c8575472a18a` (a hash of the class sources, the same on the four systems; output bits are guaranteed per GPU architecture) |
| vLLM source | `590ba965f9552ed70e3e3c7af075d48c0ce89798` |
| SkyRL source | `0c1a0f02cd5726ffe28f41cb8f1e75f14c573a95` |
| zero-mismatch-rl, Kimi K3.1 branch (KDA) | `7ab5900e2f3e2b36007207a965418ecd94a7a633` |
| zero-mismatch-rl, Qwen 4 branch (GDN) | `6ec3346961e5d6cc4e5bbdafce75b7fcc1a96a48` |
| IsoExec source | `3f5bfef6dcfea9020d20461968a427e167d931e6` |
| Together xorl-sglang source | `3da1ec32b8f2eeeac13b8463495170e0227fcd1f` |
| SGLang source | `995f4357f461b4cdb4f8c2b7668cd09849ed1174` |

</details>

The functional comparison table was read from these revisions; the rows marked "measured" were also executed. The batch-invariant test suites of the measured FlashInfer tree were run on each system (GDN: 236 passed, 3 skipped; KDA at 96, 64, 16 and 12 heads: 385 passed, 1 skipped).

**Timing.** Every figure is kernel time from CUPTI activity records (the sum of a call's kernel durations) unless it is labelled as span (first kernel start to last kernel end). The L2 cache is made cold before each timed call by sweeping a buffer larger than the cache, outside the measurement. Decode steps are replayed as CUDA graphs and reported as the average over a whole chunk (64 steps for GDN, 16 for KDA), which includes the step that completes the chunk and writes the state. Prefill is the median over repeated calls (for KDA with the state reset between them). Compilation and first-use setup happen before timing. Clocks are not locked.

**FlashInfer against its regular kernels.** Decode and prefill use the benchmarks that ship in the FlashInfer tree (`benchmarks/bench_batch_invariant_gdn.py`, `benchmarks/bench_batch_invariant_recurrent_kda.py`); the verify comparison uses a separate script with the same timing method. Decode ratios are the geometric mean of the two orders in which the two kernels were timed. The regular decode comparator is the per-token decode kernel timed alone (for GDN, the BF16-state kernel); for KDA the benchmark takes the fastest regular kernel per cell, which is the BF16-state kernel, in its batched or packed input form, in all but a few 12-head cells. The regular prefill comparator is the same operator without `batch_invariant`, with its default route selection. In the heat maps, GDN prefill is reported as span and KDA prefill both as kernel time and as span. The multi-token verify comparison times one verify round of 1 + 5 tokens with a mixed number of accepted tokens per request against six single batch-invariant steps and against the regular operator called with the same speculative tokens.

<a id="appendix-linear-vs-regular"></a>

### Batch-Invariant Against FlashInfer's Regular Kernels, Cell by Cell

The chart in the Performance section gives one range per layer and phase on GB300. The two collapsed blocks below have every measured cell: first Vera Rubin NVL4 with a discussion, then all four systems. In the heat maps, rows are layer shapes, columns are batch sizes or prefill shapes, and green cells are above 1x, where the batch-invariant class is faster.

<details markdown="1">
  <summary>Heat maps and discussion: batch-invariant against regular FlashInfer kernels on Vera Rubin NVL4 (decode, prefill, verify)</summary>

These heat maps are from Vera Rubin NVL4. The regular decode comparator is the regular per-token decode kernel (for KDA, the fastest of its variants per cell), which in almost every cell stores the state in BF16. The batch-invariant class always stores FP32. The regular prefill comparator is the regular operator with its default route selection (`auto`).

**Decode: slower at small batches, faster for KDA at large ones.**

![Heat map of the decode step latency ratio on Vera Rubin NVL4, regular FlashInfer kernel over the batch-invariant class, for two GDN and four KDA layer shapes from 1 to 256 requests.](/assets/imgs/rl-ready-attention/linear-decode-vs-regular.svg)

*Decode: FI regular / FI batch invariant kernel time, per layer call. The batch-invariant time is the average over a whole chunk, including the step that completes the chunk and writes the state. The two bottom rows are one rank of a tensor-parallel KDA deployment.*

At one request both kernels are bound by fixed latency, and the batch-invariant step has more dependent stages than a rank-1 update: 4.5 to 5.6 microseconds per layer call against 2.3 to 3.0 (0.44x to 0.63x). This is the most the guarantee costs against the regular kernels. At 8 to 16 requests the ratio is 0.55x to 0.88x.

As the batch grows the cost shifts to memory traffic, which favors the class. The regular kernel reads and writes every request's whole state on every token, and the class writes the state once per chunk. For KDA (16-token chunks) at the full head counts of Kimi K3.1 and GLM-5.3-Flash, the class is 1.15x to 1.38x faster from 64 requests.

Two cases stay behind. GDN's chunk is 64 tokens, so each step reads more cached rows, and its ratio stays at 0.69x to 0.86x from 64 requests. One rank of a tensor-parallel KDA deployment has fewer heads per call: with 16 heads the class passes the regular kernel only at 256 requests (1.14x), and with 12 heads it stays behind across the sweep (0.58x to 0.89x).

**Prefill: close on a busy GPU, behind on a single long sequence and on short KDA calls.**

![Heat maps of the prefill ratio on Vera Rubin NVL4, regular FlashInfer operator over the batch-invariant class: GDN as span, and KDA both as kernel time and as span.](/assets/imgs/rl-ready-attention/linear-prefill-vs-regular.svg)

*Prefill, sequences x tokens: FI regular (`auto`) / FI batch invariant. Top to bottom: GDN (span), KDA (kernel time), KDA (span).*

The class is the regular chunkwise kernel with its choices pinned, so the arithmetic costs the same. The differences come from route selection in the regular operator and from host work per call in the batch-invariant mode.

- *GDN (span).* The ratio is 0.65x to 1.33x. The regular operator can split a single long sequence across idle SMs, and the class cannot. The class is therefore behind for one 16,384-token sequence (0.65x to 0.79x). For one 1024-token sequence, where there is little to split, it is ahead (1.29x to 1.33x). With four sequences the ratio is 0.71x to 0.95x and rises with length, as the mode's per-call host work is spread over more tokens.
- *KDA (kernel time).* From 8 sequences at full head counts the class is within 6% of the regular operator (0.94x to 0.98x). For a single 1024-token sequence it is at 0.74x to 0.91x (0.63x at 12 heads), again because the regular operator can use idle SMs.
- *KDA (span).* A batch-invariant KDA prefill call currently spends about 180 to 210 microseconds of host time between its launches. This is bookkeeping and not arithmetic. It dominates short calls (0.34x to 0.35x for one 1024-token sequence) and fades on large ones (0.84x to 0.88x at 64 sequences and full head counts, 0.59x at 12 heads).

**Multi-token verify (KDA): cheaper than single batch-invariant steps, and ahead of the regular path only against an FP32 state.**

![Heat maps of the KDA multi-token verify on Vera Rubin NVL4: the verify round against six batch-invariant decode steps and against the regular speculative decode on an FP32 and on a BF16 state.](/assets/imgs/rl-ready-attention/linear-kda-verify-ratios.svg)

*KDA verify of 1 + 5 tokens per request: comparator kernel time / verify round kernel time. Left to right: against six batch-invariant decode steps, against the regular speculative decode on an FP32 state, and on a BF16 state.*

A verify round returns the same bits as six single batch-invariant decode steps. It is about 1.9x faster than those six steps at one request, and 0.98x to 1.36x at larger batches. Against FlashInfer's regular speculative decode, which is not batch invariant, the result depends on the state the regular path keeps. With an FP32 state the verify round is 1.64x to 2.21x faster from 8 requests at 64 and 96 heads and from 64 requests at 16 heads, and 0.81x to 1.20x below that. With a BF16 state the regular path is faster in most cells (0.55x to 1.19x).

The Blackwell systems in the next block follow the same pattern for decode, KDA prefill and verify, with lower ratios in some cells. GDN prefill of a single sequence differs by layer shape there.

</details>

<details markdown="1">
  <summary>Heat maps: batch-invariant against regular FlashInfer kernels on all four systems (decode, prefill, verify, absolute latency)</summary>

![Heat map of the decode step ratio for every layer shape, batch size and system, including one tensor-parallel rank of the KDA models.](/assets/imgs/rl-ready-attention/linear-decode-vs-regular-heatmap.svg)

*Decode: FI regular / FI batch invariant. The two bottom rows of each panel are one rank of a tensor-parallel KDA deployment.*

![Heat map of the GDN prefill time ratio, regular FlashInfer operator over the batch-invariant class, by prefill shape and system.](/assets/imgs/rl-ready-attention/linear-gdn-prefill-vs-regular-heatmap.svg)

*GDN prefill, sequences x tokens: FI regular (`auto`) / FI batch invariant, span.*

![Heat maps of the KDA prefill ratio, regular FlashInfer operator over the batch-invariant class, as kernel time and as span.](/assets/imgs/rl-ready-attention/linear-kda-prefill-vs-regular-heatmap.svg)

*KDA prefill, sequences x tokens: FI regular (`auto`) / FI batch invariant.*

![Heat maps of the KDA verify round against six batch-invariant decode steps and against the regular speculative decode on an FP32 and on a BF16 state, on all four systems.](/assets/imgs/rl-ready-attention/linear-kda-verify-ratios-all.svg)

*KDA verify of 1 + 5 tokens per request: comparator kernel time / verify round kernel time.*

![Heat map of the decode step latency per layer call in microseconds, batch-invariant and regular kernels, for every layer shape, batch size and system.](/assets/imgs/rl-ready-attention/linear-decode-latency-heatmap.svg)

*Absolute decode latency per layer call, in microseconds, for the batch-invariant class and the regular kernel it is compared with.*

</details>

<a id="appendix-linear-functional"></a>

### Functional Comparison of Open-Source Implementations

The table summarizes what each one provides for GDN and KDA at the source revisions listed above. "Stated" means the project documents or tests the property and we did not run it; "read" means we concluded it from the source without running it; "measured" means we executed its kernels at the layer level on the systems above and compared outputs bit for bit, as described under "Guarantee checks" below; a cell without a label was read from the source and not run. A measured cell is a statement about those kernels at the shapes we ran, not about a served model.

| Implementation | Layers | Run-to-run deterministic and batch invariant | Prefill == chunked prefill == decode, bit for bit | Exact multi-token verify with rollback | Training-side forward | GPU architectures of the exact mode |
| --- | --- | --- | --- | --- | --- | --- |
| **FlashInfer `batch_invariant=True`** (this post) | GDN, KDA | Yes (measured) | Yes (measured) | KDA: yes (class tests). GDN: no | Same class, stateless call; no backward | SM100, SM103, SM107 |
| vLLM (upstream) | GDN, KDA | No exact mode for linear attention; the batch-invariance switch does not reach these layers. The Triton GDN kernels were equal run to run and across batch sizes in our checks | No (measured for the Triton GDN kernels); decode and prefill use different kernels and are compared with tolerances | Speculative decoding supported, without an exactness claim | n/a (inference engine) | n/a |
| SGLang (upstream), deterministic inference | GDN, KDA | Server-level deterministic mode; for linear attention it selects the Triton prefill | No such mode (read) | Speculative decoding supported, without an exactness claim | n/a (inference engine) | n/a |
| Inferact zero-mismatch-rl, Kimi K3.1 | KDA | Yes (measured) | Yes (measured) | Not supported in the served mode (raises an error); a separate FP32-state kernel package with exact multi-token decode is published but not called by the model (its prefill and decode: measured) | Rollout prefill engine as forward; backward from a reference implementation | SM100, SM103 |
| Inferact zero-mismatch-rl, Qwen 4 | GDN | Yes (measured) | Yes (measured); built on FlashInfer's chunked GDN prefill kernel with a partial-chunk replay for decode | Yes for 3 draft tokens (stated) | Same FlashInfer prefill call as forward; backward from a reference implementation | SM10.x through FlashInfer's kernel; a serial kernel elsewhere |
| IsoExec | GDN; KDA for GLM-5.3-Flash | Yes (measured on SM100) | Yes (measured on SM100); chunked prefill split anywhere | Not supported (GDN, raises an error); not implemented (KDA) | Same kernels as forward; backward from the reference implementation (GDN), own backward (KDA) | GDN: SM90 and SM100 builds. KDA: SM100 |
| Together xorl-sglang, `--rl-on-policy-target xorl` | GDN | Yes (stated) | Yes for continuation at 64-token boundaries (stated) | Not supported (raises an error) | Trainer's own chunked prefill, which serving copies | Not restricted by the mode itself. From reading the source (not run), the attention backend it selects does not accept this model's head width on SM100, so we expect the mode to run on Hopper as published |
| SkyRL (upstream) | GDN | Uses stock vLLM's Triton path | No; its recipes handle the mismatch with truncated importance sampling | Recipe exists, without an exactness claim | The trainer's own forward, not pinned to the rollout's kernels | n/a |

The projects that keep a chunkwise prefill and still reach bit-exact decode arrive at the same structure: an FP32 state at chunk boundaries plus the open chunk kept on the side. They differ in how a decode step produces its row, from replaying the open chunk through the prefill kernel to computing only the new row. The other route to exactness, which several of them also ship, is a per-token FP32 recurrence for both phases, which needs no open chunk and gives up the chunkwise prefill's speed.

**Guarantee checks.** For every executed implementation we compared BF16 layer outputs bit for bit on random inputs. FlashInfer's two classes, the zero-mismatch-rl kernels (its FP32-state KDA kernels included) and, on GB200, IsoExec had zero differing rows in every check. The vLLM Triton kernels, GDN and KDA, were equal run to run and across the batch sizes tried, and differed between decode and prefill in every row; vLLM makes no exactness claim for these kernels. These checks cover the listed shapes on random inputs and are not a proof for other shapes; whole-model equality of other projects was not tested.

<details markdown="1">
  <summary>Which bit-for-bit checks we ran on each implementation</summary>

For every executed implementation we compared BF16 layer outputs bit for bit on random inputs. For GDN: repeated runs; batch 1 against batch 8; a sequence alone against the same sequence inside a batch and in a reordered batch; decode steps against prefill (up to 200 steps, replayed as a graph and called eagerly); a prefill cut at token 100 and at token 128 against one call; and a prefill handed off to decode. For KDA: repeated prefill; a sequence alone against inside a batch, for prefill and for decode; and decode steps against prefill (48 or 80 steps, replayed as a graph and called eagerly). FlashInfer's two classes, the zero-mismatch-rl kernels and, on GB200, IsoExec had zero differing rows in every check. The vLLM Triton kernels were equal run to run and across the batch sizes tried, and differed between decode and prefill in every row. For the vLLM Triton kernels with the FP32 state, a prefill cut on the 64-token grid equalled one call and a cut off the grid did not; with a BF16 state the cut on the grid differed as well. vLLM makes no exactness claim for these kernels. These checks cover the listed shapes on random inputs and are not a proof for other shapes; whole-model equality of other projects was not tested.

</details>

<a id="appendix-linear-oss-bars"></a>

<details markdown="1">
  <summary>The open-source comparison chart, bar by bar</summary>

Ratios are the other implementation's kernel time over FlashInfer's batch-invariant kernel time on GB300; above 1x FlashInfer is faster.

**KDA.** zero-mismatch-rl publishes two phase-consistent KDA implementations for Kimi K3.1, and we timed both.

- *The chunk engine*, which its batch-invariant route in vLLM calls. It takes 2.8x to 7.8x our kernel time per decode step and 6x to 18x in prefill at 96 and 64 heads, across its two chunk settings (2.9x to 7.8x and 8.1x to 18x for its default, 16-token chunks). We did not investigate where the difference comes from.
- *The FP32-state kernels*, a newer package that runs the same per-token FP32 program in prefill and decode. It is not the default and is not yet called by the model, and it is the faster of the two. Its decode step is faster than ours at one request (0.81x to 0.89x) and takes 1.2x to 1.9x our kernel time from 8 requests. At the head count of a single tensor-parallel rank (12 or 16 heads) it stays ahead up to 8 requests (0.66x to 0.90x) and is level at 16. Its prefill takes 3.2x to 6.4x our kernel time; at 96 heads its call for 64 sequences of 1024 tokens failed with an argument range error, so that cell is missing. It is a different floating-point function from its chunk engine and from ours.

Both are published for Kimi K3.1. We also ran them at 64 heads, GLM-5.3-Flash's head count; that is the same code at another shape and not a GLM implementation.

**GDN.** zero-mismatch-rl has two phase-consistent GDN paths.

- *Chunk replay*, the path it selects on these GPUs, re-runs the open chunk through the prefill kernel on every decode step. It takes 3.8x to 5.8x our kernel time per step. In prefill it calls FlashInfer's own chunkwise kernel for the full chunks, so the two are within 10% on sequences of 4096 tokens and more (0.94x to 1.10x), and it takes 1.4x to 2.1x our kernel time on 1024-token sequences.
- *Serial*, which runs the recurrence one token at a time. At one request it is level with our decode step (0.94x to 0.99x), and on Vera Rubin it is faster than ours (0.86x to 0.87x). From 8 requests it takes 1.8x to 3.0x our kernel time. In prefill, where a serial recurrence does not use the tensor cores, it takes 7.6x to 26x.

**vLLM Triton (not phase-consistent).** The Triton GDN and KDA kernels of upstream vLLM are shown for reference and are not a like-for-like comparison: vLLM does not claim exactness for them, the decode kernel is a single rank-1 update, and its output differed from prefill in every row we compared. For GDN: at one request the decode kernel is about twice as fast as our step (0.52x to 0.59x). It is close to level at 8 requests (0.96x to 1.22x) and takes 1.2x to 1.7x our kernel time from 16. Its prefill path, which SkyRL's recipe selects, takes 2.0x to 6.0x our kernel time. For KDA, the Triton decode call takes 1.2x to 2.1x our kernel time and the Triton prefill 2.8x to 5.9x. The Triton KDA kernels are what vLLM runs when they are selected; from reading the source (not run), its defaults for Kimi K3 on these GPUs are FlashKDA for prefill and a compiled decode kernel, which we did not time.

There is no separate SGLang bar. From reading its source (not run), upstream SGLang has no exact mode for these layers: it calls FlashInfer's regular GDN and KDA kernels, which the comparison against FlashInfer's regular kernels in the Performance section covers, or its own copy of the same Triton kernel family that vLLM uses.

</details>

**What these timings do and do not cover.**

- **Kernel time against span.** The ratios against other projects in the chart are kernel time. By span, which includes the host time FlashInfer's batch-invariant prefill spends between its kernels, FlashInfer's GDN prefill is 1.3x to 9.3x faster than the chunk-replay path and 1.5x to 5.2x faster than the Triton path, and its KDA prefill 2.3x to 17x faster than the zero-mismatch-rl chunk engine at 96 and 64 heads. Against the FP32-state kernels, which run a prepared plan with little host work, the KDA prefill span ratio is 0.7x to 5.3x: they are ahead on a single 1024-token sequence at 64 heads and behind on larger calls.
- **IsoExec.** It also has phase-consistent GDN and KDA kernels, builds for SM90 and SM100 only, and does not load on GB300 or Vera Rubin. On a GB200 system its GDN decode step was level with ours at one request (0.99x) and took 1.1x to 1.5x our kernel time from 8 requests, its GDN prefill took 1.5x to 4.2x, and its KDA layer 2.1x to 2.3x per decode step and 2.5x to 5.4x in prefill at 64 heads (1.1x to 5.2x at 16 heads). Its prefill has little host time between launches, so by span it is ahead of ours on short calls and behind on large ones (0.3x to 3.5x for GDN, 0.4x to 4.7x for KDA; indicative only, because span includes host time and IsoExec ran in the Python and PyTorch versions it pins).
- **Scope.** These are layer calls on random inputs on one node, not end-to-end serving numbers, and whole-model equality of the other projects was not tested. The gray bars come from the benchmarks in the FlashInfer tree, and the green and blue bars from a separate comparison harness. Each bar is a ratio against the batch-invariant class timed in the same harness. The two harnesses time individual batch-invariant decode cells up to about 20% apart, so a blue bar should not be divided by a green or gray one.

<details markdown="1">
  <summary>How each open-source implementation was built, called and timed</summary>

**Timing the other implementations.** Every side runs on the same GPU of the same node in alternating fresh processes, once with FlashInfer first and once with the order reversed; a cell is the arithmetic mean of the two orders. In kernel time the two orders agree within about 1% in almost every cell; the first-start-to-last-end cells include host time and vary by up to tens of percent between orders. All sides receive the same random BF16 inputs at head dimension 128 and an FP32 state unless the path defines otherwise. Each implementation is built with its own build flags and called with the arguments its own layer code passes:

- **vLLM** (and SkyRL, which passes `gdn_prefill_backend="triton"` to stock vLLM): the Triton kernels are loaded unmodified from the source tree, with Triton's shipped autotuning. Decode is the fused recurrent decode kernel; prefill is the preparation kernel plus the chunkwise kernels plus the state gather and scatter of the layer. Both were run with an FP32 state, which is what these models configure. SkyRL's recipe selects the Triton backend for prefill.
- **zero-mismatch-rl, KDA**: its decode and mixed prefill entry points under both of its contracts (16-token chunks, the default, and 64-token chunks), built with its own compiler flags for SM100 and SM103.
- **zero-mismatch-rl, FP32-state KDA kernels** (GB300 only, measured in a separate job with its own FlashInfer runs): the package's prepared decode plan for one token per request and its prepared prefill plan on a slot-indexed FP32 pool, with the prefill workspace limit raised from its default. The package pins CuTe DSL 4.8.1, so it ran in its own Python 3.12 environment with PyTorch 2.14.0; kernel times are comparable with the other sides, host-side times are not.
- **vLLM Triton KDA kernels** (GB300 only, same job): the packed decode kernel and the chunk prefill with its state gather and scatter and the output copy, called as the Kimi K3 layer calls them when the Triton backends are selected, with an FP32 state.
- **zero-mismatch-rl, GDN**: the chunk-replay path it selects on SM10x GPUs when batch invariance is enabled, and its serial recurrence kernel. The branch contains changed files and no runnable server, so the kernels were driven standalone with the arguments of its layer. The chunk-replay path calls FlashInfer's chunked GDN prefill; here that resolved to the FlashInfer commit above, and its pool was sized to the batch where its default of 128 slots was too small.
- **IsoExec**: built unmodified with its own loader, in the Python and PyTorch versions it pins (Python 3.12, PyTorch 2.14 for CUDA 13.0; its host-side times are therefore not comparable with the others; its kernel times are, with the caveat that it is built with an older CUDA toolchain). It builds for SM90 and SM100 and has no SM103 or SM107 target: its kernels do not load on GB300 or Vera Rubin, and the numbers quoted for it in the main text are from GB200. Its KDA is the GLM-5.3-Flash layer and was run at 64 and 16 heads.
- **Together xorl-sglang** and **upstream SGLang** were read and not executed.

What a timed call contains differs by implementation: FlashInfer's GDN call includes key and query normalization and takes gate values; the chunk-replay path takes both precomputed; the serial kernel, the Triton decode kernel and IsoExec include both.

</details>

<details markdown="1">
  <summary>Heat maps: open-source comparison for every measured cell on GB300</summary>

Kernel time ratios, other implementation / FlashInfer batch invariant:

![Heat map of the KDA decode step ratio against the zero-mismatch-rl kernels on GB300, by layer shape and batch size.](/assets/imgs/rl-ready-attention/linear-oss-kda-decode.svg)

*KDA decode, by requests in the step.*

![Heat map of the KDA prefill kernel time ratio against the zero-mismatch-rl kernels on GB300, by layer shape and prefill shape.](/assets/imgs/rl-ready-attention/linear-oss-kda-prefill.svg)

*KDA prefill, sequences x tokens.*

![Heat map of the GDN decode step ratio against the other implementations on GB300, by layer shape and batch size.](/assets/imgs/rl-ready-attention/linear-oss-gdn-decode.svg)

*GDN decode, by requests in the step.*

![Heat map of the GDN prefill kernel time ratio against the other implementations on GB300, by layer shape and prefill shape.](/assets/imgs/rl-ready-attention/linear-oss-gdn-prefill.svg)

*GDN prefill, sequences x tokens.*

</details>

<a id="appendix-linear-approaches"></a>

## Appendix: Other Approaches We Tried for Linear Attention

The design described in the main text was preceded by several others. The rule that shaped the work follows from part 1's numerical classes: **a change is allowed only if it is a placement.** Who computes what, where, and when may change. What is reduced, in which order and with which instruction may not. A change that alters bits defines a different class.

In the order we built them, the approaches were:

1. **Replay.** Keep the boundary state and the raw inputs of the open chunk, and re-run the prefill kernel on the partial chunk at every decode step. It is bit-exact by construction and remains our correctness oracle. It is also impractically slow, because nearly every row it computes was computed before.
2. **A single-row version of the prefill pipeline.** Keep the prefill's `tcgen05` stages and remove the work row `p` does not need. Each stage has a fixed issue and read-out latency that does not shrink with the problem, and a row needs a chain of dependent stages, so the step stayed several times slower than a regular decode step regardless of how little arithmetic was left in it.
3. **The decode recurrence as the class.** Make the per-token kernel the definition and run prefill as a loop over tokens. Decode is then free, and prefill loses the tensor cores entirely: a scalar reduction and a full-state rounding per token cannot be moved onto them without changing bits. Long prompts became slower by an order of magnitude.
4. **Exact context parallelism.** Cut a long sequence into fixed pieces, summarize each piece, and compose the summaries in a fixed order. This is deterministic and batch invariant, but it rounds differently from the unsplit chunkwise kernel, so a stepped decode cannot reproduce it, and the summary pass costs about as much as the work it parallelizes.
5. **Rows from registers** (shipped). Rebuild the decode row as a kernel that keeps its operands in registers and issues every product as `mma.sync` against cached rows. No tensor memory, no stage pipeline, one launch. This removed the latency floor of approach 2 and left a kernel bound by the bytes it reads: the state, as in a regular decode step, plus the open chunk's cached rows.
6. **New arithmetic designed for both phases.** We built two further classes whose in-chunk solve is an FP32 forward substitution in a fixed order, so prefill and decode are literally the same instruction sequence. Their decode is close to a regular decode step. Their prefill is bound by shared-memory throughput for the substitution and stays well below the chunkwise kernel on long prompts. Both remain experimental.

The [figure in the main text](#linear-one-algorithm) shows the six side by side, and the section around it describes the design we kept, which is approach 5.

After the class was fixed, the remaining gains were placements: the multi-token form of the decode step (one launch where a loop of steps used many), a one-call ragged prefill that defers building the tail's cached rows, and smaller changes to when the step issues its loads. The step is bound by the bytes it has to read.
