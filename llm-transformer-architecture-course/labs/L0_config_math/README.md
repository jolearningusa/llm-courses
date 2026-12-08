# Lab L0: what a config.json implies

Used with decks 01, 05 and 06. CPU only, standard library only.

For the supported model layouts, a model's `config.json` supplies dimensions for parameter
counting, a training-compute estimate and a KV-cache storage estimate. This lab checks parameter
counts against released checkpoints; compute and cache figures depend on assumptions below.

## Files

- `config_math.py`: loads a config (GPT-2 or the Llama family: Llama, Mistral, Qwen2) and computes parameters
  by component, KV-cache bytes per token and the 6ND training-compute estimate.
- `configs/`: five released configs, copied from the model repositories on Hugging Face on 2026-11-01
  (`openai-community/gpt2`, `NousResearch/Llama-2-7b-hf` and `NousResearch/Meta-Llama-3-8B` as ungated
  copies of Meta's files, `mistralai/Mistral-7B-v0.1`, `Qwen/Qwen2.5-7B`). Fields the lab does not use,
  such as `transformers_version`, were dropped.
- `test_config_math.py`: the checks.

## Run

```bash
python config_math.py configs/*.json
python config_math.py configs/llama-3-8b.json --tokens 15e12   # adds 6ND and tokens per parameter
python -m unittest test_config_math.py
```

## Worked memory budget: one token, one sequence, one batch

`KV/token` counts the K and V values stored across **all layers for one sequence token**.
The CLI assumes two bytes per value. It uses KV heads, not query heads: grouped-query
attention shares K and V within each query-head group.

At a shared retained length of 4,096 tokens, the bundled configs give:

| Quantity | Llama 2 7B | Llama 3 8B |
| --- | --- | --- |
| Layers / query heads / KV heads / head dimension | 32 / 32 / 32 / 128 | 32 / 32 / 8 / 128 |
| Bytes per token: `2 * layers * kv_heads * head_dim * 2` | 524,288 (512 KiB) | 131,072 (128 KiB) |
| One sequence: bytes per token × 4,096 | 2 GiB | 0.5 GiB |
| Four independent sequences, each retaining 4,096 tokens | 8 GiB | 2 GiB |

Run this from the lab directory to reproduce the arithmetic without downloading weights:

```python
from config_math import kv_bytes_per_token, load

length, batch = 4096, 4
for name in ("llama-2-7b", "llama-3-8b"):
    arch = load(f"configs/{name}.json")
    per_token = kv_bytes_per_token(arch, bytes_per_value=2)
    per_sequence = per_token * length
    print(name, per_token, per_sequence / 2**30,
          batch * per_sequence / 2**30)
# llama-2-7b 524288 2.0 8.0
# llama-3-8b 131072 0.5 2.0
```

The factor of four is a storage ratio for these configs at equal retained length and dtype;
it is not a measured speedup. `KiB = 2**10` bytes and `GiB = 2**30` bytes.
For unequal sequence lengths without sharing, sum the retained lengths instead of multiplying
one length by batch size. Include generated tokens as well as prompt tokens.

This is an unsharded, dense retained-cache estimate. It excludes model weights, activations,
workspaces, allocator/block overhead and cache metadata. Window eviction, prefix sharing,
cache quantization and placement across devices require runtime-specific accounting. The CLI's
`KV@ctx` uses the config maximum unless `--context` is supplied; that number is neither
measured peak memory nor proof that the runtime retains the entire window. A lower cache
estimate alone does not establish that a model fits on a device.

**Check your understanding.** Predict the four-sequence Llama 3 result if each retained
length doubles to 8,192, then if storage becomes four bytes per value. Answers: 4 GiB,
then 8 GiB, for the same dense-cache assumptions. Use `bytes_per_value=4` in the Python
helper for the latter; the CLI has no dtype flag. Submit the formula, units and excluded
memory categories alongside your answer.

### Training compute is also an estimate

The CLI's `--tokens` row uses `6 * params(arch)["total"] * tokens` and reports FLOPs,
not seconds. Kaplan et al.'s §2.1 uses non-embedding parameters and drops a context-dependent
attention term in its approximation. This lab's total-parameter convention therefore differs;
state which parameter count you use when comparing estimates. Neither convention measures
hardware throughput, communication or recomputation overhead.

Reading checked 2026-12-05: Ainslie et al., [GQA v3, §2.2](https://arxiv.org/html/2305.13245v3#S2.SS2),
and Kaplan et al., [Scaling Laws v1, §2.1](https://arxiv.org/html/2001.08361v1#S2.SS1).
The worked byte counts are original arithmetic on the bundled configs, not paper benchmarks;
see the [bibliography](../../references/bibliography.md).

## Tasks

1. Read `params()`. For each line, name the weight matrix it counts and the deck that introduced it
   (attention projections in deck 01, tied embeddings in deck 02, the SwiGLU gate in deck 18).
2. Explain why GPT-2 has a `positions` term and the Llama family does not.
3. Llama 2 7B and Llama 3 8B have the same width and depth. Account for the 1.29B difference in total
   parameters: how much comes from the vocabulary, and how much from the FFN width (11,008 against 14,336)?
4. The KV cache per token is 2 × layers × KV heads × head dimension × bytes. Compute it for each config at
   its maximum context. Why is Llama 3 8B's cache a quarter of Llama 2 7B's per token?
5. Add a config of your choice from a model card (or write one for GPT-3 175B from deck 05) and check your
   total against the published parameter count.

## Checks

The computed totals must equal the parameter counts of the released weights. Qwen2.5-7B's model card gives
7.61B total and 6.53B non-embedding parameters, which the test also checks.
