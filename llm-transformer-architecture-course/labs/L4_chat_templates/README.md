# Lab L4: chat templates and packing masks

Used with deck 11. CPU only, NumPy only.

`chat.py` renders a conversation into the single text stream a decoder reads, using two real formats
written out by hand: Llama 3 Instruct (header tokens and `<|eot_id|>`) and Qwen2.5 Instruct (ChatML-style
`<|im_start|>` / `<|im_end|>`, with a default system message). It then builds the training-side masks:
document ids for packed sequences, the document mask Llama 3 uses to stop attention across packed
documents, position ids that restart per document, and a loss mask over assistant replies only.

## Run

```bash
python -m unittest test_chat.py
```

## Worked packing check: causality and document isolation

For task 4, pack documents of lengths 5, 3 and 8 into one 16-position row. In this
lab's Boolean masks, **True means an allowed query-key pair**; rows are queries and
columns are keys. Document IDs are 0, 1 and 2. A causal mask blocks future keys but still permits earlier documents.
The document mask additionally requires matching document IDs.

| Mask | Allowed pairs, including the diagonal |
| --- | --- |
| Plain causal | `16 * 17 / 2 = 136` |
| Causal and same-document | `5 * 6 / 2 + 3 * 4 / 2 + 8 * 9 / 2 = 57` |
| Cross-document pairs removed | `136 - 57 = 79` |

Equivalently, the second document loses `3 * 5 = 15` earlier-document pairs and
the third loses `8 * (5 + 3) = 64`. Earlier documents could not see later ones under
the causal mask in the first place; do not double this count.

Run from the lab directory with NumPy installed:

```python
import numpy as np
from chat import pack, causal_mask, document_mask, positions_restart

lengths = [5, 3, 8]
doc_ids = pack(lengths)
causal = causal_mask(len(doc_ids))
isolated = document_mask(doc_ids)
positions = positions_restart(doc_ids)
assert (int(causal.sum()), int(isolated.sum())) == (136, 57)
assert int((causal & ~isolated).sum()) == 79
assert causal[5, 4] and not isolated[5, 4]  # first query of document 1
assert isolated[5, 5] and not isolated[5, 6]  # itself allowed, future blocked
np.testing.assert_array_equal(positions, [0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7])

# Constructed scalar values; equal scores make each allowed key equally weighted.
values = np.repeat([10., 100., 1000.], lengths)
def uniform_attention(mask):
    return (mask * values[None, :]).sum(axis=1) / mask.sum(axis=1)
plain, blocked = uniform_attention(causal), uniform_attention(isolated)
print("pairs:", int(causal.sum()), int(isolated.sum()), "removed:", 79)
print("first query of document 2:", plain[8], blocked[8])
np.testing.assert_allclose([plain[8], blocked[8]], [150., 1000.])
```

At query 8, plain causal attention averages `5*10 + 3*100 + 1*1000` over nine keys,
giving 150. With document isolation it sees only its own first value, giving 1,000.
These are original constructed arithmetic results, not model outputs or quality measurements.
The implementation is a dense mask exercise, not an efficient packed-attention kernel.

**Submit:** mark the first query of each document on the mask and derive the 79 removed
pairs. Explain why position 5 restarting at zero does not itself make `causal[5, 4]`
false: the attention mask and the position IDs are separate inputs. Then change the lengths
to `[3, 2, 3]`: the counts become 36 causal, 15 isolated and 21 removed. Keep the causal
condition when isolating documents; a same-document-only mask would allow future tokens.

Primary reading: [The Llama 3 Herd of Models v3, §3.2](https://arxiv.org/html/2407.21783v3#S3.SS2)
(checked 2026-12-08), for preventing attention between packed documents. The position-reset
and scalar-value examples are checks of this lab's helpers; no tokenizer IDs, trained-model
behavior or runtime qualification is established by them.

## Tasks

1. Render the same three-turn chat with both templates. Count the special tokens each one adds per turn.
2. Remove the system message. What does each template do? Why might a default system message change a
   model's behavior?
3. `segments()` marks which text the loss is computed on. Why is the end-of-turn marker trained, but the
   assistant header is not?
4. Pack documents of lengths 5, 3 and 8. Compare the causal mask and the document mask: how many query-key
   pairs does the document mask remove? What would a model learn if they were left in?
5. With `positions_restart()`, each packed document starts at position 0. What would RoPE (deck 08) see if
   positions did not restart?

## Checks

Both renderings equal strings written from the published formats (Meta's Llama 3 prompt-format page and the
`chat_template` in Qwen2.5-7B-Instruct's `tokenizer_config.json`); Qwen inserts its default system message;
the loss mask covers exactly the assistant replies and their end-of-turn markers; the document mask removes
all 21 cross-document pairs for documents of 3, 2 and 3 tokens; and positions restart per document.

The lab does not load the tokenizers, so it checks the text format rather than token IDs. With the
`transformers` package and network access, `tokenizer.apply_chat_template(messages, tokenize=False,
add_generation_prompt=True)` gives the reference string to compare against.
