# Lab L8: ViT patches and a CLIP-style contrastive loss

Used with decks 34 to 36. CPU only, NumPy only.

`vit_clip.py` builds the two pieces that most vision-language models share: the ViT input layer, which
turns an image into tokens, and CLIP's contrastive loss, which aligns image and text embeddings.

| Code | Idea | Deck |
|---|---|---|
| `patchify()`, `n_tokens()` | Image → P × P patches, flattened row by row | 34 |
| `PatchEmbed` | Linear projection E, a [class] token and learned 1D position embeddings | 34 |
| `conv2d_strided()` | The same projection written as a convolution with kernel and stride P | 34 |
| `interpolate_pos()` | 2D interpolation of position embeddings for fine-tuning at a higher resolution | 34 |
| `clip_loss()`, `clip_loss_grad()` | Symmetric cross-entropy over the N × N cosine-similarity matrix, and its gradient | 35 |
| `train_toy_clip()` | Two linear encoders learn to pair toy "images" and "captions" that share a hidden concept | 35 |

## Run

```bash
python -m unittest test_vit_clip.py
python vit_clip.py
```

`python vit_clip.py` prints token counts for common image and patch sizes (197 for 224 px with 16 px
patches, 577 for 336 px with 14 px patches) and trains the toy model with batch 64 and scale 1 / 0.07.
Our run:

| | Loss |
|---|---|
| Chance (all embeddings identical): ln 64 | 4.159 |
| Step 1 (random encoders) | 8.254 |
| Step 50 | 0.110 |
| Step 400 | 0.076 |
| Held-out batch | 0.067, with 100% image → caption accuracy |

The first step is above ln 64 because random encoders are confidently wrong: with a scale of about 14,
a wrong pairing with higher cosine similarity is punished hard.

The tests check the deck numbers (197 tokens for ViT at 224 px, LLaVA's 256 patches); that patchify keeps
every pixel once; that the patch embedding equals a strided convolution; that interpolated position
embeddings keep the [class] row and the grid corners; that the loss is ln N when every embedding is the same
and near 0 for perfect pairing at CLIP's maximum scale of 100; that it is symmetric; that the gradient matches
finite differences; and that toy training learns the pairing.

## Worked pairing check: the diagonal is a target convention

`clip_loss` treats row i of each embedding array as a matched pair. Its diagonal
is supervised as positive in both image-to-text and text-to-image cross-entropy.
This assumes the input rows are aligned; it does not discover the dataset's pair
identities. Shuffling both arrays by the **same** permutation preserves the loss.
Shuffling texts alone while retaining diagonal targets changes the labels.

Use three orthogonal unit embeddings and scale 2. The aligned logits are `2*I`.
Each correct logit is 2 and both alternatives are 0, giving loss
`log(exp(2)+2)-2`, about 0.239545. A text-only permutation with no fixed points
moves every true match off the diagonal: the unchanged helper's target logits
are now zero, so its loss rises by exactly 2 in this fixture.

| Input order | Diagonal still identifies true pairs? | Symmetric loss (rounded) |
| --- | --- | --- |
| Images and texts aligned | Yes | 0.239545 |
| Texts alone reordered `[1,2,0]` | No | 2.239545 |
| Both reordered `[1,2,0]` | Yes | 0.239545 |

Run from the lab directory with NumPy and assertions enabled:

```python
import numpy as np
from vit_clip import clip_loss, log_softmax, retrieval_accuracy

images = np.eye(3, dtype=np.float64)
texts = images.copy()
permutation = np.array([1, 2, 0])  # No fixed points.
scale = 2.0
aligned, logits = clip_loss(images, texts, scale=scale)
text_only, wrong_logits = clip_loss(images, texts[permutation], scale=scale)
both, _ = clip_loss(images[permutation], texts[permutation], scale=scale)
expected = np.log(np.exp(scale) + 2) - scale
np.testing.assert_allclose(logits, scale * np.eye(3), atol=1e-12)
np.testing.assert_allclose([aligned, both], expected, atol=1e-12)
np.testing.assert_allclose(text_only, expected + scale, atol=1e-12)
assert retrieval_accuracy(images, texts) == 1.0
assert retrieval_accuracy(images, texts[permutation]) == 0.0

# If order changes, the correct positive indices must move with the pairs.
# For image row i, its original caption now sits at inverse_permutation[i].
inverse_permutation = np.argsort(permutation)
row_ce = -log_softmax(wrong_logits, axis=1)[np.arange(3), inverse_permutation].mean()
# For caption column j, its matching original image is permutation[j].
column_ce = -log_softmax(wrong_logits, axis=0)[permutation, np.arange(3)].mean()
np.testing.assert_allclose((row_ce + column_ce) / 2, aligned, atol=1e-12)
print('aligned / text-only shuffle / joint shuffle:',
      [round(float(x), 6) for x in (aligned, text_only, both)])
print('explicit remapped-target loss:', round(float((row_ce + column_ce) / 2), 6))
```

The remapped calculation shows that the embeddings and similarity values need
not become worse when texts change order: the positive indices moved. It is an
explicit worksheet calculation; the supplied `clip_loss` and `retrieval_accuracy`
APIs still assume aligned rows and do not accept arbitrary pair labels. Restore
alignment before using those helpers. The zero retrieval score under a text-only
shuffle reflects their diagonal-index convention, not lost semantic information.

**Submit:** derive the row and column target indices for this permutation, then
repeat with a permutation that leaves one pair fixed. Explain why preserving only
array shapes or the set of embeddings cannot detect broken pair alignment. In a
real data loader, carry a stable pair identity through shuffling and filtering;
verify alignment before interpreting a contrastive loss or retrieval change.
Multiple valid captions/duplicate semantics need an explicit multi-positive policy;
this toy diagonal objective does not solve that labeling problem.

Primary reading checked 2026-12-24: [CLIP v1, §2.3 and Figure 3](https://arxiv.org/html/2103.00020v1#S2.SS3),
2021-02-26 revision, batch pair construction and symmetric cross-entropy. This is
an original CPU array-order fixture using unchanged NumPy helpers, not a CLIP
checkpoint evaluation, training reproduction or new retrieval-quality result.

## Tasks

1. Change the patch size in `PatchEmbed` from 4 to 2 on a 16 × 16 image. How do the token count and the
   attention cost change? Which part of the parameter count changes, and which does not (compare DiT, deck 39)?
2. Replace the learned 1D position embeddings with none at all. Without positions, which images can a ViT
   not tell apart? Build two such images.
3. Train the toy model with batch 8, 64 and 512 at the same number of steps. How do the final loss and the
   held-out accuracy (on a batch of the same size) compare? Why does contrastive learning like large batches
   (deck 35)?
4. Train with scale 1, 1 / 0.07 and 100. Which trains fastest, and which ends with the best retrieval?
5. Drop the column term from `clip_loss` (image → text only). Is retrieval in the other direction (caption →
   image) still learned on this toy data? Explain.
6. LLaVA (deck 36) maps CLIP patch features into an LLM with one matrix W. Using `PatchEmbed` as a stand-in
   encoder, count how many LLM input tokens a 336 × 336 image costs at patch size 14, and compare with
   Gemma 3's 256 (deck 32).
