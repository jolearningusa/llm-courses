# Lab L2: a pre-training data pipeline

Used with decks 05 to 08. CPU only, standard library only.

Web-scale pipelines (CCNet, RefinedWeb, Dolma, FineWeb, DCLM) run the same stages: drop pages that fail
simple rules, remove exact and near duplicates, then keep what a quality classifier ranks highest. This lab
runs those stages on a small synthetic crawl in which every document is labeled with what it is, so you can
see what each stage removes and what it lets through.

| File | What it holds | Deck |
|---|---|---|
| `corpus.py` | A synthetic crawl: prose, boilerplate menus, repeated lines, near and exact duplicates, keyword spam | 05 |
| `quality.py` | Three of FineWeb's line rules, and a naive Bayes classifier over words and word bigrams | 05, 06 |
| `dedup.py` | CCNet-style normalized exact hashing; MinHash over word 5-grams; LSH bands | 06 |
| `pipeline.py` | Runs the stages and prints the funnel by document type | 05, 06 |
| `mixture.py` | Sampling a mixture, epochs per domain for a token budget, the value of repeated tokens | 07 |

## Run

```bash
python -m unittest test_data_pipeline.py       # about 2 seconds
python pipeline.py
python pipeline.py --bands 20 --rows 5 --threshold 0.6
python pipeline.py --top 0.85
```

## Reference output

```text
stage                   docs       prose    near_dup   exact_dup boilerplate  repetitive        spam
crawl                    600         337          56          30          90          47          40
after rules              463         337          56          30           0           0          40
after exact dedup        433         337          56           0           0           0          40
after MinHash dedup      386         337           9           0           0           0          40
classifier, top 90%      347         337           9           0           0           0           1
```

- The rules remove all menus and repeated-line pages but none of the spam, whose lines are full sentences.
- Exact dedup here compares normalized text, so it also groups case, punctuation and numeric variants.
  The synthetic `exact_dup` label marks literal copies; removing that label does not mean only byte-identical
  text was removed. MinHash removes most remaining near-duplicates; the 9 left are short documents where
  two edited words change enough 5-grams to fall below 75% similarity.
- The classifier, trained on a separate crawl, removes the spam. Keeping the top 85% instead removes 16 good
  documents as well: a classifier threshold always trades recall of good text against precision.

## Worked equivalence: exact after which normalization?

`dedup_exact` keeps the first document for each normalized key. In this lab, “exact”
refers to normalized-text equality, not raw-byte equality or semantic equivalence.
Each digit becomes `0`: digit **count** survives, but digit value does not.

| Original text | Course normalization | Retained in input order? |
| --- | --- | --- |
| `Revenue: 10 million!` | `revenue 00 million` | Yes, first representative |
| `revenue 90 million` | `revenue 00 million` | No |
| `revenue 100 million` | `revenue 000 million` | Yes |
| `revenue ten million` | `revenue ten million` | Yes |
| Exact copy of first text | `revenue 00 million` | No |

Run this standard-library worksheet from this lab directory:

```python
from dedup import normalize, dedup_exact

docs = ['Revenue: 10 million!', 'revenue 90 million',
        'revenue 100 million', 'revenue ten million', 'Revenue: 10 million!']
normalized = [normalize(d) for d in docs]
assert normalized == ['revenue 00 million', 'revenue 00 million',
                      'revenue 000 million', 'revenue ten million',
                      'revenue 00 million']
byte_keep = list(dict.fromkeys(docs))  # Literal string equality control.
assert byte_keep == docs[:4]
kept = dedup_exact(docs)
assert kept == [0, 2, 3]
assert docs[0] != docs[1] and normalized[0] == normalized[1]
assert normalize('  REVENUE:	10 million!  ') == normalized[0]

# First occurrence wins: reversing equivalent items changes the retained original.
order = [1, 0, 2, 3, 4]
reordered = [docs[i] for i in order]
retained_original_ids = [order[i] for i in dedup_exact(reordered)]
assert retained_original_ids == [1, 2, 3]
assert docs[kept[0]] != docs[retained_original_ids[0]]
print('byte-equal unique / normalized unique:', len(byte_keep), len(kept))
print('retained original IDs:', kept, 'after reorder:', retained_original_ids)
print('distinct numeric claims normalize to:', normalized[0])
```

**Submit:** explain why the 10-million and 90-million claims are grouped despite their
different meanings, while 100 million remains separate. The shared normalized input
explains this outcome; the grouping does not establish that either claim is correct.
Then record which original survives under a different crawl order. For a real corpus,
choose the normalization and representative policy deliberately, retain lineage and
inspect examples where useful numerical distinctions disappear. This demonstration
changes no filtering policy or historical funnel counts.

Primary source comparison, checked 2026-12-20: [CCNet text_normalizer.py at 242e10d](https://github.com/facebookresearch/cc_net/blob/242e10d1d694031c82817f895e56e27a02618803/cc_net/text_normalizer.py#L169).
Upstream also lowercases and replaces digits, but its punctuation/control-character and
spacing behavior differ from this small lab. The exact ASCII-punctuation and whitespace
rules above come from the unchanged course `dedup.py`, not an upstream-equivalence claim.

## Checks

- Normalized exact keys lowercase, replace each digit with `0`, remove ASCII punctuation and collapse
  whitespace. This is CCNet-inspired normalization, not its complete upstream implementation.
- The MinHash estimate is within 0.07 of the true Jaccard similarity with 512 hashes.
- FineWeb's 14 bands of 8 rows: a pair at similarity (1/14)^(1/8) ≈ 0.72 becomes a candidate with probability
  1 − (1 − 1/14)^14 ≈ 0.65; at 0.5 under 6%; at 0.9 over 99%.
- The pipeline removes every menu, repeated-line page and exact copy, at least 95% of the spam and 75% of the
  near-duplicates, and keeps at least 85% of the prose.
- Sampled mixture proportions match their weights within 1%; epochs per domain follow from the budget.
- Repeated tokens (Muennighoff et al.): 4 epochs are worth over 90% of 4 epochs of new data; the total never
  exceeds U(1 + R*), with R* = 15.39; at R = R* repeats keep 1 − 1/e of their value.

## Tasks

1. Plot `candidate_probability` for 9,000 hashes in 20 bands of 450 (Lee et al., RefinedWeb) and for 112
   hashes in 14 bands of 8 (FineWeb). Which similarity does each target, and what does each cost per document?
2. Change `near_duplicate` to make 1, 2, 4 and 8 edits and record how many near-duplicates survive. Why do
   short documents survive first?
3. FineWeb found that deduplicating each crawl snapshot on its own beat deduplicating across all of them.
   Split the corpus into "snapshots" and compare the documents each approach keeps. Which kind of document does
   global deduplication keep more of?
4. Replace the classifier's positives with only the first 20 prose documents of the reference crawl. How does
   the funnel change? What does that say about choosing a classifier's positive examples (DCLM used instruction
   data and ELI5 posts)?
5. You have 50B unique tokens of math and need 400B math tokens. Use `effective_data` to compare repeating it
   with adding 50B tokens of code, and relate the answer to Muennighoff et al.'s code-augmentation finding.
