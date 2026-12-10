# Chapter 9 — Fine-Tuning Embedding Models

> **Level:** 🟡 Mid · **Goal:** adapt an embedding model to your domain with contrastive learning, and know when it's worth it.

## 9.1 When to fine-tune

Fine-tune when evaluation (Chapter 7) shows general models failing on **your** vocabulary:
- internal codenames, product names, acronyms ("Falcon" = billing service),
- specialised domains (legal, medical, chemistry, source code),
- a specific notion of "relevant" (e.g. "same bug", "same intent").

Try cheaper fixes first: a better/bigger model, hybrid search, reranking, better chunking.

## 9.2 Contrastive learning and in-batch negatives

Training data = pairs **(anchor, positive)**, e.g. (query, relevant passage). The standard loss is **MultipleNegativesRankingLoss** (also called InfoNCE):

```
batch:  (q1, p1), (q2, p2), (q3, p3), (q4, p4)

similarity matrix          p1    p2    p3    p4
                     q1 [ HIGH   low   low   low ]
                     q2 [ low   HIGH   low   low ]      → cross-entropy: each qi must
                     q3 [ low   low   HIGH   low ]        pick its own pi among all
                     q4 [ low   low   low   HIGH ]
```

Every other positive in the batch acts as a **negative** for free. Consequences:
- **Bigger batches = more negatives = usually better** (CachedMultipleNegativesRankingLoss allows huge batches with little memory).
- Avoid duplicates in a batch (two copies of the same positive would be "negatives" of each other) → `BatchSamplers.NO_DUPLICATES`.

## 9.3 A complete fine-tuning run (CPU, a few seconds)

Scenario: engineers search incident notes by **internal codenames**; the docs describe systems in plain words. We train on 24 (query, doc) pairs and test on **new query phrasings** never seen in training.

<!-- include: ch09_finetune.py -->
```python
# code/ch09_finetune.py
"""Chapter 9: fine-tuning an embedding model on your own domain.

Scenario: engineers search incident notes using internal *codenames*
("Falcon", "Heron", ...) but the docs describe systems in plain words.
A general model has never seen these codenames, so it can't connect them.
We fine-tune with MultipleNegativesRankingLoss on a few (query, doc) pairs,
then test on NEW query phrasings it never trained on.
"""
import tempfile
import numpy as np
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
try:                                   # sentence-transformers >= 6
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:                    # older versions
    from sentence_transformers import losses
    from sentence_transformers.training_args import BatchSamplers

SYSTEMS = {  # codename -> plain-language description (the "documents")
    "Falcon": "The billing service that creates and sends customer invoices.",
    "Heron":  "The login and authentication service for user accounts.",
    "Osprey": "The search service that indexes and ranks product listings.",
    "Kestrel": "The email delivery service for notifications and newsletters.",
    "Puffin": "The image upload and thumbnail resizing service.",
    "Condor": "The payments gateway that charges credit cards.",
}
TRAIN = [(f"{name} {issue}", doc) for name, doc in SYSTEMS.items()
         for issue in ["is down", "latency is high", "deploy failed", "on-call question"]]
TEST = [(f"who owns {name}?", doc) for name, doc in SYSTEMS.items()] + \
       [(f"{name} throwing errors since this morning", doc) for name, doc in SYSTEMS.items()]
DOCS = list(SYSTEMS.values())

def hit_at_1(model):
    D = model.encode(DOCS, normalize_embeddings=True)
    Q = model.encode([q for q, _ in TEST], normalize_embeddings=True)
    best = (Q @ D.T).argmax(axis=1)
    return np.mean([DOCS[b] == doc for b, (_, doc) in zip(best, TEST)])

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print(f"Before fine-tuning: hit@1 on unseen queries = {hit_at_1(model):.2f}")

train = Dataset.from_dict({"anchor": [q for q, _ in TRAIN], "positive": [d for _, d in TRAIN]})
args = SentenceTransformerTrainingArguments(
    output_dir=tempfile.mkdtemp(), num_train_epochs=8, per_device_train_batch_size=8,
    learning_rate=5e-5, batch_sampler=BatchSamplers.NO_DUPLICATES,   # no duplicate positives in a batch
    report_to="none", logging_steps=1000, save_strategy="no", seed=0)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train,
                                     loss=losses.MultipleNegativesRankingLoss(model))
trainer.train()
print(f"After fine-tuning:  hit@1 on unseen queries = {hit_at_1(model):.2f}")
# model.save_pretrained("my-finetuned-model")   # save it for later use
```
<!-- /include -->

**What you should see:**

```
Before fine-tuning: hit@1 on unseen queries = 0.33
{'train_runtime': '3.5', ... 'epoch': '8'}
After fine-tuning:  hit@1 on unseen queries = 1.00
```

The model learned that "Falcon" means the billing service, from a handful of examples. (A toy task: real projects use thousands of pairs and a held-out evaluation set built as in Chapter 7.)

## 9.4 Hard negatives

Random in-batch negatives are usually easy ("cats" vs "index funds"). **Hard negatives** — documents that look relevant but are wrong — teach the fine distinctions that matter.

<!-- include: ch09_hard_negatives.py -->
```python
# code/ch09_hard_negatives.py
"""Chapter 9: mining hard negatives.

A *hard negative* is a document that looks relevant to the model but is wrong.
Training on (query, positive, hard_negative) triplets teaches fine distinctions
that random negatives never would.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D = model.encode(DOCS, normalize_embeddings=True)
rng = np.random.default_rng(0)

triplets = []
for query, relevant in QUERIES[:6]:
    scores = D @ model.encode(query, normalize_embeddings=True)
    ranking = np.argsort(-scores)
    hard = next(int(i) for i in ranking if i not in relevant)      # best-scoring wrong doc
    easy = int(rng.choice([i for i in range(len(DOCS)) if i not in relevant]))
    pos = next(iter(relevant))
    triplets.append((query, DOCS[pos], DOCS[hard]))
    print(f"Query: {query}")
    print(f"  positive      ({scores[pos]:.2f}): {DOCS[pos]}")
    print(f"  hard negative ({scores[hard]:.2f}): {DOCS[hard]}")
    print(f"  easy negative ({scores[easy]:.2f}): {DOCS[easy]}\n")

print(f"Built {len(triplets)} (anchor, positive, negative) triplets. Feed them to "
      "MultipleNegativesRankingLoss as a 3-column dataset.")
print("Caution: check that 'hard negatives' are truly irrelevant: unlabeled positives "
      "(false negatives) hurt training.")
```
<!-- /include -->

**What you should see** (excerpt):

```
Query: exercise for my pooch
  positive      (0.48): Dogs need daily walks and enjoy playing fetch in the park.
  hard negative (0.42): Puppies learn commands faster with short training sessions and treats.
  easy negative (0.05): Python is a popular programming language for data science and scripting.
```

Mine hard negatives with the current model (or BM25), then train on (anchor, positive, negative) triplets. Beware **false negatives**: a "hard negative" that is actually relevant teaches the model the wrong thing — filter with a reranker or a score margin.

## 9.5 Where training data comes from

| Source | Example |
|---|---|
| Existing pairs | FAQ question ↔ answer, title ↔ body, ticket ↔ resolution |
| Search logs | Query ↔ clicked/purchased document |
| Synthetic | LLM generates questions for each of your documents |
| Labeled set | Human-judged relevant pairs (keep a separate test set!) |

## 9.6 Practical tips

- Start from a strong general model; train **1–3 epochs** on real data (our toy used 8 because it is tiny).
- Learning rate ~2e-5 to 5e-5, warmup ~10%.
- Evaluate on a held-out set **before and after**; watch for regressions on general queries (catastrophic forgetting) — mix in some general data if needed.
- Combine with **MatryoshkaLoss** to get a model whose dimensions can be truncated (Chapter 10).
- After fine-tuning you must **re-embed the whole corpus** (new model = new vector space, Chapter 12).
- Alternatives: fine-tune a **reranker** instead (no re-indexing needed), or train an **adapter** (a small linear layer on top of frozen query embeddings).

## Key takeaways

- Fine-tuning teaches a model your domain's vocabulary and notion of relevance.
- MultipleNegativesRankingLoss with (anchor, positive) pairs is the workhorse; bigger batches help.
- Hard negatives make training much more effective — but filter false negatives.
- Always evaluate on held-out data, and remember to re-embed the corpus.

## Exercises

1. Reduce `TRAIN` in `ch09_finetune.py` to one example per system. Does it still work?
2. Add a 7th system that is **not** in the training data and test it. Did fine-tuning hurt or help it?
3. Turn the triplets from `ch09_hard_negatives.py` into a 3-column dataset (`anchor`, `positive`, `negative`) and fine-tune with them.
