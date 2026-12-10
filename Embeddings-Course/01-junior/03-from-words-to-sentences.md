# Chapter 3 — From Words to Sentences: How Embedding Models Work

> **Level:** 🟢 Junior · **Goal:** understand what happens inside an embedding model, from text to one vector.

## 3.1 A short history

| Era | Representation | Problem |
|---|---|---|
| One-hot | Each word = a vector with a single 1 | Every word is equally different from every other |
| Bag-of-words / TF-IDF | Count words in a document | Only matches **exact** words; "kitten" ≠ "cat" |
| word2vec / GloVe (2013–14) | Dense vector per word, learned from context | One vector per word regardless of meaning ("bank" of a river vs money) |
| Transformers (BERT, 2018+) | Contextual vector per *token* | Need a way to get one vector per *sentence* |
| Sentence embedding models (SBERT 2019+, E5, BGE, GTE, …) | Transformer + pooling, trained with contrastive learning | Today's standard |

## 3.2 Why one-hot and keyword vectors fail

<!-- include: ch03_one_hot_vs_dense.py -->
```python
# code/ch03_one_hot_vs_dense.py
"""Chapter 3: why we moved from one-hot / bag-of-words vectors to dense embeddings.

One-hot: every word is orthogonal to every other word, so 'cat' and 'kitten'
have similarity 0. Bag-of-words sentence vectors only match on shared words.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

vocab = ["cat", "kitten", "dog", "car"]
one_hot = np.eye(len(vocab))
print("One-hot similarity cat vs kitten:", one_hot[0] @ one_hot[1])   # always 0

def bag_of_words(sentence, vocab):
    words = sentence.lower().replace(".", "").split()
    return np.array([words.count(w) for w in vocab], dtype=float)

s1, s2 = "the kitten sleeps", "a cat naps"
vocab2 = sorted(set((s1 + " " + s2).split()))
v1, v2 = bag_of_words(s1, vocab2), bag_of_words(s2, vocab2)
print("Bag-of-words similarity:", v1 @ v2, "(no shared words -> 0)")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
e = model.encode([s1, s2], normalize_embeddings=True)
print(f"Dense embedding similarity: {e[0] @ e[1]:.3f} (meaning is captured)")
```
<!-- /include -->

**What you should see:**

```
One-hot similarity cat vs kitten: 0.0
Bag-of-words similarity: 0.0 (no shared words -> 0)
Dense embedding similarity: 0.669 (meaning is captured)
```

Keyword methods aren't useless — they are excellent for exact terms like product codes (Chapter 8) — but they can't see meaning.

## 3.3 Inside a sentence embedding model

```
"Embeddings turn text into vectors."
        │  tokenizer
        ▼
[CLS] em ##bed ##ding ##s turn text into vectors . [SEP]      (token ids)
        │  embedding layer: lookup table (vocab_size × 384)
        ▼
11 token vectors (not yet contextual)
        │  6 transformer layers (self-attention: every token looks at every other)
        ▼
11 contextual token vectors, each 384-d
        │  pooling (e.g. mean of all real tokens)
        ▼
1 sentence vector (384-d)  →  optional normalization to length 1
```

Key pieces:
- **Tokenizer**: splits text into sub-word tokens (`embeddings` → `em ##bed ##ding ##s`).
- **Embedding layer**: a big lookup table — token id → vector. This is where the word "embedding" comes from.
- **Transformer**: mixes information across tokens, so "bank" near "river" gets a different vector than "bank" near "money".
- **Pooling**: turns many token vectors into one. Common choices: **mean pooling** (average of tokens), **CLS pooling** (the first token's vector), last-token pooling (common in LLM-based embedders).

## 3.4 Rebuilding the model by hand

This script reproduces what `SentenceTransformer.encode()` does, step by step, and checks that we get exactly the same vector.

<!-- include: ch03_token_embeddings_and_pooling.py -->
```python
# code/ch03_token_embeddings_and_pooling.py
"""Chapter 3: from token embeddings to one sentence embedding.

1. The embedding *layer* is a lookup table: token id -> vector.
2. The transformer turns those into contextual token vectors.
3. *Pooling* (here: mean over real tokens) gives one vector per sentence.
We rebuild what SentenceTransformer.encode() does and check we get the same result.
"""
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

name = "sentence-transformers/all-MiniLM-L6-v2"
tok = AutoTokenizer.from_pretrained(name)
bert = AutoModel.from_pretrained(name).eval()

sentences = ["Embeddings turn text into vectors.", "Hi!"]
batch = tok(sentences, padding=True, return_tensors="pt")
print("Token ids:", batch["input_ids"].tolist())
print("Tokens   :", tok.convert_ids_to_tokens(batch["input_ids"][0]))

# 1. The embedding layer is literally a table of shape (vocab_size, hidden)
table = bert.get_input_embeddings().weight
print("Embedding table shape:", tuple(table.shape))

with torch.no_grad():
    tokens = bert(**batch).last_hidden_state          # (batch, seq_len, 384)
print("Contextual token vectors:", tuple(tokens.shape))

# 2. Mean pooling, ignoring padding tokens
mask = batch["attention_mask"].unsqueeze(-1).float()
mean = (tokens * mask).sum(1) / mask.sum(1)
cls = tokens[:, 0]                                     # alternative: [CLS] pooling
mean = torch.nn.functional.normalize(mean, dim=-1)

reference = SentenceTransformer(name).encode(sentences, convert_to_tensor=True,
                                             normalize_embeddings=True)
print("Our mean pooling matches the library:",
      torch.allclose(mean, reference, atol=1e-4))
print("CLS vector differs from mean vector (cosine):",
      round(float(torch.nn.functional.cosine_similarity(cls, mean)[0]), 3),
      "-> always use the pooling the model was trained with")
```
<!-- /include -->

**What you should see:**

```
Tokens   : ['[CLS]', 'em', '##bed', '##ding', '##s', 'turn', 'text', 'into', 'vectors', '.', '[SEP]']
Embedding table shape: (30522, 384)
Contextual token vectors: (2, 11, 384)
Our mean pooling matches the library: True
CLS vector differs from mean vector (cosine): 0.474 -> always use the pooling the model was trained with
```

Note the **attention mask**: the second sentence ("Hi!") is padded with zeros to the same length; the mask makes sure padding tokens are ignored in the average.

## 3.5 How these models are trained (preview of Chapter 9)

Sentence embedding models are trained with **contrastive learning**: show the model pairs that should be close (a question and its answer, a title and its article, two paraphrases), and push them together while pushing apart everything else in the batch.

```
query: "how long do cats sleep"   ──pull together──►  "Cats sleep up to 16 hours a day"
                                   ──push apart────►  "Dogs need daily walks"
                                   ──push apart────►  "Index funds have low fees"
```

Modern models are trained on hundreds of millions to billions of such pairs.

## Key takeaways

- Keyword vectors only match exact words; dense embeddings capture meaning.
- An embedding model = tokenizer → embedding layer → transformer → **pooling** → (normalize).
- Use the pooling method the model was trained with — the library handles it for you.
- Models learn by pulling related pairs together and pushing unrelated texts apart.

## Exercises

1. Tokenize a long technical word, a name and an emoji. How many tokens does each become?
2. Change the pooling in the script to max pooling (`tokens.max(dim=1)`). How similar is it to the library's output?
3. Embed "I went to the bank to deposit money" and "I sat on the river bank". Compare the *token* vector for "bank" in each sentence (use `last_hidden_state`). Are they different?
