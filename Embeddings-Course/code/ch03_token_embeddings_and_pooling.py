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
