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
