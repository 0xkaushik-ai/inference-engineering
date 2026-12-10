"""Chapter 13: multimodal embeddings with CLIP: images and text in ONE vector space.

We draw simple images, embed them, and search them with text, and vice versa.
(First run downloads the CLIP model, about 600 MB.)
"""
import numpy as np
from PIL import Image, ImageDraw
from sentence_transformers import SentenceTransformer

def draw(shape, color):
    img = Image.new("RGB", (224, 224), "white")
    d = ImageDraw.Draw(img)
    if shape == "circle":
        d.ellipse([40, 40, 184, 184], fill=color)
    elif shape == "square":
        d.rectangle([40, 40, 184, 184], fill=color)
    else:
        d.polygon([(112, 30), (194, 190), (30, 190)], fill=color)
    return img

items = [("circle", "red"), ("square", "blue"), ("triangle", "green"), ("circle", "yellow")]
images = [draw(s, c) for s, c in items]
names = [f"{c} {s}" for s, c in items]

model = SentenceTransformer("clip-ViT-B-32")
img_emb = model.encode(images, normalize_embeddings=True)
queries = ["a red circle", "a blue square", "a green triangle", "a yellow ball"]
txt_emb = model.encode(queries, normalize_embeddings=True)

print("Text -> image search:")
for q, row in zip(queries, txt_emb @ img_emb.T):
    print(f"  {q:18s} -> {names[int(np.argmax(row))]:16s} scores {row.round(3)}")

print("\nImage -> text (zero-shot classification):")
labels = ["a circle", "a square", "a triangle"]
lab_emb = model.encode(labels, normalize_embeddings=True)
for name, row in zip(names, img_emb @ lab_emb.T):
    print(f"  image '{name}' -> {labels[int(np.argmax(row))]}")
