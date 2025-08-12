# order_by_axis.py
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet as wn
import numpy as np
import argparse
import nltk

# nltk.download('wordnet')
# nltk.download('omw-1.4')

MODEL_NAME = "all-MiniLM-L6-v2"

def wn_candidates(word, max_synsets=5):
    syns = wn.synsets(word)[:max_synsets]
    lemmas = set()
    for s in syns:
        for l in s.lemmas():
            lemmas.add(l.name().replace('_', ' '))
    lemmas.discard(word)
    return sorted(lemmas)

def embed_list(model, items):
    return model.encode(items, convert_to_numpy=True, normalize_embeddings=True)

def order_along_axis(model, candidates, anchor_low, anchor_high):
    # Prepare texts: prefer single words
    items = [anchor_low, anchor_high] + candidates
    vecs = embed_list(model, items)  # normalized
    v_low = vecs[0]
    v_high = vecs[1]
    axis = v_high - v_low
    # compute projection scalar for each candidate
    candidate_vecs = vecs[2:]
    rel = candidate_vecs - v_low  # vectors from low anchor
    # projection scalar (dot product with axis)
    scalars = rel.dot(axis)
    # pair and sort highest -> lowest (higher scalar = closer to high anchor)
    paired = list(zip(candidates, scalars))
    paired.sort(key=lambda x: x[1])  # low -> high
    return paired

def main():
    p = argparse.ArgumentParser()
    p.add_argument('word', help='center word for candidate generation')
    p.add_argument('--anchor-low', default='ordinary', help='low-intensity anchor (default: ordinary)')
    p.add_argument('--anchor-high', default='sublime', help='high-intensity anchor (default: sublime)')
    args = p.parse_args()

    base = args.word
    model = SentenceTransformer(MODEL_NAME)
    candidates = wn_candidates(base)
    if not candidates:
        print("No WordNet candidates found. Try a different word.")
        return

    paired = order_along_axis(model, candidates, args.anchor_low, args.anchor_high)
    print(f"Ordered candidates for '{base}' from low -> high (relative to '{args.anchor_low}' -> '{args.anchor_high}'):\n")
    for i, (word, score) in enumerate(paired, 1):
        print(f"{i:2d}. {word:20s}  score={score:.4f}")

if __name__ == "__main__":
    main()
