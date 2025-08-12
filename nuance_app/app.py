# app.py
from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet as wn
import numpy as np
import nltk

# nltk.download('wordnet')
# nltk.download('omw-1.4')

app = Flask(__name__)
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def wn_candidates(word, max_synsets=5):
    syns = wn.synsets(word)[:max_synsets]
    lemmas = set()
    for s in syns:
        for l in s.lemmas():
            lemmas.add(l.name().replace('_', ' '))
    lemmas.discard(word)
    return sorted(lemmas)

def order_along_axis(candidates, anchor_low='ordinary', anchor_high='sublime'):
    items = [anchor_low, anchor_high] + candidates
    vecs = model.encode(items, convert_to_numpy=True, normalize_embeddings=True)
    v_low, v_high = vecs[0], vecs[1]
    axis = v_high - v_low
    candidate_vecs = vecs[2:]
    rel = candidate_vecs - v_low
    scalars = rel.dot(axis)
    paired = list(zip(candidates, scalars))
    paired.sort(key=lambda x: x[1])  # low -> high
    return [{'word': w, 'score': float(s)} for w, s in paired]

@app.route('/cluster')
def cluster():
    word = request.args.get('word', '')
    if not word:
        return jsonify({'error': 'missing ?word=...'}), 400
    candidates = wn_candidates(word)
    if not candidates:
        return jsonify({'word': word, 'candidates': []})
    ordered = order_along_axis(candidates)
    return jsonify({'word': word, 'ordered': ordered})

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
