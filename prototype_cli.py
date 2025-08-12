import argparse
from nltk.corpus import wordnet as wn
import nltk

def wn_synonyms(word, pos=None, max_synsets=5):
    """Return a deduplicated list of candidate synonyms from WordNet"""
    syns = wn.synsets(word, pos=pos)[:max_synsets]  # limit synsets for speed
    lemmas = set()
    for s in syns:
        for l in s.lemmas():
            lemmas.add(l.name().replace('_', ' '))
    # remove the query word itself
    lemmas.discard(word)
    return sorted(lemmas)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('word', help='word to search for cluster')
    args = p.parse_args()
    word = args.word.lower()
    candidates = wn_synonyms(word)
    print(f"Candidates for '{word}':")
    for i, c in enumerate(candidates, 1):
        print(f"{i}. {c}")

if __name__ == "__main__":
    main()