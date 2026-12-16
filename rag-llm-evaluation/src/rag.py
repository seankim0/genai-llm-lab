"""Offline RAG baseline: TF-IDF retrieval plus evidence-extractive answering."""
import math
import re
from collections import Counter
from pathlib import Path


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, directory):
        self.docs = {p.name: p.read_text(encoding='utf-8').strip() for p in sorted(Path(directory).glob('*.txt'))}
        if not self.docs:
            raise ValueError('No .txt documents found')
        self.tfs = {name: Counter(tokenize(text)) for name, text in self.docs.items()}
        df = Counter(word for tf in self.tfs.values() for word in tf)
        self.idf = {word: math.log((1 + len(self.docs)) / (1 + freq)) + 1 for word, freq in df.items()}
        self.norms = {name: math.sqrt(sum((count * self.idf[word]) ** 2 for word, count in tf.items())) for name, tf in self.tfs.items()}

    def search(self, query, top_k=2):
        qtf = Counter(tokenize(query))
        weights = {word: count * self.idf.get(word, 0) for word, count in qtf.items()}
        qnorm = math.sqrt(sum(value ** 2 for value in weights.values()))
        scored = []
        for name, tf in self.tfs.items():
            dot = sum(weight * tf.get(word, 0) * self.idf.get(word, 0) for word, weight in weights.items())
            score = dot / (qnorm * self.norms[name]) if qnorm and self.norms[name] else 0
            scored.append({'doc_id': name, 'score': score, 'text': self.docs[name]})
        return sorted(scored, key=lambda row: (-row['score'], row['doc_id']))[:top_k]


def answer(retriever, question, top_k=2, threshold=0.12):
    retrieved = retriever.search(question, top_k)
    if not retrieved or retrieved[0]['score'] < threshold:
        return {'answer': 'Insufficient evidence in the provided documents.', 'citations': [], 'abstained': True, 'retrieved': retrieved}
    # Extractive baseline, NOT an LLM: return the highest-ranked source verbatim.
    best = retrieved[0]
    return {'answer': best['text'], 'citations': [best['doc_id']], 'abstained': False, 'retrieved': retrieved}
