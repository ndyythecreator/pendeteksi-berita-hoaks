"""Multinomial Naive Bayes ditulis dari nol (tanpa scikit-learn).

Rumus sesuai rancangan M2 bagian 3.2:
  P(C)       = N_c / N_total
  P(w | C)   = (count(w, C) + alpha) / (total_kata(C) + alpha * |V|)
  skor(C|SMS) = ln P(C) + sum ln P(w_i | C)
"""
import math
from collections import Counter

from preprocess import preprocess


class MultinomialNB:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes = []
        self.prior = {}           # P(C)
        self.word_counts = {}     # count(w, C)
        self.total_words = {}     # total_kata(C)
        self.vocab = set()        # V

    def fit(self, texts, labels):
        n_total = len(texts)
        self.classes = sorted(set(labels))
        for c in self.classes:
            self.word_counts[c] = Counter()
        doc_count = Counter(labels)
        for text, c in zip(texts, labels):
            tokens = preprocess(text)
            self.word_counts[c].update(tokens)
            self.vocab.update(tokens)
        for c in self.classes:
            self.prior[c] = doc_count[c] / n_total
            self.total_words[c] = sum(self.word_counts[c].values())
        return self

    def likelihood(self, word, c):
        return (self.word_counts[c][word] + self.alpha) / (
            self.total_words[c] + self.alpha * len(self.vocab)
        )

    def scores(self, text):
        """Kembalikan skor log-posterior tiap kelas."""
        tokens = preprocess(text)
        out = {}
        for c in self.classes:
            s = math.log(self.prior[c])
            for w in tokens:
                s += math.log(self.likelihood(w, c))
            out[c] = s
        return out

    def predict_proba(self, text):
        """Normalisasi skor log menjadi probabilitas (softmax, aman dari underflow)."""
        sc = self.scores(text)
        m = max(sc.values())
        exp = {c: math.exp(v - m) for c, v in sc.items()}
        z = sum(exp.values())
        return {c: v / z for c, v in exp.items()}

    def predict(self, text):
        sc = self.scores(text)
        return max(sc, key=sc.get)

    def top_words(self, text, target="Penipuan", k=3):
        """Kata yang paling mendorong ke kelas target (rasio log-likelihood).
        Dipakai nanti sebagai bahan penjelasan untuk LLM di M4."""
        other = [c for c in self.classes if c != target][0]
        tokens = set(preprocess(text))
        contrib = {
            w: math.log(self.likelihood(w, target)) - math.log(self.likelihood(w, other))
            for w in tokens
        }
        return sorted(contrib.items(), key=lambda x: -x[1])[:k]
