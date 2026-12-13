"""Shared by every stage: the cached run from ConceptEyeTaxonomy, and the residue arithmetic.

The residue of a phrase (block 8, the state at its last word):

    c        the phrase's state, centred by the average random phrase of the same length
    P        the projection onto the span of its words' own states (each centred by the word mean)
    r = (I - P) c                      what the phrase holds that none of its words holds alone
    f        the CHUNK direction: mean residue of real WordNet compounds minus the mean residue of their
             controls (same last word, random modifiers). It is estimated on one half of the compounds
             and applied to the other (halves split by last word), so a compound never helps define the
             direction that is removed from it.
    s = (I - P)(r - (r.f) f)           the SPECIFIC residue: the residue without the shared "this is a
                                       phrase I know" component and without its words
"""

import json
from pathlib import Path
import numpy as np

READ = 8
TYPES = ["wordnet pair", "control pair", "random pair", "wordnet triple", "control triple", "random triple"]
REAL, CTRL, RAND = (0, 3), (1, 4), (2, 5)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load(src):
    """The ConceptEyeTaxonomy cache: vocab.json, names.json, words.npy, combos.npy."""
    src = Path(src)
    missing = [f for f in ("vocab.json", "names.json", "words.npy", "combos.npy") if not (src / f).exists()]
    if missing:
        raise SystemExit(f"STOP: {src} lacks {missing}. Run ConceptEyeTaxonomy's run.py first, or pass --src.")
    V = json.loads((src / "vocab.json").read_text())
    NM = json.loads((src / "names.json").read_text())
    W = np.load(src / "words.npy")
    C = np.load(src / "combos.npy")
    return V, NM, W, C


class Space:
    """Block-8 geometry of words and combos, exactly as ConceptEyeTaxonomy's report centred it."""

    def __init__(self, V, W, C):
        self.V, self.combos, self.words = V, V["combos"], V["words"]
        band = V["band"]
        Xr = W[:, band.index(READ)].astype(np.float32)
        self.mu_w = Xr.mean(0)
        self.X = unit(Xr - self.mu_w)                       # words, unit
        self.raw = C.astype(np.float32)                     # combos as read (for writing back)
        self.mu_k = {}
        Cc = self.raw.copy()
        for k in (2, 3):
            rows = np.array([i for i, c in enumerate(self.combos) if len(c["parts"]) == k])
            rnd = [i for i in rows if self.combos[i]["t"] in RAND]
            if len(rows):
                self.mu_k[k] = self.raw[rnd].mean(0) if rnd else self.raw[rows].mean(0)
                Cc[rows] -= self.mu_k[k]
        self.Cc = Cc                                         # combos, centred, raw length
        self.k = np.array([len(c["parts"]) for c in self.combos])
        self.t = np.array([c["t"] for c in self.combos])
        self.head = np.array([c["parts"][-1] for c in self.combos])
        name = lambda c: "_".join(self.words[p] for p in c["parts"])
        real = {name(c): i for i, c in enumerate(self.combos) if c["t"] in REAL}
        self.match = {i: real[c["of"]] for i, c in enumerate(self.combos) if c["t"] in CTRL and c.get("of") in real}
        self.phrase = [" ".join(self.words[p] for p in c["parts"]) for c in self.combos]

    def basis(self, rows):
        """Orthonormal bases of the words' spans, one per row: [n, d, k] (k = 2 or 3, padded)."""
        out = []
        for k in (2, 3):
            ix = [i for i in rows if self.k[i] == k]
            if ix:
                P = np.stack([self.X[self.combos[i]["parts"]].T for i in ix])      # [n, d, k]
                Q, _ = np.linalg.qr(P)
                out.append((ix, Q))
        return out

    def residue(self, rows, vecs=None):
        """(I - P) v for each row (v = the centred combo by default). Returns [n, d], rows order."""
        rows = list(rows)
        vecs = self.Cc[rows] if vecs is None else vecs
        pos = {r: j for j, r in enumerate(rows)}
        out = np.array(vecs, np.float32, copy=True)
        for s0 in range(0, len(rows), 8192):                  # chunks keep the QR's memory small
            for ix, Q in self.basis(rows[s0:s0 + 8192]):
                j = [pos[i] for i in ix]
                v = out[j]
                out[j] = v - np.einsum("ndk,nk->nd", Q, np.einsum("ndk,nd->nk", Q, v))
        return out

    def chunk_directions(self, rows, R):
        """Cross-fitted chunk direction for each row: fold = last word's parity. Returns [n, d] unit."""
        rows = np.asarray(rows)
        fold = self.head[rows] % 2
        out = np.zeros_like(R)
        for k in (2, 3):
            for f in (0, 1):
                other = (fold != f) & (self.k[rows] == k)
                re = other & np.isin(self.t[rows], REAL)
                ct = other & np.isin(self.t[rows], CTRL)
                if re.sum() < 2 or ct.sum() < 2:
                    continue
                d = unit(R[re].mean(0) - R[ct].mean(0))
                out[(fold == f) & (self.k[rows] == k)] = d
        return out

    def specific(self, rows, R=None):
        rows = list(rows)
        R = self.residue(rows) if R is None else R
        F = self.chunk_directions(rows, R)
        S = R - (R * F).sum(1, keepdims=True) * F
        return self.residue(rows, S), F
