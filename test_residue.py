"""Offline checks: python -m unittest -v   (WordNet is real; Qwen is a tiny random stand-in).

 - the residue arithmetic: residues are orthogonal to their words, the chunk direction is cross-fitted
 - on a cache BUILT to have a chunk direction and category-pointing compounds, stage 1 finds both;
   on a cache with neither, it finds neither
 - the Qwen path: patching chosen layers, the text prompt splice, and the whole run end to end
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import common
import residue
import taxonomy as T


def vocab(words, ids, rng, n_rand=300):
    index = {w: i for i, w in enumerate(words)}
    combos = []
    wnc = T.compounds(index)
    for c in wnc:
        combos.append(dict(t=0 if len(c["parts"]) == 2 else 3, parts=[index[p] for p in c["parts"]],
                           comp=int(c["comp"]), cat=index.get(c["cat"], -1) if c["cat"] else -1, synset=c["synset"]))
    for c in T.controls(wnc, words[:300], rng):
        combos.append(dict(t=1 if len(c["parts"]) == 2 else 4, parts=[index[p] for p in c["parts"]], of=c["of"],
                           cat=index[c["cat"]]))
    for p in T.random_combos(words[:300], 2, n_rand, rng):
        combos.append(dict(t=2, parts=[index[x] for x in p]))
    for p in T.random_combos(words[:300], 3, n_rand // 3, rng):
        combos.append(dict(t=5, parts=[index[x] for x in p]))
    return dict(model="test", words=words, ids=ids, combos=combos, band=list(range(-1, 13)),
                lex=[T.lexname(w) for w in words], path=[">".join(T.path(w)) for w in words])


def wordnet_cache(n=900, planted=True, d=96, seed=0):
    """Words = sums of their WordNet ancestors' random vectors. Real compounds (if planted) = their words +
    a shared chunk vector + their category word; controls and random combos = their words only."""
    rng = np.random.default_rng(seed)
    words = T.candidates()[:n]
    V = vocab(words, list(range(n)), rng)
    vec = {}
    W = rng.normal(size=(n, 14, d)) * 0.6
    for i, w in enumerate(words):
        ss = T.senses(w)
        if ss:
            for a in T.ancestors(ss[0]):
                vec.setdefault(a, rng.normal(size=d))
                W[i, 1:] += vec[a]
    g = rng.normal(size=d) * 3
    C = np.zeros((len(V["combos"]), d))
    for i, c in enumerate(V["combos"]):
        C[i] = W[c["parts"][-1], 9] + 0.5 * sum(W[p, 9] for p in c["parts"][:-1]) + 0.5 * rng.normal(size=d)
        if planted and c["t"] in (0, 3):
            C[i] += g
            index = {w: j for j, w in enumerate(words)}
            cs = [index[x] for x in [T.category_word(s, index, set(words[p] for p in c["parts"]))
                                     for s in residue.senses_of([words[p] for p in c["parts"]])] if x]
            if cs:
                C[i] += 0.8 * W[cs[0], 9]
    return V, W.astype(np.float16), C.astype(np.float16)


class ArithmeticTest(unittest.TestCase):
    def test_residue_is_outside_the_words(self):
        V, W, C = wordnet_cache(n=500)
        S = common.Space(V, W, C)
        rows = list(range(len(S.combos)))
        R = S.residue(rows)
        for i in rows[:200]:
            for p in S.combos[i]["parts"]:
                self.assertLess(abs(float(R[i] @ S.X[p])), 1e-3)
        Sp, F = S.specific(rows, R)
        for i in rows[:200]:
            for p in S.combos[i]["parts"]:
                self.assertLess(abs(float(Sp[i] @ S.X[p])), 1e-3)


class StageOneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = {}
        for planted in (True, False):
            V, W, C = wordnet_cache(planted=planted)
            cls.out[planted] = residue.analyse(common.Space(V, W, C), log=lambda *a: None)[0]

    def test_planted_chunk_and_category_are_found(self):
        R = self.out[True]
        for x in R["chunk"]:
            if x["n"] > 50:
                self.assertGreater(x["chunk_win"], 0.95)
                self.assertLess(x["specific_gap"], x["residue_gap"] / 2)       # the chunk was most of the gap
        for x in R["category"]:
            if x["state"] == "specific residue" and x["n"] > 50:
                self.assertGreater(x["ci95"][0], 0)
        self.assertGreater(R["detector"][0]["auc_chunk"], 0.9)

    def test_nothing_planted_nothing_found(self):
        R = self.out[False]
        for x in R["chunk"]:
            if x["n"] > 200:
                self.assertLess(abs(x["residue_win"] - 0.5), 0.1)
        for x in R["category"]:
            if x["state"] == "specific residue" and x["n"] > 200:
                self.assertLess(x["ci95"][0], 0.02)


class QwenPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import qwen
        cls.lm = qwen.tiny()

    def test_patching_block8_only_leaves_earlier_layers(self):
        lm = self.lm
        rng = np.random.default_rng(0)
        v = rng.normal(size=(2, 1, lm.model.config.hidden_size)).astype(np.float32)
        a = lm.patch_lp(v, "What is it?", [8]).cpu().numpy()
        b = lm.patch_lp(np.concatenate([v, v * 0 + 1], 1), "What is it?", [8, 12]).cpu().numpy()
        self.assertFalse(np.allclose(a, b))                                      # block 12 write matters
        c = lm.patch_lp(v, "What is it?", [8]).cpu().numpy()
        np.testing.assert_allclose(a, c, atol=1e-5)

    def test_text_prompt_is_the_real_prompt(self):
        lm = self.lm
        from qwen import USER
        q = "What does the item above mean? Answer with one word."
        seq = [lm.token_of("straw"), lm.token_of("man")]
        want = lm.enc(lm.chat(USER.format(w="straw man", q=q)))
        self.assertEqual(lm.prefix() + seq + lm.suffix(q), want)

    def test_end_to_end_tiny(self):
        import run as RUN
        lm = self.lm
        rng = np.random.default_rng(1)
        words = T.candidates()[:250]
        V = vocab(words, [lm.token_of(w) for w in words], rng, n_rand=200)
        W = lm.read_batch([[i] for i in V["ids"]])
        C = lm.read_batch([[V["ids"][p] for p in c["parts"]] for c in V["combos"]], keep=[9])[:, 0]
        X = common.unit(W[:, 9].astype(np.float32) - W[:, 9].astype(np.float32).mean(0))
        from scipy.cluster.hierarchy import linkage
        Z = linkage(X.astype(np.float64), "ward")
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "src", Path(d) / "out"
            src.mkdir()
            (src / "vocab.json").write_text(json.dumps(V))
            (src / "names.json").write_text(json.dumps(dict(Z=Z.tolist())))
            np.save(src / "words.npy", W)
            np.save(src / "combos.npy", C)
            M = dict(meta=dict(model="t", block=8, layout="pca", types=common.TYPES), lex=[],
                     words=dict(w=words, lex=[0] * len(words), p=[0.0] * 3 * len(words), kind=[""] * len(words), path=[""] * len(words)),
                     tree=dict(l=Z[:, 0].astype(int).tolist(), r=Z[:, 1].astype(int).tolist(), h=Z[:, 2].tolist(),
                               n=Z[:, 3].astype(int).tolist(), name=[""] * len(Z), lcs=[""] * len(Z), agree=[0] * len(Z)),
                     combos=dict(t=[], parts=[], p=[], near=[], said=[], nov=[], comp=[], cat=[]), report={})
            (src / "map.json").write_text(json.dumps(M))
            a = SimpleNamespace(src=src, runs=out, n_each=20, batch=16, layout="pca", no_qwen=False, fresh=True, tiny=True)
            R = RUN.run(a)
            self.assertIn("rename", R)
            self.assertIn("readouts", R)
            keys = {g["readout"] for g in R["readouts"]["gain"]}
            for name in ("band", "state", "residue", "specific", "random", "text"):
                self.assertTrue(any(k.startswith(name) for k in keys), name)
            Mw = json.loads((out / "map.json").read_text())
            self.assertEqual(len(Mw["tree"]["cal"]), len(Z))
            Mr = json.loads((out / "residue_map.json").read_text())
            self.assertEqual(len(Mr["tree"]["l"]), len(Mr["words"]["w"]) - 1)
            a.no_qwen, a.fresh = True, False
            RUN.run(a)                                                          # cached rerun, no model


if __name__ == "__main__":
    unittest.main()
