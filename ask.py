"""Stage 2, Qwen on the GPU.

1. rename   Every branch of ConceptEyeTaxonomy's word tree asked again ("What kind of thing is the item
            above?", the same blend written into the same band), read three ways: Qwen's top answer as
            before; CALIBRATED (log p(word | branch) - log p(word | untouched slot), with a floor of
            p >= 0.001) so that the prompt's own favourites (entity, noun, thing) stop winning; and
            against its SIBLING (log p(word | branch) - log p(word | sibling branch)): what tells the two
            halves of a split apart. That is the Sihti move on the tree: name a branch by its residue
            against the other half of its parent.

2. readouts For WordNet compounds and their controls (same last word, random modifiers): the same
            phrase written into the slot six ways, each asked three questions (KIND, NAME, MEAN):
              band       every layer from the embedding to block 12 (ConceptEyeTaxonomy's write-back;
                         the slot literally becomes the last word's token)
              state      block 8 only; earlier layers keep the slot's own word
              residue    block 8 only: the average phrase + the residue (I - P) c, at the state's length
              specific   the same with the specific residue (chunk direction removed)
              random     the same with a random direction outside the words' span (null)
              text       the phrase itself in the prompt, no writing at all (ceiling)
            Scores: the answer's kind (the last word, a modifier, a WordNet ancestor of the compound,
            Qwen's own answer to the text), and how much each readout raises the probability of WordNet's
            category words for the compound (lift over the untouched slot), real minus its control.

3. residues Every real compound's specific residue, and every branch of the residue tree (stage 1),
            written at block 8 and asked MEAN, read calibrated.
"""

import numpy as np

from common import unit, REAL, CTRL, RAND, READ
import taxonomy as T

SEED = 20261213
FLOOR = float(np.log(1e-3))
MEAN = "What does the item above mean? Answer with one word."


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def branch_views(W, Z):
    """Every node's blend (equal weights, norm-matched per layer), bottom-up. From ConceptEyeTaxonomy."""
    N = len(W)
    Sm, Q = {}, {}

    def get(c):
        if c < N:
            x = W[c].astype(np.float32)
            return x, np.linalg.norm(x, axis=-1)
        return Sm.pop(c), Q.pop(c)
    for i in range(len(Z)):
        (sa, qa), (sb, qb) = get(int(Z[i, 0])), get(int(Z[i, 1]))
        s, q, n = sa + sb, qa + qb, Z[i, 3]
        Sm[N + i], Q[N + i] = s, q
        v = s / n
        yield v * ((q / n) / np.maximum(np.linalg.norm(v, axis=-1), 1e-6))[:, None]


def read3(lm, lp, question, k=3):
    plain = lm.plain_t(question)
    return lm.top(lp, k), lm.top(lp - plain[None], k, lp, FLOOR)


# ====================================================================== 1. rename the word tree
def rename(lm, W, Z, question, batch, log):
    from qwen import KIND
    question = question or KIND
    N, K = len(W), len(Z)
    log(f"rename: building {K} branch views")
    views = np.zeros((K,) + W.shape[1:], np.float16)
    for i, v in enumerate(branch_views(W, Z)):
        views[i] = v
    view = lambda c: W[c] if c < N else views[c - N]
    band = list(lm.band)
    plain = lm.plain_t(question)
    raw, cal, con = {}, {}, {}
    pairs = [(int(Z[i, 0]), int(Z[i, 1])) for i in range(K)]
    log(f"rename: {2 * K} views (every branch and word, beside its sibling)")
    for n, part in enumerate(chunks(pairs, max(1, batch // 2))):
        ids = [c for p in part for c in p]
        lp = lm.patch_lp(np.stack([view(c) for c in ids]), question, band)
        r, c = lm.top(lp, 3), lm.top(lp - plain[None], 3, lp, FLOOR)
        a, b = lp[0::2], lp[1::2]
        ca, cb = lm.top(a - b, 3, a, FLOOR), lm.top(b - a, 3, b, FLOOR)
        for j, x in enumerate(ids):
            raw[x], cal[x] = r[j], c[j]
        for (x, y), u, v in zip(part, ca, cb):
            con[x], con[y] = u, v
        if n % 50 == 0:
            log(f"  {len(raw)}/{2 * K}")
    lp = lm.patch_lp(views[-1][None], question, band)
    root = N + K - 1
    raw[root], cal[root] = lm.top(lp, 3)[0], lm.top(lp - plain[None], 3, lp, FLOOR)[0]
    con[root] = []
    return {str(k): dict(raw=raw[k], cal=cal[k], con=con[k]) for k in raw}


# ====================================================================== 2. readouts
def select(S, n_each, rng):
    """Real compounds with a control and WordNet category words, n_each compositional and n_each not."""
    ctrl = {j: i for i, j in S.match.items()}
    out = []
    for cv in (1, 0):
        js = [j for j in ctrl if S.combos[j]["comp"] == cv]
        if len(js) > n_each:
            js = sorted(rng.choice(js, n_each, replace=False).tolist())
        out += [(j, ctrl[j]) for j in js]
    return out


def readouts(lm, S, cats, n_each, batch, log):
    from qwen import KIND, NAME
    rng = np.random.default_rng(SEED)
    pairs = select(S, n_each, rng)
    rows = sorted({x for p in pairs for x in p})
    analysed = [i for i in range(len(S.combos)) if S.t[i] in REAL + CTRL + RAND]
    pos = {r: j for j, r in enumerate(analysed)}
    log(f"readouts: residues of {len(analysed)} combos (same cross-fit as stage 1)")
    R = S.residue(analysed)
    Sp, _ = S.specific(analysed, R)
    real_of = {i: j for j, i in pairs}
    views = {}
    nrm = np.linalg.norm(S.Cc[rows], axis=1, keepdims=True)
    mu = np.stack([S.mu_k[S.k[r]] for r in rows])
    G = S.residue(rows, rng.normal(size=(len(rows), S.Cc.shape[1])).astype(np.float32))
    views["state"] = S.raw[rows]
    views["residue"] = mu + unit(R[[pos[r] for r in rows]]) * nrm
    views["specific"] = mu + unit(Sp[[pos[r] for r in rows]]) * nrm
    views["random"] = mu + unit(G) * nrm
    seqs = [[S.V["ids"][p] for p in S.combos[r]["parts"]] for r in rows]
    band = list(lm.band)
    log(f"readouts: {len(rows)} phrases, reading the full band")
    full = lm.read_batch(seqs, batch=batch)
    cat_ids, head_ids = [], []
    for r in rows:
        j = real_of.get(r, r)
        cat_ids.append(sorted({i for c in cats.get(j, []) for i in lm.word_ids(S.words[c])}))
        head_ids.append(lm.word_ids(S.words[S.combos[r]["parts"][-1]]))
    res = {r: {} for r in rows}
    for q, qname in ((KIND, "kind"), (NAME, "name"), (MEAN, "mean")):
        plain = lm.plain_t(q)
        base_cat = lm.lse(plain[None].expand(len(rows), -1), cat_ids)
        base_head = lm.lse(plain[None].expand(len(rows), -1), head_ids)
        for name in ("band", "state", "residue", "specific", "random", "text"):
            log(f"readouts: {name} x {qname}")
            outs = {}
            if name == "text":
                groups = {}
                for n, s in enumerate(seqs):
                    groups.setdefault(len(s), []).append(n)
                order = [n for g in groups.values() for n in g]
                parts = [g[i:i + batch] for g in groups.values() for i in range(0, len(g), batch)]
            else:
                order = list(range(len(rows)))
                parts = list(chunks(order, batch))
            for part in parts:
                if name == "text":
                    lp = lm.text_lp([seqs[n] for n in part], q)
                elif name == "band":
                    lp = lm.patch_lp(full[part], q, band)
                else:
                    lp = lm.patch_lp(views[name][part][:, None], q, [READ])
                r3, c3 = read3(lm, lp, q)
                cl = lm.lse(lp, [cat_ids[n] for n in part]) - base_cat[part]
                hl = lm.lse(lp, [head_ids[n] for n in part]) - base_head[part]
                for k, n in enumerate(part):
                    outs[n] = dict(raw=r3[k], cal=c3[k], cat=None if np.isnan(cl[k]) else round(float(cl[k]), 4),
                                   head=round(float(hl[k]), 4))
            for n, r in enumerate(rows):
                res[r][f"{name}:{qname}"] = outs[n]
    return dict(pairs=pairs, rows=rows, res={str(k): v for k, v in res.items()})


# ====================================================================== 3. residue readings
def residue_names(lm, S, keep, batch, log):
    """Each real compound's specific residue, and each branch of the residue tree, written at block 8."""
    rows, Sr, Z = keep["rows"], keep["S"], keep["Z"]
    nrm = np.linalg.norm(S.Cc[rows], axis=1)
    mu = np.stack([S.mu_k[S.k[r]] for r in rows])
    plain = lm.plain_t(MEAN)

    def ask(V):
        out = []
        for part in chunks(np.arange(len(V)), batch):
            lp = lm.patch_lp(V[part][:, None], MEAN, [READ])
            r3, c3 = lm.top(lp, 3), lm.top(lp - plain[None], 3, lp, FLOOR)
            out += [dict(raw=a, cal=b) for a, b in zip(r3, c3)]
        return out
    log(f"residues: {len(rows)} compounds, MEAN")
    each = ask(mu + unit(Sr) * nrm[:, None])
    N = len(rows)
    log(f"residues: {len(Z)} residue branches, MEAN")
    sums = {}
    V = np.zeros((len(Z), Sr.shape[1]), np.float32)

    def get(c):
        if c < N:
            return Sr[c].copy(), nrm[c], mu[c].copy(), 1
        return sums.pop(c)
    for i in range(len(Z)):
        a, b = get(int(Z[i, 0])), get(int(Z[i, 1]))
        s, q, m, n = a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]
        sums[N + i] = (s, q, m, n)
        V[i] = m / n + unit(s) * (q / n)
    nodes = ask(V)
    return dict(each=each, nodes=nodes)
