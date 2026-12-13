"""Stage 1, no model: what is in a phrase's residue? (block 8, from ConceptEyeTaxonomy's cache)

A  chunk     How much of "real compounds leave their words' span more than their controls" is ONE
             shared direction (the chunk direction f)? Matched wins before and after removing it; f
             alone as a phrase detector against random pairs; the words f points at.
B  category  Does the specific residue s point at WordNet's category for the compound (straw man ->
             deceit, jet lag -> fatigue) more than its control's s points at the same category?
C  words     The words nearest each residue, for reading.
D  kinship   Do compounds that WordNet puts close together have close specific residues, with no word
             in common? Against the full state, the raw residue, and the controls' residues.
E  tree      Ward tree and 3D layout of the specific residues of every real compound.
"""

import numpy as np
from scipy.stats import spearmanr

import taxonomy as T
from common import unit, REAL, CTRL, RAND

SEED = 20261213
SHOW = ["lip service", "straw man", "free will", "jet lag", "day care", "dark horse", "fair use", "credit crunch",
        "motor home", "power point", "least common multiple", "goal line", "red herring", "hot dog", "fire truck",
        "white lie", "cold war", "black market", "small talk", "dead end", "blind spot", "glass ceiling",
        "brain drain", "rule of thumb", "elbow grease", "salad days", "sweet tooth", "flea market", "iron curtain"]


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan")] * 2
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def senses_of(phrase_parts, k=3):
    return T.wn.synsets("_".join(phrase_parts), pos="n")[:k]


def categories(S):
    """For each real compound: the vocabulary words 1-3 hypernym steps above any of its first 3 senses
    (not its own words), and the union of the senses' ancestries."""
    index = {w: i for i, w in enumerate(S.words)}
    cats, anc = {}, {}
    for i, c in enumerate(S.combos):
        if c["t"] not in REAL:
            continue
        parts = [S.words[p] for p in c["parts"]]
        ss = senses_of(parts)
        found = set()
        for s in ss:
            w = T.category_word(s, index, exclude=set(parts))
            if w:
                found.add(index[w])
        cats[i] = sorted(found)
        a = set()
        for s in ss:
            a |= T.ancestors(s)
        anc[i] = frozenset(a)
    return cats, anc


def analyse(S, log=print):
    rng = np.random.default_rng(SEED)
    rows = [i for i in range(len(S.combos)) if S.t[i] in REAL + CTRL + RAND]
    pos = {r: j for j, r in enumerate(rows)}
    log(f"residue: {len(rows)} combos, block 8")
    R = S.residue(rows)
    Sp, F = S.specific(rows, R)
    Cc = S.Cc[rows]
    nc = np.linalg.norm(Cc, axis=1) ** 2
    nov_r = (np.linalg.norm(R, axis=1) ** 2) / nc
    nov_s = (np.linalg.norm(Sp, axis=1) ** 2) / nc
    chunk = (R * F).sum(1) / np.sqrt(nc)
    out = {}

    # ---------------------------------------------------------------- A. chunk
    pairs = [(pos[j], pos[i]) for i, j in S.match.items() if i in pos and j in pos]
    comp = lambda j: S.combos[rows[j]].get("comp", -1)
    A = []
    for k in (2, 3):
        for cv in (1, 0):
            P = [(a, b) for a, b in pairs if S.k[rows[a]] == k and comp(a) == cv]
            if not P:
                continue
            a, b = np.array(P).T
            A.append(dict(words=k, wordnet_says="compositional" if cv else "not compositional", n=len(P),
                          residue_win=round(float((nov_r[a] > nov_r[b]).mean()), 4),
                          residue_gap=round(float((nov_r[a] - nov_r[b]).mean()), 4),
                          specific_win=round(float((nov_s[a] > nov_s[b]).mean()), 4),
                          specific_gap=round(float((nov_s[a] - nov_s[b]).mean()), 4),
                          chunk_win=round(float((chunk[a] > chunk[b]).mean()), 4)))
    out["chunk"] = A
    from sklearn.metrics import roc_auc_score
    det = []
    for k, (tr, tn) in ((2, (0, 2)), (3, (3, 5))):
        ix = [j for j, r in enumerate(rows) if S.t[r] in (tr, tn)]
        y = np.array([S.t[rows[j]] == tr for j in ix])
        if y.any() and (~y).any():
            det.append(dict(words=k, auc_chunk=round(float(roc_auc_score(y, chunk[ix])), 4),
                            auc_residue=round(float(roc_auc_score(y, nov_r[ix])), 4)))
    out["detector"] = det
    f2 = unit(F[[j for j, r in enumerate(rows) if S.k[r] == 2]].mean(0))
    out["chunk_words"] = [S.words[x] for x in np.argsort(-(S.X @ f2))[:15]]
    out["chunk_words_negative"] = [S.words[x] for x in np.argsort(S.X @ f2)[:10]]

    # ---------------------------------------------------------------- B. category
    log("residue: WordNet categories")
    cats, anc = categories(S)
    B, ranks = [], {}
    for name, M in (("full state", Cc), ("residue", R), ("specific residue", Sp)):
        Mu = unit(M)
        def score(j, cs):
            return float(max(Mu[j] @ S.X[c] for c in cs))
        for k in (2, 3):
            for cv in (1, 0):
                d = []
                for i, j in S.match.items():
                    if i not in pos or j not in pos or not cats.get(j) or S.k[j] != k or S.combos[j]["comp"] != cv:
                        continue
                    d.append(score(pos[j], cats[j]) - score(pos[i], cats[j]))
                if d:
                    B.append(dict(state=name, words=k, wordnet_says="compositional" if cv else "not compositional",
                                  n=len(d), mean=round(float(np.mean(d)), 4), ci95=boot(d, rng),
                                  share_positive=round(float(np.mean(np.array(d) > 0)), 4)))
        if name == "specific residue":
            todo = [(who, r, j) for i, j in S.match.items() if i in pos and j in pos and cats.get(j)
                    for who, r in (("real", j), ("control", i))]
            for s0 in range(0, len(todo), 2048):
                part = todo[s0:s0 + 2048]
                sims = Mu[[pos[r] for _, r, _ in part]] @ S.X.T
                for (who, r, j), row in zip(part, sims):
                    row[S.combos[r]["parts"]] = -9
                    best = min(int((row > row[c]).sum()) for c in cats[j])
                    ranks.setdefault((who, S.combos[j]["comp"]), []).append(best)
    out["category"] = B
    out["category_rank"] = [dict(who=w, wordnet_says="compositional" if cv else "not compositional", n=len(v),
                                 median_rank=float(np.median(v)), top20=round(float(np.mean(np.array(v) < 20)), 4))
                            for (w, cv), v in sorted(ranks.items())]

    # ---------------------------------------------------------------- C. words
    Su, Cu = unit(Sp), unit(Cc)

    def near(M, j, n=6):
        sims = S.X @ M[j]
        sims[S.combos[rows[j]]["parts"]] = -9
        return [S.words[x] for x in np.argsort(-sims)[:n]]
    by_phrase = {S.phrase[r]: j for j, r in enumerate(rows) if S.t[r] in REAL}
    show = [p for p in SHOW if p in by_phrase]
    nonc = sorted([j for j, r in enumerate(rows) if S.t[r] in REAL and S.combos[r]["comp"] == 0],
                  key=lambda j: -nov_s[j])[:25]
    seen = set()
    C = []
    for j in [by_phrase[p] for p in show] + nonc:
        if j in seen:
            continue
        seen.add(j)
        r = rows[j]
        C.append(dict(phrase=S.phrase[r], comp=S.combos[r]["comp"], specific=round(float(nov_s[j]), 3),
                      state_near=near(Cu, j), specific_near=near(Su, j),
                      wordnet=[S.words[c] for c in cats.get(r, [])]))
    out["words"] = C

    # ---------------------------------------------------------------- D. kinship
    log("residue: kinship")
    reals = [j for j, r in enumerate(rows) if S.t[r] in REAL and senses_of([S.words[p] for p in S.combos[r]["parts"]])]
    ss = {j: senses_of([S.words[p] for p in S.combos[rows[j]]["parts"]]) for j in reals}
    words_of = {j: set(S.combos[rows[j]]["parts"]) for j in reals}

    def wsim(a, b):
        return max(T.wup(x, y) for x in ss[a] for y in ss[b])
    P = []
    ra = np.array(reals)
    while len(P) < 30000:
        a, b = rng.choice(ra, 2, replace=False)
        if not (words_of[a] & words_of[b]):
            P.append((a, b))
    P = np.array(P)
    wn_s = np.array([wsim(a, b) for a, b in P])
    ctrl_of = {pos[j]: pos[i] for i, j in S.match.items() if i in pos and j in pos}
    D = []
    for name, M in (("full state", Cu), ("residue", unit(R)), ("specific residue", Su)):
        cs = (M[P[:, 0]] * M[P[:, 1]]).sum(1)
        D.append(dict(state=name, pairs=len(P), rho=round(float(spearmanr(cs, wn_s).statistic), 4)))
    has = np.array([a in ctrl_of and b in ctrl_of for a, b in P])
    if has.sum() > 100:
        Pc = P[has]
        cs = (Su[[ctrl_of[a] for a in Pc[:, 0]]] * Su[[ctrl_of[b] for b in Pc[:, 1]]]).sum(1)
        cr = (Su[Pc[:, 0]] * Su[Pc[:, 1]]).sum(1)
        D.append(dict(state="specific residue (same pairs)", pairs=int(has.sum()),
                      rho=round(float(spearmanr(cr, wn_s[has]).statistic), 4)))
        D.append(dict(state="controls' specific residue (same pairs)", pairs=int(has.sum()),
                      rho=round(float(spearmanr(cs, wn_s[has]).statistic), 4)))
    out["kinship"] = D
    # nearest other compound (no shared word) by each state, and its WordNet similarity
    sub = rng.choice(ra, min(3000, len(ra)), replace=False)
    nn = []
    for name, M in (("full state", Cu), ("specific residue", Su)):
        sims = M[sub] @ M[ra].T
        vals = []
        for q, srow in zip(sub, sims):
            order = np.argsort(-srow)
            for o in order[:50]:
                b = ra[o]
                if b != q and not (words_of[q] & words_of[b]):
                    vals.append(wsim(q, b))
                    break
        nn.append(dict(state=name, queries=len(vals), mean_wordnet=round(float(np.mean(vals)), 4)))
    nn.append(dict(state="random partner", queries=len(wn_s), mean_wordnet=round(float(wn_s.mean()), 4)))
    out["nearest"] = nn

    # ---------------------------------------------------------------- E. tree
    log("residue: tree of the specific residues")
    from scipy.cluster.hierarchy import linkage
    from sklearn.decomposition import PCA
    tr = [j for j, r in enumerate(rows) if S.t[r] in REAL]
    Y = Su[tr]
    Yp = PCA(min(256, Y.shape[1], len(Y) - 1), random_state=SEED).fit_transform(Y)
    Z = linkage(Yp.astype(np.float64), "ward")
    keep = dict(rows=np.array([rows[j] for j in tr]), S=Sp[tr].astype(np.float32), Z=Z, Y=Y.astype(np.float16),
                cats={rows[j]: cats.get(rows[j], []) for j in tr}, anc={rows[j]: anc.get(rows[j]) for j in tr},
                analysed=rows)
    return out, keep
