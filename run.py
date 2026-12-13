"""ConceptEyeTaxonomy2: what is inside the part of a phrase that its words do not explain?

    python run.py                    stage 1 (no model) + stage 2 (Qwen, GPU) + maps
    python run.py --no-qwen          stage 1 and the maps only (uses runs/ask.json if it exists)
    python run.py --src PATH         ConceptEyeTaxonomy's runs folder (default ../ConceptEyeTaxonomy/runs)

Needs ConceptEyeTaxonomy's cache: vocab.json, names.json, words.npy, combos.npy (and map.json for the
renamed word map). See residue.py (stage 1) and ask.py (stage 2) for what is measured.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import common
import residue
import taxonomy as T
from common import TYPES

HERE = Path(__file__).parent
SEED = 20261213


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def boot(x, rng, n=2000):
    return residue.boot(x, rng, n)


# ====================================================================== scoring the names
def tree_common(Z, anc_of_leaf):
    """Common WordNet ancestry of every node (scipy numbering)."""
    N = len(Z) + 1
    common_ = []
    for i in range(len(Z)):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        sa = anc_of_leaf(a) if a < N else common_[a - N]
        sb = anc_of_leaf(b) if b < N else common_[b - N]
        common_.append(sa & sb)
    return common_


def score_names(Z, common_, names, rng, reps=20):
    """names: {node id: [(word, score)]}. Rate at which the top word names a common ancestor, by size,
    with names shuffled among nodes of the same size bin as chance."""
    N = len(Z) + 1
    bins = [(2, 2), (3, 5), (6, 20), (21, 100), (101, 10 ** 9)]
    size = Z[:, 3].astype(int)
    top = [names.get(N + i, [["", 0]])[0][0] if names.get(N + i) else "" for i in range(len(Z))]
    hit = np.array([bool(T.names_on(top[i], common_[i])) for i in range(len(Z))])
    by = []
    for lo, hi in bins:
        ix = np.where((size >= lo) & (size <= hi))[0]
        if len(ix):
            by.append(dict(sizes=f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+", nodes=int(len(ix)),
                           on=round(float(hit[ix].mean()), 4)))
    null = []
    for _ in range(reps):
        h = []
        for lo, hi in bins:
            ix = np.where((size >= lo) & (size <= hi))[0]
            for i, p in zip(ix, rng.permutation(ix)):
                h.append(bool(T.names_on(top[p], common_[i])))
        null.append(np.mean(h))
    distinct = len(set(top)) / max(1, len(top))
    return dict(on=round(float(hit.mean()), 4), null=round(float(np.mean(null)), 4), by_size=by,
                distinct=round(float(distinct), 4),
                top_words=[w for w, _ in sorted(((w, top.count(w)) for w in set(top)), key=lambda x: -x[1])[:12]]), hit


# ====================================================================== readout summary
def summarise_readouts(S, A, keep, rng):
    res = {int(k): v for k, v in A["res"].items()}
    pairs = [tuple(p) for p in A["pairs"]]
    keys = sorted({k for v in res.values() for k in v})
    gain = []
    for key in keys:
        for cv in (1, 0):
            d = [res[j][key]["cat"] - res[i][key]["cat"] for j, i in pairs
                 if S.combos[j]["comp"] == cv and res[j][key]["cat"] is not None and res[i][key]["cat"] is not None]
            if d:
                gain.append(dict(readout=key, wordnet_says="compositional" if cv else "not compositional", n=len(d),
                                 mean=round(float(np.mean(d)), 4), ci95=boot(d, rng),
                                 share_positive=round(float(np.mean(np.array(d) > 0)), 4)))
    kinds = []
    for key in keys:
        q = key.split(":")[1]
        for how in ("raw", "cal"):
            for cv in (1, 0):
                cnt = dict(last_word=0, modifier=0, wordnet_ancestor=0, same_as_text=0, other=0)
                n = 0
                for j, _ in pairs:
                    if S.combos[j]["comp"] != cv or not res[j][key][how]:
                        continue
                    n += 1
                    w = res[j][key][how][0][0]
                    parts = [S.words[p] for p in S.combos[j]["parts"]]
                    text = res[j].get(f"text:{q}", {}).get(how)
                    if w == parts[-1]:
                        cnt["last_word"] += 1
                    elif w in parts[:-1]:
                        cnt["modifier"] += 1
                    elif T.names_on(w, keep["anc"].get(j) or frozenset()):
                        cnt["wordnet_ancestor"] += 1
                    elif text and w == text[0][0] and not key.startswith("text"):
                        cnt["same_as_text"] += 1
                    else:
                        cnt["other"] += 1
                if n:
                    kinds.append(dict(readout=key, read=how, wordnet_says="compositional" if cv else "not compositional",
                                      n=n, **{k: round(v / n, 4) for k, v in cnt.items()}))
    heads = []
    for key in keys:
        for who, sel in (("real", [j for j, _ in pairs]), ("control", [i for _, i in pairs])):
            heads.append(dict(readout=key, who=who, head_lift=round(float(np.mean([res[r][key]["head"] for r in sel])), 4)))
    ex = []
    for j, i in pairs:
        if S.combos[j]["comp"] == 0:
            g = lambda r, k, h="cal": (res[r][k][h][0][0] if res[r][k][h] else "")
            ex.append(dict(phrase=S.phrase[j], control=S.phrase[i], wordnet=[S.words[c] for c in keep["cats"].get(j, [])],
                           text=g(j, "text:mean", "raw"), band=g(j, "band:mean", "raw"), state=g(j, "state:mean"),
                           specific=g(j, "specific:mean"), control_specific=g(i, "specific:mean"),
                           lift=res[j]["specific:mean"]["cat"]))
    ex = sorted([e for e in ex if e["lift"] is not None], key=lambda e: -e["lift"])
    return dict(gain=gain, kinds=kinds, heads=heads, examples=ex[:40])


# ====================================================================== maps
def layout3(Y, how, log):
    if how == "umap":
        try:
            import umap
            log(f"map: UMAP 3D of {len(Y)} points")
            return umap.UMAP(n_components=3, metric="cosine", n_neighbors=15, min_dist=0.3,
                             random_state=SEED).fit_transform(Y)
        except ImportError:
            log("map: umap-learn not installed, PCA")
    from sklearn.decomposition import PCA
    return PCA(3, random_state=SEED).fit_transform(Y)


def scale(p):
    p = p - p.mean(0)
    return p * (100.0 / np.percentile(np.linalg.norm(p, axis=1), 95))


def word_map(src, S, NM, ren, scores, findings, out):
    f = Path(src) / "map.json"
    if not f.exists():
        log(f"map: {f} not found, word map skipped")
        return
    M = json.loads(f.read_text())
    N = len(S.words)
    K = len(M["tree"]["l"])
    get = lambda how, i: ren.get(str(i), {}).get(how) or []
    for how in ("raw", "cal", "con"):
        M["tree"][how] = ["|".join(w for w, _ in get(how, N + i)) for i in range(K)]
        M["tree"]["agree_" + how] = [int(x) * 2 for x in scores[how]]
    M["tree"]["name"], M["tree"]["agree"] = M["tree"]["cal"], M["tree"]["agree_cal"]
    M["words"]["kind"] = [(get("cal", i) or [[""]])[0][0] for i in range(N)]
    M["words"]["kind_con"] = [(get("con", i) or [[""]])[0][0] for i in range(N)]
    M["meta"].update(names=dict(cal="calibrated", raw="as Qwen says it", con="against its sibling"),
                     kind_label="Asked what kind of thing it is, Qwen says (calibrated)",
                     title="Qwen's tree of words",
                     lede="Every word as Qwen holds it, joined into a tree. Branches named by Qwen, calibrated "
                          "against what it says of an empty slot; WordNet's taxonomy in cyan.",
                     other=dict(href="?data=runs/residue_map.json", label="Open the residue map"))
    M["findings"] = findings["words"]
    out.write_text(json.dumps(M, separators=(",", ":")))
    log(f"map: wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def residue_map(S, keep, RN, scores, findings, how, out):
    rows, Z = keep["rows"], keep["Z"]
    p = scale(layout3(keep["Y"].astype(np.float32), how, log))
    lexes, lex, path = [], [], []
    for r in rows:
        ss = residue.senses_of([S.words[x] for x in S.combos[r]["parts"]])
        ln = ss[0].lexname() if ss else "noun.Tops"
        if ln not in lexes:
            lexes.append(ln)
        lex.append(ln)
        path.append(">".join(x.lemmas()[0].name() for x in ss[0].hypernym_paths()[0]) if ss else "")
    lexes = sorted(lexes)
    N = len(rows)
    common_ = keep["common"]
    nm = lambda i: "|".join(w for w, _ in (RN["nodes"][i]["cal"] if RN else []))
    M = dict(meta=dict(model="Qwen/Qwen3-1.7B", block=8, layout=how, words=N, combos=0, types=TYPES,
                       title="Residue tree", kind_label="Its residue alone, asked what it means, Qwen says",
                       lede="Every WordNet compound as the part of its state that its own words do not explain, "
                            "with the shared 'known phrase' direction removed. Branches named by Qwen from the "
                            "blended residue (What does it mean?), calibrated.",
                       other=dict(href="?data=runs/map.json", label="Open the word map")),
             lex=lexes,
             words=dict(w=[S.phrase[r] for r in rows], lex=[lexes.index(x) for x in lex],
                        p=[round(float(x), 1) for x in p.ravel()],
                        kind=[(RN["each"][n]["cal"] or [[""]])[0][0] if RN else "" for n in range(N)], path=path),
             tree=dict(l=Z[:, 0].astype(int).tolist(), r=Z[:, 1].astype(int).tolist(),
                       h=[round(float(x), 4) for x in Z[:, 2]], n=Z[:, 3].astype(int).tolist(),
                       name=[nm(i) for i in range(len(Z))],
                       lcs=[(T.deepest(c).lemmas()[0].name() if c else "") for c in common_],
                       agree=[int(x) * 2 for x in scores] if scores is not None else [0] * len(Z)),
             combos=dict(t=[], parts=[], p=[], near=[], said=[], nov=[], comp=[], cat=[]),
             findings=findings["residue"])
    out.write_text(json.dumps(M, separators=(",", ":")))
    log(f"map: wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# ====================================================================== report
def table(rows, cols):
    if not rows:
        return ["(none)"]
    L = ["|" + "|".join(c for c, _ in cols) + "|", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        L.append("|" + "|".join(str(f(r)) for _, f in cols) + "|")
    return L


def report_md(R):
    L = ["# ConceptEyeTaxonomy2: report", "", "## Stage 1: the residue, no model", "",
         "### A. How much is one shared 'known phrase' direction?", "",
         "Matched pairs (a WordNet compound and its control with the same last word). *Residue win*: the real "
         "compound has more of its length outside its words' span. *Specific win*: the same after removing the "
         "chunk direction (estimated on the other half of the compounds). *Chunk win*: the chunk direction alone "
         "tells which is real.", ""]
    L += table(R["residue"]["chunk"], [("Words", lambda r: r["words"]), ("WordNet says", lambda r: r["wordnet_says"]),
                                      ("n", lambda r: r["n"]), ("Residue win", lambda r: r["residue_win"]),
                                      ("Residue gap", lambda r: r["residue_gap"]), ("Specific win", lambda r: r["specific_win"]),
                                      ("Specific gap", lambda r: r["specific_gap"]), ("Chunk win", lambda r: r["chunk_win"])])
    L += ["", "The chunk direction as a phrase detector (WordNet compounds against random combos, AUC):", ""]
    L += table(R["residue"]["detector"], [("Words", lambda r: r["words"]), ("Chunk direction", lambda r: r["auc_chunk"]),
                                         ("Residue size", lambda r: r["auc_residue"])])
    L += ["", f"Words the chunk direction points at: {', '.join(R['residue']['chunk_words'])}.",
          f"Away from it: {', '.join(R['residue']['chunk_words_negative'])}.", "",
          "### B. Does the residue point at WordNet's category?", "",
          "cos(state, nearest category word), real compound minus its control, against the real compound's "
          "categories (words 1-3 hypernym steps above any of its first 3 WordNet senses).", ""]
    L += table(R["residue"]["category"], [("State", lambda r: r["state"]), ("Words", lambda r: r["words"]),
                                         ("WordNet says", lambda r: r["wordnet_says"]), ("n", lambda r: r["n"]),
                                         ("Mean", lambda r: r["mean"]), ("95% CI", lambda r: r["ci95"]),
                                         ("Share > 0", lambda r: r["share_positive"])])
    L += ["", "Rank of the best category word among all 8,000 words by closeness to the specific residue:", ""]
    L += table(R["residue"]["category_rank"], [("Who", lambda r: r["who"]), ("WordNet says", lambda r: r["wordnet_says"]),
                                              ("n", lambda r: r["n"]), ("Median rank", lambda r: r["median_rank"]),
                                              ("In top 20", lambda r: r["top20"])])
    L += ["", "### C. Words nearest the residue", ""]
    L += table(R["residue"]["words"], [("Phrase", lambda r: r["phrase"]),
                                      ("WordNet compositional", lambda r: "yes" if r["comp"] else "no"),
                                      ("WordNet categories", lambda r: ", ".join(r["wordnet"])),
                                      ("Whole state near", lambda r: ", ".join(r["state_near"])),
                                      ("Specific residue near", lambda r: ", ".join(r["specific_near"]))])
    L += ["", "### D. Kinship: do WordNet-close compounds (no shared word) have close residues?", "",
          "Spearman between cosine and WordNet similarity (best Wu-Palmer over the compounds' first 3 senses).", ""]
    L += table(R["residue"]["kinship"], [("State", lambda r: r["state"]), ("Pairs", lambda r: r["pairs"]),
                                        ("rho", lambda r: r["rho"])])
    L += ["", "Nearest other compound with no shared word: its mean WordNet similarity.", ""]
    L += table(R["residue"]["nearest"], [("By", lambda r: r["state"]), ("n", lambda r: r["queries"]),
                                        ("Mean WordNet similarity", lambda r: r["mean_wordnet"])])
    if R.get("rename"):
        L += ["", "## Stage 2: Qwen", "", "### The word tree renamed", "",
              "Share of branches whose top name is a WordNet ancestor of every member, three readings of the same "
              "answers; chance = names shuffled among branches of the same size. *Distinct*: different top names / "
              "branches.", ""]
        L += table([dict(how=k, **v) for k, v in R["rename"].items()],
                   [("Reading", lambda r: r["how"]), ("On ancestry", lambda r: r["on"]), ("Shuffled", lambda r: r["null"]),
                    ("Distinct", lambda r: r["distinct"]), ("Most common names", lambda r: ", ".join(r["top_words"]))])
        L += ["", "By branch size (on ancestry):", ""]
        sizes = [b["sizes"] for b in R["rename"]["raw"]["by_size"]]
        L += ["|Reading|" + "|".join(sizes) + "|", "|---|" + "|".join("---:" for _ in sizes) + "|"]
        for k, v in R["rename"].items():
            L.append(f"|{k}|" + "|".join(str(b["on"]) for b in v["by_size"]) + "|")
    if R.get("readouts"):
        Ro = R["readouts"]
        L += ["", "### Six readouts of the same phrase", "",
              "Lift of WordNet's category words (log-probability over the untouched slot), real compound minus "
              "its control, per readout and question.", ""]
        L += table(Ro["gain"], [("Readout", lambda r: r["readout"]), ("WordNet says", lambda r: r["wordnet_says"]),
                                ("n", lambda r: r["n"]), ("Mean", lambda r: r["mean"]), ("95% CI", lambda r: r["ci95"]),
                                ("Share > 0", lambda r: r["share_positive"])])
        L += ["", "What the real compound's top answer is (raw = Qwen's top word, cal = calibrated):", ""]
        L += table(Ro["kinds"], [("Readout", lambda r: r["readout"]), ("Read", lambda r: r["read"]),
                                 ("WordNet says", lambda r: r["wordnet_says"]), ("n", lambda r: r["n"]),
                                 ("Last word", lambda r: r["last_word"]), ("Modifier", lambda r: r["modifier"]),
                                 ("WordNet ancestor", lambda r: r["wordnet_ancestor"]),
                                 ("Same as with the text", lambda r: r["same_as_text"]), ("Other", lambda r: r["other"])])
        L += ["", "Lift of the last word itself:", ""]
        L += table(Ro["heads"], [("Readout", lambda r: r["readout"]), ("Who", lambda r: r["who"]),
                                 ("Head lift", lambda r: r["head_lift"])])
        L += ["", "Non-compositional compounds, asked *What does the item above mean?* (sorted by the specific "
              "residue's category lift):", ""]
        L += table(Ro["examples"], [("Phrase", lambda r: r["phrase"]), ("WordNet", lambda r: ", ".join(r["wordnet"])),
                                    ("Text", lambda r: r["text"]), ("Band", lambda r: r["band"]),
                                    ("Block 8 state", lambda r: r["state"]), ("Specific residue", lambda r: r["specific"]),
                                    ("Control", lambda r: r["control"]),
                                    ("Control's residue", lambda r: r["control_specific"])])
    if R.get("residue_names"):
        v = R["residue_names"]
        L += ["", "### The residue tree's branches", "",
              f"Qwen's calibrated MEAN answer for a blended residue names a WordNet ancestor of every member compound: "
              f"{v['on']} (shuffled {v['null']}); distinct names {v['distinct']}; most common: {', '.join(v['top_words'])}.", ""]
    return "\n".join(L) + "\n"


def findings(R):
    rz = R["residue"]
    f2 = [x for x in rz["chunk"] if x["words"] == 2]
    w = []
    if R.get("rename"):
        for k, lab in (("raw", "as Qwen says it"), ("cal", "calibrated"), ("con", "against its sibling")):
            w.append([f"Branch names on WordNet's ancestry, {lab}", f"{100 * R['rename'][k]['on']:.0f}%",
                      f"shuffled {100 * R['rename'][k]['null']:.0f}%"])
    r = []
    for x in f2:
        r.append([f"Real beats control, residue size ({x['wordnet_says']})", f"{100 * x['residue_win']:.0f}%",
                  f"after removing the chunk direction {100 * x['specific_win']:.0f}%"])
    for x in rz["category"]:
        if x["state"] == "specific residue" and x["words"] == 2:
            r.append([f"Residue toward WordNet's category ({x['wordnet_says']})", f"{x['mean']:+.3f}",
                      f"CI {x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f}"])
    for x in rz["kinship"]:
        r.append([f"Kinship with WordNet: {x['state']}", f"{x['rho']:.3f}", ""])
    if R.get("residue_names"):
        r.append(["Residue branch names on WordNet's ancestry", f"{100 * R['residue_names']['on']:.0f}%",
                  f"shuffled {100 * R['residue_names']['null']:.0f}%"])
    return dict(words=w, residue=r)


# ====================================================================== main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=HERE.parent / "ConceptEyeTaxonomy" / "runs")
    p.add_argument("--runs", type=Path, default=HERE / "runs")
    p.add_argument("--n-each", type=int, default=1500, help="compounds per class in the readouts")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--layout", choices=["umap", "pca"], default="umap")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--fresh", action="store_true", help="ask Qwen again even if runs/ask.json exists")
    p.add_argument("--tiny", action="store_true", help="a tiny random Qwen (tests only)")
    run(p.parse_args())


def run(a):
    a.runs.mkdir(parents=True, exist_ok=True)
    V, NM, W, C = common.load(a.src)
    S = common.Space(V, W, C)
    rng = np.random.default_rng(SEED)
    R = {}
    R["residue"], keep = residue.analyse(S, log)
    keep["common"] = tree_common(keep["Z"], lambda n: keep["anc"][int(keep["rows"][n])] or frozenset())
    fa = a.runs / "ask.json"
    A = None
    if fa.exists() and not a.fresh:
        A = json.loads(fa.read_text())
    elif not a.no_qwen:
        import qwen
        lm = qwen.tiny() if a.tiny else qwen.Lm()
        Z = np.array(NM["Z"])
        A = dict(rename=ask_mod().rename(lm, W, Z, None, a.batch, log))
        A["readouts"] = ask_mod().readouts(lm, S, keep["cats"], a.n_each, a.batch, log)
        A["residues"] = ask_mod().residue_names(lm, S, keep, a.batch, log)
        fa.write_text(json.dumps(A))
    scores_w, scores_r = {}, None
    if A:
        Z = np.array(NM["Z"])
        common_w = tree_common(Z, lambda n: T.word_ancestry(S.words[n]))
        ren = {int(k): v for k, v in A["rename"].items()}
        R["rename"] = {}
        for how in ("raw", "cal", "con"):
            R["rename"][how], scores_w[how] = score_names(Z, common_w, {k: v[how] for k, v in ren.items()}, rng)
        R["readouts"] = summarise_readouts(S, A["readouts"], keep, rng)
        RN = A["residues"]
        nodes = {len(keep["rows"]) + i: v["cal"] for i, v in enumerate(RN["nodes"])}
        R["residue_names"], scores_r = score_names(keep["Z"], keep["common"], nodes, rng)
    (a.runs / "report.json").write_text(json.dumps(R, indent=1))
    (a.runs / "report.md").write_text(report_md(R))
    log(f"wrote {a.runs / 'report.md'}")
    F = findings(R)
    if A:
        word_map(a.src, S, NM, A["rename"], scores_w, F, a.runs / "map.json")
    residue_map(S, keep, A["residues"] if A else None, scores_r, F, a.layout, a.runs / "residue_map.json")
    return R


def ask_mod():
    import ask
    return ask


if __name__ == "__main__":
    main()
