# ConceptEyeTaxonomy2

![pic](pic.png)

What is in the part of a phrase that its words do not explain?

[ConceptEyeTaxonomy](https://github.com/anttiluode/ConceptEyeTaxonomy) found that a real compound's state
(Qwen3-1.7B, block 8, at its last word) leaves the span of its own words more than a control with the same
last word and random modifiers: *straw man* more than *lantern man*. That holds in about 80% of matched pairs,
even when Qwen's one-word answer is the same for both. It also held almost as strongly for compositional
compounds (*fire truck*: 0.68 of the state outside the span) as for idioms (*hot dog*: 0.72). So most of the
extra looks like "this is a phrase I know", and the part that could be meaning is the smaller gap on top.

This repo separates the two, then asks Qwen what each part holds. It also fixes the word tree's names: in the
first run every upper branch was called *object*, *noun* or *concept*, which are what Qwen says of an empty
slot.

## Stage 1, no model (`residue.py`)

For every phrase: its centred state c, the projection P onto its words' own states, the residue
r = (I − P)c, the **chunk direction** f (mean residue of real compounds minus mean residue of their controls,
estimated on the other half of the compounds, split by last word), and the **specific residue**
s = (I − P)(r − (r·f)f).

- **A. Chunk.** Matched real-vs-control wins before and after removing f, and f alone as a phrase detector
  against random combos. If removing one direction takes the 80% down to about 50%, the extra was mostly
  familiarity. The words f points at are listed.
- **B. Category.** Does s point at WordNet's category for the compound (*lip service* → deceit, *jet lag* →
  fatigue) more than the control's s points at the same category? Compared with the full state and the raw
  residue. Also the rank of the category word among all 8,000 words.
- **C. Words.** The words nearest each residue, for *lip service*, *straw man*, *free will* and the rest.
- **D. Kinship.** Do compounds that WordNet puts close together, with no word in common, have close specific
  residues? The controls' residues on the same pairs are the null.
- **E. Tree.** Ward tree and 3D map of the specific residues of all ~15,000 WordNet compounds: the taxonomy
  of residues.

## Stage 2, Qwen (`ask.py`)

1. **Word tree renamed.** The same branches asked again ("What kind of thing is the item above?"), read three
   ways:
   - as Qwen says it (as before);
   - **calibrated**: log p(word | branch) − log p(word | empty slot), with a floor of p ≥ 0.001;
   - **against its sibling**: log p(word | branch) − log p(word | the other half of its parent). That is
     Sihti's move on the tree: name a branch by its residue against its sibling.
2. **Six readouts of the same phrase**, for 1,500 compositional and 1,500 non-compositional compounds and
   their controls, each asked KIND, NAME and *What does the item above mean?*:
   - **band**: every layer from the embedding to block 12, as before. The slot literally becomes the last
     word's token.
   - **state**: block 8 only. Earlier layers keep the slot's own word.
   - **residue**: block 8 only, the average phrase plus r, at the state's length.
   - **specific**: the same with s.
   - **random**: the same with a random direction outside the words' span (null).
   - **text**: the phrase itself in the prompt (ceiling).

   Scored by what the answer is (the last word, a modifier, a WordNet ancestor, the same as with the text),
   and by how much each readout raises WordNet's category words over the empty slot, real minus control.
3. **The residue tree named.** Each compound's specific residue, and each branch of the residue tree, written
   at block 8 and asked what it means.

## Run it

Clone it next to ConceptEyeTaxonomy, whose run left `runs/words.npy` and `runs/combos.npy` on your machine:

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/ConceptEyeTaxonomy2.git
cd ConceptEyeTaxonomy2
python3.13 -m pip install -r requirements.txt
python3.13 run.py                  # stage 1 a few minutes, Qwen perhaps 10, UMAP a couple
python3.13 -m http.server          # http://localhost:8000 (word map), ?data=runs/residue_map.json
```

- `--src PATH` if ConceptEyeTaxonomy's runs folder is elsewhere.
- `--no-qwen` runs stage 1 and the maps only.
- Offline checks: `python3.13 -m unittest -v`.
  - Stage 1 on a cache built to contain a chunk direction and category-pointing compounds: both are found,
    and the chunk accounts for most of the gap.
  - Stage 1 on a cache with neither: neither is found.
  - A tiny random Qwen runs the whole pipeline.

Push `runs/report.md`, `runs/report.json`, `runs/map.json`, `runs/residue_map.json` (and `runs/ask.json` if
you like).

## What would mean what

- After removing f, real compounds still beat their controls on the specific residue well above 50%: there is
  phrase-specific structure beyond familiarity. Near 50%: the extra was one shared direction.
- **B** positive for non-compositional compounds and not for compositional ones: the leftover carries the
  idiom's meaning in WordNet's sense.
- **D** above the controls' residues: residues of related idioms are related to each other, without sharing
  a word.
- In stage 2, *specific* raising the category over its control while *random* does not: Qwen can read the
  meaning back out of the leftover alone. *text* is the ceiling, *band* is the old instrument.

## Status

Code, tested offline only. No Qwen numbers yet; the report is written by the first real run.

## Files

- `run.py`: stages, scoring, report, maps
- `common.py`: the cache and the residue arithmetic
- `residue.py`: stage 1
- `ask.py`: stage 2
- `qwen.py`: reading and writing Qwen, plus writing into chosen layers, the text prompt, and calibrated and
  sibling readings on the GPU
- `taxonomy.py`: WordNet
- `index.html`: the viewer, for both maps
- `test_residue.py`: offline checks
