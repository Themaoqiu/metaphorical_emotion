# Datasets (VLA-MT / metathinker)

One folder per dataset. Each has `MANIFEST.md` (source + revision, files, columns,
exact label counts, image coverage, licence, problems) and the untouched download
under `raw/`. Converted pipeline JSONL lives next to `raw/` once a loader exists
(only `metmeme/` so far). Folders are gitignored (`data/*/`).

Status as of 2026-11-29.

## Role in the study

| Role | Datasets |
|---|---|
| In-domain train + test | MET-Meme (train / test) |
| OOD metaphor bench (never trained on) | MultiMET, MultiCMET, MultiMM, EmoMeta, II-Bench, CII-Bench, (M3R-Bench: repo 404) |
| OOD general-emotion bench (unseen taxonomy) | EmoSet (Mikels-8), EEmo-Bench (Ekman-7) |
| Train: human emotion labels | MET-Meme train, MOOD, Memotion |
| Train: figurative structure, emotion re-labelled by readers | MemeCap, Hummus, YesBut, YesBut-V2, NYCartoon, SemEval-21 T6 |
| Blocked / not used | V-FLUTE, ImageMet (EMNLP'25), FigMemes, YesBut-Liang |

## Overview

| Folder | Rows | Emotion / sentiment labels | Metaphor info | Images | Status |
|---|---|---|---|---|---|
| metmeme | 6016 / 2007 / 2007 | 7 cls, human (no neutral) | occurrence + T/S (~59% of zh metaphors are homophone puns) | all | converted |
| mood | 10,005 (no official split) | Ekman-6 + polarity, human | — | all | done |
| memotion | 5593 / 699 / 700 (MMSoc re-split) | 5-level sentiment + humour/sarcasm/offense, human | — | all | done |
| memecap | 5823 trainval / 559 test | none | human metaphor-meaning pairs | all | done |
| hummus | 1000 (251 cartoons) | none | met_class Yes 332 / No 372 / borderline 236; figure types | all | done |
| yesbut | 1084 (satirical only) | none | satire descriptions | all | done |
| yesbut_v2 | 1262 | none | narrative / contradiction / philosophy | all (via Drive) | done |
| nycartoon | 2340 / 130 / 131 (explanation cfg) | none | joke explanations | all | done |
| semeval21t6 | 687 / 63 / 200 | 22 persuasion techniques (incl. appeal to emotion / fear) | — | all | done |
| multimet | 10,437 (ads 4064, FB 1875, TW 4498) | 5-level valence; NaN for most literal social posts | occurrence + T/S | all but 1 | done |
| multicmet | ZH_pbs 6900 + ZH_ifs 6920 | 3 cls | occurrence + domains | ZH_pbs fetch ~78% ok, running; ZH_ifs login-gated | partial |
| multimm | CN 4397 + EN 4064 | 3 cls | occurrence + T/S | all | done; split issue |
| emometa | 5000 (all metaphor) | 10 cls = our hub set | T/S | 360 local; ~3200 shared with MultiCMET fetch; rest URLs | partial |
| iibench | dev 35 / test 1399 | 3 cls per image (Neutral 789 / Neg 414 / Pos 196) | rhetoric tags | all | done; MCQ answers hidden on test |
| ciibench | dev 35 / test 765 | 3 cls (zh: 中性/消极/积极) | rhetoric + meaning | all | done |
| emoset | test 17,716 (+ train/val metadata) | Mikels-8 | — | test only | done (by design) |
| eemo | 1960 images / 4421 Qs | Ekman-7 top-3 + VAD | — | all | done |
| imagemet | — | — | — | — | WRONG dataset downloaded (AndreaJaunarena, unrelated); EMNLP'25 needs author access |
| vflute | — | — | — | — | HF gated: accept terms + HF_TOKEN |
| figmemes | splits only | — | labels behind request form | /pol/ archive 403 | blocked |
| yesbut_liang | 348 test | none | contradiction / moral MCQ | all | done; CC BY-NC-ND, recommend not using |

## Known problems to handle in loaders

- **MET-Meme**: 70 groups of byte-identical images, 38 across splits, 20 with conflicting labels. Layer 0 drops the train-side copies; test stays complete.
- **MultiMM**: HEAD split CSVs are placeholders (authors now recommend 10-fold CV). Originals recovered from commit 80da7f29 into `multimm/raw_history/`: 6837 / 811 / 814, not the README's 6768 / 846 / 847. One EN id in both train and val; 7 EN_train rows disagree with EN.xlsx; mixed encodings.
- **MultiMM-EN = MultiMET ads**: 4063 / 4064 images byte-identical. Report them as one pool, not two independent benches.
- **MultiMET**: row 0 of each xlsx is a legend; social posts code metaphor 1 = yes / 2 = no (ads use 1/0); sentiment mostly missing on literal social posts.
- **EmoMeta / MultiCMET**: 3200 EmoMeta rows share ids and URLs with MultiCMET ZH_pbs; EmoMeta is all-metaphor.
- **MultiCMET ZH_ifs**: images only from AI Studio dataset 102279 (4.8 GB, Baidu login). Pic_id duplicates 2834.jpg, 4581.jpg have conflicting labels.
- **MOOD**: no split file; 10,005 rows vs paper's 10,004. Make our own uid-seeded split.
- **Memotion**: MOOD's Drive zip also carried a Memotion-7k copy (deleted from extraction). MET-Meme EN may include Memotion images (unverified) -> pHash in Layer 0.
