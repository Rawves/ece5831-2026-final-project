# Why narrowband-trained models have higher EER than wideband-trained ones

Sources: `results/official_eval/{asv19,itw}` (official recipe, seed 1),
`results/itu_trained{,_itw}` (earlier recipe, seed 1), `results/subband/` (released
wideband checkpoints, sub-band ablation), `paper/main.tex`.

"WB-trained" = trained on RAW 16 kHz ASVspoof 2019 LA train.
"NB-trained" = trained on C1 (P.56 level → 8 kHz → IRS8 handset 300–3400 Hz → G.711), upsampled to 16 kHz on load.

---

## 1. The fair comparison: each model on its own channel

WB-trained scored on RAW vs NB-trained scored on C1 (its own domain). EER %.

| Model | ASV19 WB→RAW | ASV19 NB→C1 | ratio | ITW WB→RAW | ITW NB→C1 | ratio |
|---|---|---|---|---|---|---|
| AASIST (official) | 0.35 | 0.52 | 1.5× | 9.53 | 15.61 | 1.6× |
| Nes2Net (official) | 0.14 | 0.54 | 3.9× | 8.58 | 22.13 | 2.6× |
| TCM (official) | 0.24 | 0.42 | 1.8× | 6.77 | 17.89 | 2.6× |
| SLS (early recipe)* | 0.24 | 0.38 | 1.6× | 9.38 | 24.84 | 2.6× |
| **RawNet2 (official)** | **4.85** | **3.89** | **0.8×** | **43.80** | **33.85** | **0.8×** |

\*No official NB SLS run exists. The early-recipe runs show the same pattern for
all five models (AASIST 0.23→0.45, Nes2Net 0.37→0.81, TCM 0.27→0.58, RawNet2
6.13→5.74 on ASV19; RawNet2 44.2→33.8 on ITW).

**Pattern:** every XLS-R model is worse when trained and tested on narrowband, by
1.5–4× in-domain and ~1.6–2.6× on In-the-Wild. Two recipes, same direction.
RawNet2 is the only model that gets *better*.

## 2. The loss is information, not training mismatch

If NB-trained models were worse because of an optimisation or mismatch problem,
retraining on NB should beat a WB model that simply hears NB audio. On ITW it
doesn't (official recipe, all tested on C1):

| Model | WB-trained → C1 | NB-trained → C1 |
|---|---|---|
| AASIST | 14.96 | 15.61 |
| Nes2Net | 21.97 | 22.13 |
| TCM | 14.25 | 17.89 |

Retraining on the narrow band buys nothing. Both models hit the same floor,
so the floor is set by what is left in the 300–3400 Hz signal, not by how the
model was trained. **The removed band contained evidence that cannot be
recovered from what remains.**

(Side note: official WB models are already robust to NB on ASV19. AASIST WB
gives 0.35% on RAW and 0.31% on C1. The early-recipe WB AASIST gives 11.3% on
C1. The difference is RawBoost: its random notch and convolutive filtering
already teaches spectral-shape invariance.)

## 3. Which part of the removed band: below 300 Hz

From the sub-band ablation (released WB checkpoints). EER %:

| ASV19 | none | HP100 (<100 cut) | **HP300 (<300 cut)** | LP3400 (>3.4k cut) | F3 (both) |
|---|---|---|---|---|---|
| RawNet2 | 4.42 | 4.93 | **18.64** | 5.03 | 26.35 |
| TCM | 0.22 | 0.24 | **1.47** | 0.41 | 2.56 |
| SLS | 0.32 | 0.38 | **2.11** | 0.61 | 3.05 |
| Nes2Net | 0.12 | 0.15 | **0.31** | 0.20 | 0.86 |
| AASIST | 0.20 | 0.20 | 0.26 | 0.16 | 0.29 |

| ITW | none | HP100 | **HP300** | LP3400 | F3 |
|---|---|---|---|---|---|
| TCM | 11.34 | 12.04 | **21.65** | 16.24 | 33.08 |
| SLS | 10.16 | 10.49 | **17.39** | 13.19 | 25.49 |
| Nes2Net | 13.96 | 14.60 | **18.47** | 18.15 | 24.11 |
| AASIST | 13.83 | 13.88 | 13.84 | **16.52** | 17.10 |

Three things follow:

1. **HP100 costs nothing; HP300 costs a lot.** The evidence is not in
   sub-100 Hz content such as DC offset, mains hum or room rumble. It sits
   between **100 and 300 Hz**.
2. **100–300 Hz is the fundamental-frequency (F0) band.** Adult male F0 is about
   85–180 Hz and female F0 about 165–255 Hz. Cutting at 300 Hz removes the
   fundamental of almost every speaker, and the 2nd harmonic of most male
   speakers. That is the glottal-source / excitation information, the part
   that TTS and VC systems must regenerate with a vocoder.
3. **It transfers out of domain for the SSL models.** Removing <300 Hz hurts
   TCM, SLS and Nes2Net on ITW as much as on ASV19. So this is a real
   synthetic-speech cue, not an ASVspoof-specific artefact. AASIST is the partial
   exception: on ITW it leans more on >3.4 kHz.

### Literature that says the same thing

- **Xue et al. 2022** (arXiv 2208.01214), *F0 information + real/imaginary
  spectrogram*. On ASV19 LA eval, the **0–400 Hz band alone gives 1.21% EER
  against 4.80% for the full band**, using the same LPS features. Their stated
  reason: TTS/VC "have difficulty in simulating the F0 contours of real speech",
  and synthetic F0 is "too average". Their per-speaker plot puts the difference
  in 150–400 Hz, not 0–150 Hz, which matches our HP100-vs-HP300 split.
- **Salvi, Bestagini, Tubaro, EUSIPCO 2023**, *Towards frequency band
  explainability in synthetic speech detection*. Silence is trimmed with VAD,
  so this is not the silence shortcut. LIME on ASV19 LA marks **<1 kHz** (and
  ~8 kHz) as the decisive regions. Retraining on 0–1.6 kHz alone *beats* the
  full band (ResNet AUC 0.86 vs 0.76; RawNet2 0.98 vs 0.95). The low band
  specifically rescues the attacks the full band misses: A13 (DR 0.30→0.87),
  A14, A17 and A18.
- **Tak et al. Interspeech 2020** (sub-band classifier fusion). Spoofing
  artefacts are attack-specific and sub-band-local, and need high spectral
  resolution *in that band* to be seen. A band you remove is a band no
  classifier can use.
- **Müller et al. 2021**, *Speech is silver, silence is golden*. RawNet2 leans
  heavily on leading silence in ASV19 (EER 3.6% → 15.5% when silence is
  trimmed). This is relevant to the RawNet2 exception below.

## 4. Per-attack: the loss is spread across all attacks, worst for the VC attacks

NB-trained SSL models lose a little on *every* attack. Attacks that were
perfectly detected wideband (AASIST A09/A13 = 0.000%, TCM A09/A13 = 0.000%)
become non-zero. That points to a cue shared by all spoofs, which is what a
vocoder-regenerated excitation would be. The largest absolute increases are on
**A17, A18, A19**, the voice-conversion attacks:

| | Nes2Net WB→NB | TCM-early WB→NB | SLS-early WB→NB |
|---|---|---|---|
| A17 | 0.29 → 0.65 | 0.14 → 0.51 | 0.26 → 0.34 |
| A18 | 0.34 → 1.24 | 0.04 → 1.02 | 0.12 → 1.47 |
| A19 | 0.37 → 1.00 | 0.24 → 1.04 | 0.29 → 0.45 |

These are the same attacks Salvi et al. found are rescued by the 0–1.6 kHz band.

## 5. The exception: RawNet2 is better when trained narrowband

RawNet2 NB beats WB in its own domain (3.89 vs 4.85 on ASV19, 33.9 vs 43.8 on
ITW, in both recipes). This fits the same story, seen from the other side:

- **Its low-band cue is a shortcut, not a transferable cue.** On ASV19, cutting
  <300 Hz hurts the WB RawNet2 badly (4.9 → 18.6). On ITW, removing
  low frequencies *helps* it (51.8 → 44.8 at HP300 → 39.9 at HP1000). For the
  SSL models, the same cut hurts on ITW. So RawNet2's low-frequency evidence is
  ASVspoof-specific: silence, noise floor and level, as Müller et al. found. The
  SSL models' low-frequency evidence is about the voice itself.
- **It is also level-sensitive.** WB RawNet2 goes 4.85 → 10.67 from RAW to P0
  (P.56 level only), while the SSL models barely move. NB training data is
  P.56-normalised, so it removes the level cue as well.
- **Its front end makes those cues easy to pick up.** The 2021 baseline's
  20 mel-spaced sinc filters have edges at
  0, 94, 201, 322, 459, … 2901, 3385, 3934 … 8000 Hz. Three filters cover <322 Hz
  and five sit above 3.4 kHz, so about 40% of the front end is aimed at exactly
  what the phone channel removes. It is a 17M-parameter model trained from scratch
  with no pretrained prior, so it takes the easiest cue.
- NB training removes the shortcut (no <300 Hz, no level differences), which
  forces in-band cues that generalise better. That is why ITW improves by 10 pp.

The side effect: NB-trained RawNet2 scored on RAW wideband gives 63% EER with
AUC 0.34, an *inverted* ranking. Its out-of-band sinc channels were always silent
in training, so wideband energy there is treated as a spoof cue.

## 6. The common thread across models

> **A detector's narrowband penalty equals how much discriminative, transferable
> evidence it was drawing from outside 300–3400 Hz, and for the XLS-R models
> most of that evidence sits in the 100–300 Hz F0 band.**

- XLS-R models (AASIST, Nes2Net, TCM, SLS): their out-of-band evidence is
  genuine and transfers to ITW. Removing it is a pure loss, and retraining
  cannot recover it (§2). NB EER is 1.5–4× higher. The size of the penalty
  ranks with how much each model relied on <300 Hz in the sub-band
  ablation: TCM/SLS > Nes2Net > AASIST.
- RawNet2: its out-of-band evidence was an ASVspoof shortcut. Removing it is a
  regulariser, so NB EER is lower.

Why the F0 band carries evidence (mechanism, from the literature): TTS and VC
regenerate the excitation signal with a vocoder. F0 contours come out
over-smoothed ("too average", Xue 2022), and the lowest harmonics are where
pitch periodicity, jitter and harmonic phase are most strongly expressed and
best resolved. The telephone band starts at 300 Hz, so it removes the
fundamental for nearly every speaker. Downstream models only see pitch
indirectly, through the spacing of higher harmonics.

## 7. Caveats, and the experiment that would settle it

- The <300 vs >3400 Hz attribution (§3) comes from **WB checkpoints tested on
  filtered audio**, not from retraining. The NB-trained runs remove both edges
  at once (plus IRS8 shaping, P.56 level and G.711), so they cannot separate the
  two edges.
- WB training used RAW, not P0, so WB vs NB training also differs in level
  normalisation. For the SSL models RAW≈P0 at eval, so this is minor. For
  RawNet2 it is not minor (§5).
- One seed per model. ASV19 differences of a few tenths of a percent sit close to
  the CI widths. The ITW differences are large.
- **To settle it causally:** train each model on **HP300-only** and on
  **LP3400-only** data (official recipe, same seed). If the NB penalty comes
  mainly from <300 Hz, HP300-trained EER ≈ C1-trained EER and LP3400-trained
  ≈ WB. One extra condition, **HP100-trained**, would confirm that the 100–300 Hz
  F0 band, not sub-100 Hz noise, is the driver.
- The paper draft calls RawNet2's sinc front end "learnable". The ASVspoof 2021
  baseline uses fixed mel-scale sinc filters. Check this against the repo
  code before submission.

## 8. Testing the hypothesis "the WB model learned <300 Hz, so it copes with NB better"

**Hypothesis.** A WB-trained model sees <300 Hz during training and learns
important features there. When it is tested on narrowband, that knowledge still
helps. A NB-trained model never sees <300 Hz, never learns those features, and
so fails on narrowband.

### What it predicts

| # | Prediction | How to check it |
|---|---|---|
| P1 | On the **same NB test audio**, WB-trained beats NB-trained | WB/C1 vs NB/C1 EER, with 95% CIs |
| P2 | Most of the WB→NB gap is a **training** effect, not a test-signal effect | Split the gap: test-band loss = WB/C1 − WB/RAW; training effect = NB/C1 − WB/C1 |
| P3 | A WB model that learned <300 Hz features **keeps** its advantage when <300 Hz is missing at test time | Sub-band ablation: WB checkpoints on HP300 |

### P1: WB-trained vs NB-trained on the same narrowband audio (EER %)

| Recipe | Set | Model | WB/RAW | **WB/C1** | **NB/C1** | Test-band loss | Training effect | P1? |
|---|---|---|---|---|---|---|---|---|
| official | ASV19 | AASIST | 0.35 | 0.31 | 0.52 | −0.04 | +0.20 | yes |
| official | ASV19 | Nes2Net | 0.14 | 1.18 | 0.54 | +1.04 | −0.64 | **no** |
| official | ASV19 | TCM | 0.24 | 0.40 | 0.42 | +0.15 | +0.02 | tie |
| official | ASV19 | RawNet2 | 4.85 | 28.83 | 3.89 | +23.97 | −24.94 | **no** |
| official | ITW | AASIST | 9.53 | 14.96 | 15.61 | +5.43 | +0.66 | tie |
| official | ITW | Nes2Net | 8.58 | 21.97 | 22.13 | +13.39 | +0.15 | tie |
| official | ITW | TCM | 6.77 | 14.25 | 17.89 | +7.48 | +3.65 | yes |
| official | ITW | RawNet2 | 43.80 | 40.21 | 33.85 | −3.59 | −6.36 | **no** |
| early | ASV19 | AASIST | 0.23 | 11.34 | 0.45 | +11.11 | −10.89 | **no** |
| early | ASV19 | Nes2Net | 0.37 | 16.44 | 0.81 | +16.07 | −15.62 | **no** |
| early | ASV19 | TCM | 0.27 | 10.71 | 0.58 | +10.44 | −10.13 | **no** |
| early | ASV19 | SLS | 0.24 | 7.85 | 0.38 | +7.60 | −7.46 | **no** |
| early | ASV19 | RawNet2 | 6.13 | 30.86 | 5.74 | +24.73 | −25.13 | **no** |
| early | ITW | AASIST | 12.33 | 25.65 | 16.08 | +13.32 | −9.57 | **no** |
| early | ITW | Nes2Net | 10.50 | 21.98 | 25.54 | +11.48 | +3.56 | yes |
| early | ITW | TCM | 8.08 | 25.87 | 19.57 | +17.79 | −6.30 | **no** |
| early | ITW | SLS | 9.38 | 19.31 | 24.84 | +9.92 | +5.54 | yes |
| early | ITW | RawNet2 | 44.19 | 42.90 | 33.84 | −1.28 | −9.07 | **no** |

"yes"/"no" = 95% CIs do not overlap; "tie" = they overlap.
Tally: **4 yes, 3 tie, 11 no.** P1 is not supported in general.

### P2: where the gap comes from (official recipe, ITW, the cleanest case)

| Model | Total gap (NB/C1 − WB/RAW) | from test audio | from training |
|---|---|---|---|
| AASIST | 6.08 | 5.43 (89%) | 0.66 (11%) |
| Nes2Net | 13.55 | 13.39 (99%) | 0.15 (1%) |
| TCM | 11.12 | 7.48 (67%) | 3.65 (33%) |

Most of the gap is already there when the **WB-trained** model is given
narrowband audio. P2 is not supported. The audio, not the training, causes most
of the loss.

### P3: does knowing <300 Hz help once <300 Hz is gone?

The released WB checkpoints learned <300 Hz features on full-band training data.
Test them with that band removed (HP300) and they lose most of their advantage:
ASV19 TCM 0.24 → 1.47, SLS 0.38 → 2.11, RawNet2 4.93 → 18.64; ITW TCM
12.04 → 21.65, SLS 10.49 → 17.39. Features tuned to a band have nothing to act
on when the band is empty. P3 is not supported.

### Verdict

- **Correct part:** <300 Hz carries important evidence (§3), and a NB-trained
  model never learns it.
- **Not supported:** that a WB-trained model "still has some idea" of that band
  when tested on narrowband. Narrowband test audio has **no energy** below
  300 Hz, for either model. In 11 of 18 comparisons the NB-trained model is
  *better* on narrowband, and in the official ITW runs 67–99% of the gap appears
  before training changes at all.
- **Better statement:** NB-trained models score worse than WB-trained models because
  their **test audio** lacks the <300 Hz evidence, not because their training
  lacked it. Each model is best on the channel it was trained on, and the
  narrowband channel simply has less to find.
- **Where the hypothesis may hold partly:** TCM on ITW (official, 33% of the gap
  from training) and SLS/Nes2Net on ITW (early recipe). One plausible mechanism
  is the "missing fundamental": pitch is also encoded in the spacing of the
  harmonics *above* 300 Hz. A model that learned pitch cues with the fundamental
  present may read them from the harmonics better than a model that never saw the
  fundamental. This is a hypothesis; nothing above proves it.

### Experiments that would prove or disprove it directly

1. **Linear probe** (`eval/analyze_embeddings.py` already does this). Extract
   embeddings of the *same* C1 audio from the WB-trained and the NB-trained
   model, and train a fresh linear probe on each. If the WB embeddings give a
   lower probe EER, the WB front end encodes more spoof evidence in narrowband
   audio. That would directly support the hypothesis, even where the WB model's
   own head is miscalibrated.
2. **HP300 training.** Train on HP300 (only <300 Hz removed) and test on HP300.
   Compare with the WB model tested on HP300. If the WB model is equal or worse,
   the effect is information loss. If it is better, WB training transfers
   knowledge.
3. **Pitch probe.** Regress F0 (from the WB audio) from C1 embeddings of each
   model. If WB-trained embeddings predict F0 better from narrowband input, they
   learned to read pitch from the harmonics ("missing fundamental").

## 9. Other reasons, setting the <300 Hz argument aside

### Ruled out by the data

| Candidate | Test | Result |
|---|---|---|
| G.711 codec | B1 vs C1, every official run | change ≤ 0.12 pp everywhere → **no effect** |
| P.56 level normalisation (SSL models) | RAW vs P0 on WB-trained SSL models | ASV19 −0.05…+0.30 pp; ITW −0.48…+0.86 pp → **negligible** |
| 8 kHz round trip | F4 (polyphase, has the round trip) vs F1/F2/F5 (no round trip) | within ~1 pp, tracks leakage instead (RESULTS.md §3) → **negligible** |
| IRS8 handset shape (SSL models) | B1 vs flat F3, released checkpoints | ASV19 within 0.6 pp; ITW B1 is *less* harmful than F3 (TCM 22.7 vs 33.1) → **not extra harm** |

(Level and handset shape *do* matter for RawNet2: WB-trained RAW → P0 = +5.8 pp,
and B1 35.7 vs F3 26.4. See §5.)

### Reason A: the narrowband task is harder even on attacks seen in training

The dev set uses the **same attacks as training** (A01–A06), so a gap there
cannot be blamed on unseen attacks or on dataset shift. Best dev EER during
training (%):

| Model | WB-trained | NB-trained | ratio | Epochs to reach <1% (WB / NB) |
|---|---|---|---|---|
| AASIST (official, dev_aug) | 0.040 | 0.237 | 6× | 3 / 11 |
| Nes2Net (official, clean dev) | 0.002 | 0.124 | ~60× | 4 / 13 |
| TCM (official, dev_aug) | 0.075 | 0.595 | 8× | 2 / 14 |
| AASIST (early) | 0.002 | 0.040 | 20× | 2 / 3 |
| Nes2Net (early) | 0.040 | 0.314 | 8× | 2 / 6 |
| TCM (early) | 0.002 | 0.314 | ~150× | 1 / 1 |
| SLS (early) | 0.007 | 0.117 | 17× | 1 / 1 |
| RawNet2 (official) | 0.668 | 0.738 | 1.1× | 21 / 44 |

The NB-trained SSL models also stop at a higher training loss (official, minimum:
AASIST 0.0017 vs 0.00015, Nes2Net 0.0073 vs 0.0008, TCM 0.0055 vs 0.00045, about
10×). They converge slower, fit the training data less well, and separate the
same attacks less cleanly. That is the signature of **less class-separating
information in the input**. It comes from the training curves and is independent
of the eval sets and the sub-band test.

Caveat: dev_aug for NB runs uses RawBoost at 8 kHz, so it is not identical to the
WB augmentation. Nes2Net's *clean* dev shows the same thing (0.002 vs 0.124).

### Reason B: the top band (>3.4 kHz) carries evidence too, mostly on real-world data

Cutting only >3.4 kHz (LP3400, released checkpoints), EER change vs unfiltered:

| | AASIST | Nes2Net | TCM | SLS |
|---|---|---|---|---|
| ASV19 | −0.04 | +0.08 | +0.19 | +0.29 |
| **ITW** | **+2.69** | **+4.19** | **+4.90** | **+3.03** |

On In-the-Wild, the top band is worth 3–5 pp for every SSL model. For AASIST it
is the *only* edge that matters (cutting <300 Hz = +0.01). For Nes2Net it
matters as much as <300 Hz.

Per attack, the NB-trained models lose the most on **A07 and A16**:
Nes2Net A07 0.017 → 0.081, A16 0.024 → 0.163; TCM A07 0.017 → 0.122,
A16 0.041 → 0.204. Salvi et al. (EUSIPCO 2023) found exactly these attacks
(A07, A16, plus A19) perfectly detected from **6.4–8 kHz alone** (detection rate 1.00).
Tak et al. (2020) found A19 detectable only from 3.2–8 kHz. Vocoder and
waveform-generation artefacts (aliasing, upsampling residue, noise-like high
band) live up there, and the 8 kHz telephone rate removes everything above 4 kHz.

### Reason C: the two band edges back each other up, and the phone band removes both

If the two edges carried independent evidence, cutting both would cost the sum of
cutting each. It costs **more**, for every SSL model on both datasets:

| | cut <300 | cut >3.4k | sum | cut both (F3) | both / sum |
|---|---|---|---|---|---|
| ASV19 Nes2Net | +0.19 | +0.08 | +0.28 | +0.74 | 2.7× |
| ASV19 TCM | +1.25 | +0.19 | +1.44 | +2.34 | 1.6× |
| ASV19 SLS | +1.79 | +0.29 | +2.08 | +2.73 | 1.3× |
| ITW AASIST | +0.01 | +2.69 | +2.70 | +3.27 | 1.2× |
| ITW Nes2Net | +4.51 | +4.19 | +8.70 | +10.15 | 1.2× |
| ITW TCM | +10.31 | +4.90 | +15.21 | +21.74 | 1.4× |
| ITW SLS | +7.23 | +3.03 | +10.25 | +15.33 | 1.5× |

Super-additive means **redundant**: when one edge is cut, the model falls back on
the other, so either cut alone looks moderate. The telephone channel cuts both,
removing the backup as well, so the loss is bigger than either sub-band
experiment suggests. This also explains why no single edge accounts for the full
narrowband penalty. (LCNN is the exception, sub-additive at 0.4–0.75×.)

### Reason D (plausible, not proven): XLS-R was pretrained on wideband speech

All four SSL models share XLS-R 300M. It was pretrained on 436K hours, of which only
BABEL (~1K hours, ~0.2%) is telephone speech. Fine-tuning runs at lr 1e-6 to
2.5e-7, so the front end moves very little from its pretrained state.
Narrowband input is therefore out of distribution for the representation all
four models depend on. This fits Reason A (slower convergence, higher loss floor),
but the data cannot yet separate it from plain information loss. A linear probe
on frozen XLS-R features of WB vs NB audio would separate them (§8, experiment 1).

### Summary

| Reason | Evidence strength | Applies to |
|---|---|---|
| A. Less separable input, even on seen attacks | **strong** (training logs, 7/7 SSL runs) | all SSL; not RawNet2 |
| B. >3.4 kHz evidence lost | **strong on ITW**, weak on ASV19 | all SSL, AASIST most |
| C. Redundant edges both removed | **strong** (super-additive in 7/7 SSL cases shown) | all SSL |
| D. Wideband-pretrained front end | plausible, untested | all SSL |
| Codec, level, 8 kHz rate, handset shape | ruled out for SSL | — |

## 10. "XLS-R saw almost no telephone audio, so NB training should help a lot. Why doesn't it?"

XLS-R's telephone share is BABEL, ~1K of 436K hours = **~0.2%**.

### The prediction does hold, but only when the WB model has no filtering augmentation

There are two separate problems, and they behave differently:

1. **Mismatch:** the model never saw band-limited audio. This is large, and it
   can be fixed by NB training or by augmentation.
2. **Information loss:** the evidence is not in the signal. This cannot be fixed (§2, §9A).

**Correction:** the two recipes differ in more than RawBoost. See "Early vs official:
every difference" below. The augmentation in each run:

| Run | Augmentation on WB training data | Removes random frequency bands? |
|---|---|---|
| early (all models) | none | no |
| official AASIST, TCM | RawBoost algo 5 (LnL convolutive + ISD) | **yes**: 5 random notches, 20–8000 Hz, 100–1000 Hz wide |
| official Nes2Net | RawBoost algo 4 (LnL + ISD + SSI) | **yes** |
| official SLS | RawBoost algo 3 (SSI additive noise only) | **no** |

ASV19 EER %: WB-trained on RAW → WB-trained on C1 → NB-trained on C1:

| Run | WB/RAW | WB/C1 (mismatch) | NB/C1 | Gain from NB training |
|---|---|---|---|---|
| early AASIST | 0.23 | **11.34** | 0.45 | **25×** |
| early Nes2Net | 0.37 | **16.44** | 0.81 | **20×** |
| early TCM | 0.27 | **10.71** | 0.58 | **18×** |
| early SLS | 0.24 | **7.85** | 0.38 | **21×** |
| official AASIST (filtering aug) | 0.35 | 0.31 | 0.52 | none |
| official TCM (filtering aug) | 0.24 | 0.40 | 0.42 | none |
| official Nes2Net (filtering aug) | 0.14 | 1.18 | 0.54 | 2× |
| official SLS (noise-only aug) | 0.22 | **3.71** | — | (no NB run) |

**Reading:**
- Without augmentation, XLS-R models *do* fail on narrowband (11–16% EER from
  ~0.3%). NB training then gives a 20× gain. That is your prediction, and it holds.
- With RawBoost's random band-removal, the WB model has already learned not to
  depend on any one band. The mismatch problem is solved before NB training
  starts, so NB training has nothing left to fix. Only the information-loss
  floor remains.
- SLS is a natural control. Same XLS-R and the same official recipe family, but its
  augmentation is noise-only, with no filtering. It is the one official WB model
  that still degrades 17× on C1 (0.22 → 3.71).

On ITW the early recipe gives a smaller, mixed picture: AASIST 25.65 → 16.08 and
TCM 25.87 → 19.57 gain from NB training, while Nes2Net and SLS do not. Out-of-domain,
the information floor (~15–25%) sits close to the mismatch level, so there is
less room for NB training to show a gain.

### Early vs official: every difference (from config.json / DONE.json)

**Same in both:** learning rate, batch size, optimizer (Adam), weight decay,
loss (weighted CE, 0.1/0.9), input window, model architecture, train/dev data.

**Different:**

| | Early | Official |
|---|---|---|
| RawBoost | none (all models) | AASIST/TCM algo 5, Nes2Net algo 4, SLS algo 3, **RawNet2 none** |
| Stopping | dev EER stalls 7 epochs (max 50) | AASIST/Nes2Net/RawNet2 fixed 100; TCM dev_aug loss stall (max 75); SLS train-loss stall, patience 1 |
| Epochs run (WB / NB) | AASIST 20/24, Nes2Net 13/21, TCM 12/12, SLS 10/19, RawNet2 28/23 | AASIST 100/100, Nes2Net 100/100, TCM 21/25, SLS 5/–, RawNet2 100/100 |
| Checkpoint selection | single epoch with lowest clean dev EER | AASIST lowest dev_aug loss; Nes2Net mean of 3 epochs; TCM mean of 5 epochs; RawNet2 best dev accuracy; SLS lowest train loss |
| Epoch(s) kept (WB / NB) | AASIST 13/17, Nes2Net 6/14, TCM 5/5, SLS 3/–, RawNet2 21/16 | AASIST 45/96, Nes2Net {54,65,69}/{37,52,71}, TCM {8,13–16}/{15,18–23}, SLS 4/–, RawNet2 58/90 |
| Dev set | clean | RawBoost-augmented (except RawNet2, and Nes2Net also clean) |
| Training code | own `train/train.py` | each repo's `main.py` logic via `train/official.py` |

### Can epochs explain the robustness instead of RawBoost?

The data points against it, but does not rule it out:

1. **RawNet2 is a no-RawBoost control.** It has no RawBoost in either recipe, but
   its epochs go from 28 to 100 and its selection changes. The WB model still
   collapses on C1 in both (30.86 → 28.83). More training did not make it robust.
   Caveat: RawNet2 is not an XLS-R model.
2. **SLS is roughly epoch-matched.** The early checkpoint is from epoch 3 and the
   official one from epoch 4. The official run adds noise-only RawBoost: C1
   7.85 → 3.71. Augmentation alone halves the damage at about the same training length.
3. **TCM epochs change little.** The early checkpoint is from epoch 5; the official
   one averages epochs 8–16, so 2–3× more training. Yet C1 drops from 10.71 to 0.40
   (27×). That is too large for the epoch change alone.
4. **Early WB models were not undertrained.** Their clean dev EER was already
   0.002–0.04%, so they had fit the task. Their weakness on NB is about
   robustness, not under-training.

**Clean test (not yet run):** train official TCM WB with RawBoost **off**
(algo 0), with everything else unchanged. It is the cheapest SSL run, ~21 epochs
× 18 min ≈ 6–7 h. If C1 EER returns to ~10%, RawBoost is the cause. If it stays
~0.4%, the official recipe's other settings are.

### SLS: the one XLS-R model whose official augmentation never cuts bands

Official SLS uses RawBoost algo 3 (coloured additive noise only, no band
removal). WB-trained, RAW → C1:

| Set | Model | Aug | EER RAW → C1 | Bona fide score mean/sd | Spoof score mean/sd | d′ |
|---|---|---|---|---|---|---|
| ASV19 | AASIST | band-cut | 0.35 → 0.31 (0.9×) | 4.56/0.38 → 4.64/0.42 | −4.11 → −4.02 | 15.1 → 15.4 |
| ASV19 | TCM | band-cut | 0.24 → 0.40 (1.6×) | 4.65/0.32 → 3.86/0.75 | −3.63 → −4.09 | 9.6 → 11.4 |
| ASV19 | Nes2Net | band-cut | 0.14 → 1.18 (8.7×) | 6.91/0.37 → 3.79/1.89 | −3.33 → −3.35 | 17.9 → 5.2 |
| ASV19 | **SLS** | **noise only** | 0.22 → 3.71 (**17×**) | −0.03/0.40 → **−4.08/3.97** | −16.08 → −14.72 | 9.4 → 3.4 |
| ASV19 | SLS early | none | 0.24 → 7.85 (32×) | −0.02/0.25 → −5.88/2.99 | −15.62 → −13.76 | 6.7 → 2.9 |
| ITW | AASIST | band-cut | 9.53 → 14.96 (1.6×) | | | |
| ITW | TCM | band-cut | 6.77 → 14.25 (2.1×) | | | |
| ITW | Nes2Net | band-cut | 8.58 → 21.97 (2.6×) | | | |
| ITW | **SLS** | **noise only** | 8.86 → 18.03 (**2.0×**) | | | |
| ITW | SLS early | none | 9.38 → 19.31 (2.1×) | | | |

What it supports:
1. **In-domain, the model without band-cutting degrades most** (17×, vs 0.9× and
   1.6× for AASIST and TCM). Nes2Net is the counterexample: it has band-cutting
   but still drops 8.7×. So band-cutting is not *sufficient* on its own; the
   back end and recipe also matter.
2. **What the in-domain drop looks like:** the **bona fide** scores move toward the
   spoof side and spread out ~10× (SLS sd 0.40 → 3.97), while the spoof scores
   barely move. Real narrowband speech gets treated as suspicious; spoofs are not
   harder to catch. Every SLS attack degrades by a similar amount (A13 aside),
   because per-attack EER shares the same bona fide set. This is the mismatch
   signature: the model learned "full bandwidth ⇒ real". Nes2Net shows the same
   signature at a smaller size; AASIST shows none.
3. **On ITW, augmentation type makes no difference:** SLS noise-only 2.0×, SLS
   with no augmentation 2.1×, band-cut models 1.6–2.6×. Out of domain the drop is
   the same whatever the augmentation, which fits ITW's drop being information
   loss rather than mismatch.
4. Noise-only augmentation still halves the in-domain drop compared with no
   augmentation at a similar checkpoint epoch (3 vs 4): 7.85 → 3.71. Augmentation in
   general helps, not only band-cutting.

Limits: SLS also differs in back end (23M parameters), training length (5
epochs) and selection (lowest train loss, no dev set), so it is one suggestive
data point, not a controlled test. There is no official NB-trained SLS. That run
is cheap (~5 epochs × 27 min ≈ 2–3 h) and would show whether NB training removes
SLS's in-domain drop and where its ITW floor sits.

### What the literature says

- **Fine-tuning recovers most of a telephone mismatch, even without telephone
  pretraining.** Hsu et al. 2021 (*Robust wav2vec 2.0*) pretrained on non-telephone
  data and tested on Switchboard (8 kHz telephone), RT03 WER:
  - Fine-tuned on read speech (LibriSpeech), no telephone data anywhere: **34.6–36.5**
  - Fine-tuned on 10 h of Switchboard, pretraining still non-telephone: **15.6–18.7**
  - Fine-tuned on Switchboard **and** pretrained with Switchboard+Fisher: **10.8–11.0**

  So most of the gap closes at fine-tuning, which is what our early-recipe NB runs
  show. A smaller part closes only when the *pretraining* includes telephone audio.
  This is the part of your intuition that may still be untested here (see below).
- **XLS-R + augmentation already handles telephony channels.** Tak et al. 2022
  (*wav2vec 2.0 and data augmentation*, Odyssey) trained only on wideband 2019 LA.
  On ASVspoof 2021 LA, whose trials are transmitted over telephony/VoIP codecs:
  sinc-front-end AASIST 11.47% → XLS-R front end 6.15% → XLS-R + augmentation
  **0.82%**. That is the same pattern as our official runs.
- **RawBoost is designed for this.** Tak et al. ICASSP 2022: it models nuisance
  variability "stemming from, e.g., encoding, transmission, microphones and
  amplifiers" and is "designed for telephony scenarios", with no external
  data needed.
- **Our fine-tuning updates the whole of XLS-R** (317M trainable parameters in
  every SSL run), so the front end itself adapts. It is not frozen.

### What is still open: telephone *pretraining*

Hsu et al. suggest a remaining gain that only in-domain pretraining gives. A
direct test, with no new model code: swap XLS-R for
`facebook/wav2vec2-large-robust`. It has the same wav2vec 2.0 large architecture
and was pretrained on LibriLight + CommonVoice + **Switchboard + Fisher**
(~2.3K hours of telephone). Train it NB with the official AASIST recipe. If it beats
NB-trained XLS-R-AASIST on C1, the low telephone share in XLS-R pretraining was
costing something. If it doesn't, the information floor is the whole story.
(Caveat: it is English-only, so ITW, which is English, is the fairer test set.)

## Sources

- Xue et al., *Audio Deepfake Detection Based on a Combination of F0 Information and Real Plus Imaginary Spectrogram Features*, 2022 — https://arxiv.org/abs/2208.01214
- Salvi, Bestagini, Tubaro, *Towards Frequency Band Explainability in Synthetic Speech Detection*, EUSIPCO 2023 — https://re.public.polimi.it/bitstream/11311/1261049/1/Towards_Frequency_Band_Explainability_in_Synthetic_Speech_Detection.pdf
- Tak et al., *Spoofing Attack Detection using the Non-linear Fusion of Sub-band Classifiers*, Interspeech 2020 — https://arxiv.org/abs/2005.10393
- Müller et al., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, ASVspoof 2021 — https://arxiv.org/abs/2106.12914
- Babu et al., *XLS-R*, 2021 (pretraining data) — https://arxiv.org/abs/2111.09296
- Hsu et al., *Robust wav2vec 2.0: Analyzing Domain Shift in Self-Supervised Pre-Training*, Interspeech 2021 — https://arxiv.org/abs/2104.01027
- Tak et al., *Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation*, Odyssey 2022 — https://arxiv.org/abs/2202.12233
- Tak et al., *RawBoost*, ICASSP 2022 — https://arxiv.org/abs/2111.04433
