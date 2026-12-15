# Dataset

The project uses two public datasets. They are large (several GB each) and have their own licences,
so this folder documents them instead of copying the audio.

| Dataset | What it is | Use | Download |
|---|---|---|---|
| ASVspoof 2019 LA | 16 kHz clean speech; real (VCTK) and fake (TTS/VC attacks A01–A19) | train, dev, eval | https://datashare.ed.ac.uk/handle/10283/3336 |
| In-the-Wild | real and fake recordings of 58 public figures, collected online | test only | https://deepfake-total.com/in_the_wild |

## Sizes

| Set | Full | Fixed 40 % subset used for ECAPA-TDNN |
|---|---|---|
| ASVspoof 2019 LA train | 25,380 (2,580 real / 22,800 fake) | 10,152 |
| ASVspoof 2019 LA dev | 24,844 | 9,935 |
| ASVspoof 2019 LA eval | 71,237 (7,355 real / 63,882 fake) | 28,500 (2,942 real / 25,558 fake) |
| In-the-Wild | 31,778 (19,963 real / 11,815 fake) | 12,710 (7,985 real / 4,725 fake) |

## The 40 % subset

`src/eval/make_subset.py --fraction 0.4` (run for all four protocols by `src/eval/make_subset_protocols.sh`)
keeps `round(0.4 × n)` trials of every (label, attack) group, drawn with a fixed seed (0). The real/fake ratio
and each attack's share are unchanged, and the same clips are used for every model, condition and training run.
The subset is fully defined by the official protocol files plus this script, so it can be rebuilt exactly.

## Phone-channel versions

Every clip of both datasets was processed into four conditions with the ITU-T G.191 reference tools
(see `src/simulator/README.md`). File names and durations are unchanged, so the official protocol files
apply to every condition.

| Condition | Chain | Rate |
|---|---|---|
| `RAW` | original clip | 16 kHz |
| `P0` | + P.56 active-speech level, −26 dBov | 16 kHz |
| `B1` | + IRS8 handset send response (ITU-T P.48), ≈300–3400 Hz | 8 kHz |
| `C1` | + G.711 µ-law codec | 8 kHz |

For model input, 8 kHz audio is resampled to 16 kHz on load by the same loader used in training and scoring.
