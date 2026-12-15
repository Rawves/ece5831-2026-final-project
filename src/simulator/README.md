# Phone-call simulator (ITU-T G.191)

The simulator is in the lab repository
[issflab/Narrow-Frequency-Range](https://github.com/issflab/Narrow-Frequency-Range); we used commit `f14d503`.
Every output sample is produced by the ITU-T Software Tool Library reference programs
(`sv56demo`, `filter`, `g711demo`, STL2024 release).

```bash
git clone https://github.com/issflab/Narrow-Frequency-Range.git
cd Narrow-Frequency-Range && git checkout f14d503
bash setup_stl.sh                 # clones openitu/STL and builds the tools
# dataset/README.md in that repo builds P0, B1 and C1 copies of ASVspoof 2019 LA (dataset/nbpipe.py, submit_all.slurm)
```

| Condition | Chain | Rate |
|---|---|---|
| `P0` | P.56 active-speech level, −26 dBov | 16 kHz |
| `B1` | + 16→8 kHz + IRS8 handset filter (P.48), ≈300–3400 Hz | 8 kHz |
| `C1` | + G.711 µ-law (64 kbit/s) | 8 kHz |

The In-the-Wild copies were made with the same chain (`src/eval/prep_itw.py` prepares the protocol).
Our proposal named the G.712 filter; we used the IRS8 handset filter from the same library, which also models a
telephone handset and covers the same 300–3400 Hz band.
