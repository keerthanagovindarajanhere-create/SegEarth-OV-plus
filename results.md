# Baseline reproduction (mIoU, ours / paper)

| Method | OpenEarthMap | LoveDA | UDD5 | VDD |
|---|---|---|---|---|
| CLIP | 11.47 / 12.0 | 12.40 / 12.4 | 9.47 / 9.5 | 14.16 / 14.2 |
| MaskCLIP | 24.71 / 25.1 | 27.75 / 27.8 | 32.35 / 32.4 | 32.87 / 32.9 |
| SCLIP | 29.05 / 29.3 | 30.40 / 30.4 | 38.73 / 38.7 | 37.91 / 37.9 |
| GEM | 32.48 / 33.9 | 32.17 / 31.6 | 43.90 / 41.2 | 40.18 / 39.5 |
| ClearCLIP | 30.77 / 31.0 | 31.50 / 32.4 | 41.79 / 41.8 | 39.34 / 39.3 |
| SegEarth-OV | 39.75 / 40.3 | 36.91 / 36.9 | 50.55 / 50.6 | 45.32 / 45.3 |

Not yet run: Potsdam, Vaihingen (download link dead), UAVid, iSAID.
CLIP/MaskCLIP/SCLIP use ignore_residual=False; ClearCLIP/GEM/SegEarth-OV use the repo default (True).

## Tune reference (SegEarth-OV, OEM tune split, 300 train images, seed 0)
mIoU 38.71 | aAcc 52.37 | mAcc 58.60

| background | bareland | grass | pavement | road | tree | water | cropland | building |
|---|---|---|---|---|---|---|---|---|
| 60.26 | 21.34 | 24.27 | 21.14 | 21.30 | 51.90 | 61.54 | 44.03 | 42.59 |

## Day 2: prompt grid on OEM tune split (300 imgs, ref 38.71)
| names \ templates | openai | rs | both |
|---|---|---|---|
| v0 (original) | 38.71 | 30.10 | 37.84 |
| v1 (+1 synonym) | 38.73 | 30.12 | 37.95 |
| v2 (many synonyms) | 31.33 | 27.75 | 30.99 |
Decision: keep v0 + openai (no gain > noise). RS templates and long synonym lists hurt.
