# Benchmark: MERP listener energy ratings

Data: MERP (Koh, Cheuk, Heung, Agres & Herremans, Sensors 2023, doi:10.3390/s23010382).
Ratings licensed CC BY 4.0 (commercial use allowed with attribution). Audio: 50 Free Music
Archive tracks (Creative Commons), analysed locally only; not stored here and not redistributed.
The 4 DEAM anchor songs were excluded (DEAM is non-commercial).

Results (v2.1, 50 songs, ~48 raters per song):
- Song-level rank agreement with listeners: Spearman 0.87 (v1: 0.81). Listener split-half agreement: 0.89.
- Scale range used: 1.9 to 7.6.
- Per-second curve vs listener curves: inconclusive. Averaged listener curves barely move in most
  songs; even a plain loudness curve scores ~0.1.

Files: run.py (scores audio), eval.py (song-level stats), dyn.py (curve stats), summary.json (per-song scores vs ratings).
No weights were tuned on this data.
