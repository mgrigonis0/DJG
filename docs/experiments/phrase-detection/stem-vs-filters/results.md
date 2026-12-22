# Cheap filters vs Demucs stems: layer in/out detection (21 Dec 2026)

Tracks: your 14 uploaded tracks (the duplicate Eden Burns upload skipped), 72.5 min of audio.
Shared bar grid: librosa beats, every 4th beat = bar. Plattenlieferant was tracked at half tempo (74 BPM), so its "bars" are 8 beats.

**Reference:** HTDemucs (4 stems). A stem event is a bar where that stem's level differs by 6 dB or more between the 4 bars before and the 4 bars after (local maximum within ±2 bars), and the stem is audible (within 25 dB, or 15 dB in the strict rows, of the loudest stem bar in the track).
**Cheap filters:** harmonic/percussive split (librosa HPSS) + bands. Drums proxy = percussive energy at 40–120 Hz, 150–250 Hz, 2–5 kHz and above 6 kHz. Bass = harmonic energy at 30–150 Hz. Mid harmonic = harmonic energy at 300 Hz–4 kHz. Side = side-channel energy above 150 Hz. Kick band = percussive energy at 40–120 Hz. They use the same jump rule at the threshold shown.
**Match:** within ±1 bar. Chance = the filter events shifted by a random number of bars.

## Speed (4 CPU cores)
| Method | Seconds per minute of audio | 6-min track |
| --- | --- | --- |
| Demucs htdemucs | 26.9 | about 2 min 40 s |
| Filters, settings used here | 3.1 | about 18 s |
| Filters, lighter settings (hop 1024, HPSS kernel 17) | 1.0 | about 6 s |

## Share of Demucs layer changes the filters catch
| Stem audible within | Filter threshold | All layers | Drums | Bass | Other | Vocals | Filter marks that match a stem change | Chance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 dB | 4 dB | 69% | 96% | 81% | 64% | 54% | 53% | 28% |
| 15 dB | 6 dB | 59% | 94% | 74% | 43% | 45% | 66% | 20% |
| 25 dB | 4 dB | 61% | 91% | 72% | 58% | 51% | 67% | 29% |
| 25 dB | 6 dB | 49% | 87% | 63% | 41% | 40% | 80% | 21% |

Full-band loudness alone catches 15% of the layer changes (25 dB / 6 dB setting).

## Caveats
- Demucs is not ground truth. Its vocal stem likely carries bleed on instrumental tracks, which inflates vocal "changes".
- The thresholds were chosen by me, not tuned. 14 tracks is a small set.

Scripts: run.py (levels per bar), compare.py (events and matching). Per-track results: out/*.npz.
