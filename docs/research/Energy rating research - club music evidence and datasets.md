# Energy rating research: club music evidence and datasets

Dec 16, 2026 · @Martynas

No public dataset of club tracks with human energy ratings exists. The closest club-specific resource is Raveform (CC BY 4.0): 1,423 DJ-played tracks, mostly techno and house, with hand-labelled intro, build-up, drop and breakdown sections. It has no energy scores, but it can test our section curve. For track-level ratings, the only usable listener data are general arousal sets (MERP, DEAM, PMEmo, AMG1608), and Spotify's energy values can no longer be collected. The research mostly confirms the features energy.py already uses; the bigger gap is club ground truth, not features.

## Club and EDM studies

**The drop is the physiological peak of a club track.** In a lab study of 24 EDM fans and four house tracks with a break routine, skin conductance (a measure of arousal) was higher in the drop than in the breakdown or build-up, which did not differ from each other ([Solberg & Dibben 2019](https://doi.org/10.1525/mp.2019.36.4.371)). Across tracks, the response tracked audio amplitude and spectral flux, not RMS loudness or beat clarity. Listeners were seated, so this is arousal while listening, not dancing. Raveform's analysis of 1,423 DJ-played tracks agrees on the acoustic side: drops carry the most sub-band energy and breakdowns the least, with energy rising from intro to build-up to drop and falling through cooldown to outro ([Kim et al. 2026](https://doi.org/10.5334/tismir.288)).

**Build-ups raise tension, and tension is felt as arousal.** In 60 EDM break-routine clips rated continuously by 34 listeners, tension rose steadily through the build-up, peaked at the drop onset and fell during the drop ([Turrell et al. 2025](https://doi.org/10.1525/mp.2024.aa004)). Across clips, average tension correlated 0.92 with rated arousal. None of eight standard audio features (RMS, spectral flux, brightness, roughness, beat clarity and others) predicted tension. This supports keeping tension as its own output, as v2.2 does, but warns that a build-up should not be scored as low energy.

**Clear pulse and busy highs make people move; tempo does not.** In a motion-capture study of 60 people dancing to 30 clips including techno, pulse clarity correlated 0.55 to 0.67 with whole-body movement, spectral flux at 6.4 to 12.8 kHz correlated 0.57 to 0.65 with head and hand speed, flux at 50 to 100 Hz correlated 0.73 with head speed, and percussiveness 0.55 to 0.67 with most movement measures ([Burger et al. 2013](https://doi.org/10.3389/fpsyg.2013.00183)). Three tempo groups showed no difference in movement, which matches the v3 decision to drop the tempo bonus.

**Sub-bass adds dancing even when nobody hears it.** At a live electronic concert, switching on very-low-frequency speakers raised dancing by about 12% although listeners could not detect the sound ([Cameron et al. 2022](https://doi.org/10.1016/j.cub.2022.09.035) (not read in full)). This is a property of the playback system as much as the track.

**Drop and structure detection is the most-studied EDM topic, but its data is mostly closed.** A drop detector trained on 100 SoundCloud dubstep, electro and house tracks reached F1 of about 0.6 at 5 seconds tolerance ([Yadati et al. 2014](https://archives.ismir.net/ismir2014/paper/000297.pdf)); the data was not released. EDMFormer's EDM-98 set (98 tracks with drop and build-up labels) is CC BY-NC-ND with no download link ([Sajeer et al. 2026](https://arxiv.org/abs/2603.08759)). A house sub-genre benchmark of about 1,000 label-sourced tracks has no energy labels and no released data ([Shu et al. 2024](https://arxiv.org/abs/2409.06690)). Syncopation relates to the urge to move in an inverted U, with medium syncopation best ([Witek et al. 2014](https://doi.org/10.1371/journal.pone.0094446) (not read in full)).

No study found asked listeners or DJs to rate whole club tracks on an energy scale.

## DJ software energy ratings

**Mixed In Key does not publish its method.** Its 1 to 10 scale runs from chill (1 to 2) to festival peak (9 to 10), and the only ingredient it names is high-frequency content such as hi-hats, bright percussion and synth stabs; it says the score is separate from BPM ([Mixed In Key](https://mixedinkey.com/workflows/use-energy-level-detection/)). That matches energy.py's brightness and noisiness weights. Our held-out agreement with it is 0.51.

**Spotify energy can no longer be collected.** Spotify defined energy as perceived intensity built from dynamic range, perceived loudness, timbre, onset rate and general entropy ([definition](https://help.spotontrack.com/article/what-do-the-audio-features-mean)). The audio-features endpoint was closed to new apps on 27 November 2024 ([Spotify](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)), so the Echo Nest values already in benchmark\_house are a fixed set. One preprint with 244 raters and 40 excerpts reports that Spotify energy tracks human arousal ratings strongly ([Vidas et al. 2025](https://doi.org/10.31234/osf.io/8gfzw_v2) (not read in full)).

**Other DJ tools:** My searches turned up no energy rating in Beatport, Rekordbox, Serato or Traktor; they offer BPM, key and cue points. Mixed In Key is the only widely used club-facing energy scale.

## Datasets

Raveform is the only downloadable dataset built from club tracks; every set with energy or arousal ratings is general music. Counts for Raveform and DEAM come from their downloaded metadata.

| Dataset | Tracks | Labels | Club content | Licence | Use for us |
| --- | --- | --- | --- | --- | --- |
| [Raveform](https://mir-aidj.github.io/raveform/) | 1,423 annotated (from 56,873 tracks in 4,902 DJ mixes) | Sections: drop 4,746, breakdown 3,192, build-up 1,375, intro, outro, cooldown; beat grids; mix order | All: techno 547, trance 175, drum and bass 171, tech house 143, mainstage 126, deep house 69, house 56, progressive house 48 | CC BY 4.0 (Hugging Face); audio not included, YouTube IDs only | Test the section curve; mix order as a weak energy signal |
| [MERP](https://doi.org/10.3390/s23010382) | 54 full songs | Continuous and whole-song arousal, about 48 raters | Little | CC BY 4.0 ratings | Already our listener benchmark (0.88) |
| [DEAM](https://cvml.unige.ch/databases/DEAM/) | 1,802 clips and songs | Per-second and whole-song arousal | 374 tagged electronic, no club subgenres | Non-commercial; audio included | Internal check on its 374 electronic songs only |
| [PMEmo](https://github.com/guanghaoyin/PMEmo) | 794 chorus clips | Static and 0.5 s dynamic arousal, 457 raters | Chart pop | MIT on repo; audio clips via Google Drive | Low value: choruses of pop songs |
| [AMG1608](https://doi.org/10.1109/ICASSP.2015.7178058) (not read in full) | 1,608 clips of 30 s | Whole-clip arousal | Mixed Western | Unclear | Low value |
| [MuSe](https://doi.org/10.5334/johd.33) (not read in full) | 90,001 | Arousal inferred from Last.fm tags, not listening | Some | CC; no audio, Spotify IDs | Not usable: labels are word lists, not ratings |
| EDM-98 | 98 | Drop, build-up, breakdown | All | CC BY-NC-ND, no link found | Not usable |
| Yadati drops | 100 | Drop times | All | Not released | Not usable |

Emotify and MTG-Jamendo have mood tags but no arousal scale, so they do not help ([Kang & Herremans 2025](https://arxiv.org/abs/2406.08809)).

## Features compared with energy.py

energy.py already covers almost every feature the research links to energy or arousal. The one clear gap is change over time in the top octave (hi-hat and cymbal activity), which energy.py measures only as a level.

| Feature | Research support | In energy.py (v3) | Action |
| --- | --- | --- | --- |
| Pulse clarity | Strongest movement predictor (Burger 2013) | Yes, `pulse`, weight 0.20 | Keep |
| Spectral flux 6.4 to 12.8 kHz | Head and hand speed, r 0.57 to 0.65 (Burger 2013); MIK names high-frequency content | Partly: `bright` is the level above 2.5 kHz; `flux` is full-band and unscored | Test a high-band flux in place of full-band flux |
| Percussiveness | Most movement measures (Burger 2013) | Yes, `perc` and `onset` | Keep |
| Flux 40 to 120 Hz | Head speed only (Burger 2013) | Measured as `loflux`, unscored since v2.1 | Leave out; already tested |
| Amplitude and flux at the drop | Skin conductance peak (Solberg 2019) | Yes, in the section curve with `kick` | Keep |
| Build-up tension | Rises to the drop; tracks arousal 0.92 (Turrell 2025) | Yes, `tension` output | Keep separate; do not score build-ups as low |
| Sub-bass below 40 Hz | Inaudible sub raised dancing about 12% (Cameron 2022) | `low` starts at 35 Hz; loudness high-passes at 40 Hz | Low priority |
| Dynamic range, loudness, entropy | Spotify energy inputs | Yes: `crest`, `loud`, `flat` | Keep |
| Onset rate | Spotify energy input | Onset strength yes; event density rejected in v3 | Done |
| Tempo | No effect on movement (Burger 2013) | Removed in v3 | Done |
| Syncopation | Medium syncopation best for groove (Witek 2014) | No | Low priority; groove pleasure, not energy |

## Recommendations

The plan below needs no new human ratings. It combines references that already exist with checks that catch nonsense readouts, in order of value.

1. **Test the section curve on Raveform.** Its labels are CC BY 4.0, and its 347 house-family and 547 techno tracks fit your library. Within each track, the curve should rank drop above build-up above breakdown, and its jumps should land near labelled boundaries. Report the share of tracks that pass. Audio is not included, so match Raveform titles against tracks you already own rather than downloading from YouTube.
2. **Add sanity tests that must always pass.** These are pass/fail checks, not scores. Adding a hi-hat or kick layer to a loop must raise the score. Muting the kick in a section must lower the section curve. A 6 dB gain change, an MP3 re-encode, or trimming the intro should move the track number by less than 0.3. A drum-less pad must stay near 1 to 2 and a hard 140 BPM loop near 7. Run them on every model change.
3. **Score against several references at once, never one.** Keep the current set (MERP listeners, Mixed In Key, Echo Nest, their consensus), and add DEAM's 374 electronic songs as an internal check. A change is accepted only if it helps on held-out splits and hurts none beyond bootstrap noise, as in v3.
4. **Flag disagreements, don't chase them.** Where our score and Mixed In Key differ by 3 or more points, list the track for a quick listen. Where Mixed In Key and Echo Nest also disagree with each other, treat the track as uncertain, not as an error.
5. **Try DJ set position as a weak label.** Raveform records track order in 4,902 mixes. Tracks DJs play late in a set may run higher energy than warm-up tracks. This is untested; check it against Mixed In Key on overlapping tracks first.
6. **Try a 6.4 to 12.8 kHz flux feature** in place of the unscored full-band flux, judged with steps 2 and 3.
7. **Skip PMEmo, AMG1608, MuSe and Spotify.** They are pop-heavy, unclearly licensed, based on tags rather than listening, or no longer collectable. Do not tune shipped weights on DEAM, whose licence is non-commercial.

A small rating set from DJs remains the only true club ground truth, if you want one later.

## Sources

- [Solberg & Dibben 2019](https://doi.org/10.1525/mp.2019.36.4.371), Music Perception: break routines and skin conductance
- [Turrell et al. 2025](https://doi.org/10.1525/mp.2024.aa004), Music Perception: tension in EDM build-ups
- [Burger et al. 2013](https://doi.org/10.3389/fpsyg.2013.00183), Frontiers in Psychology: features and dance movement
- [Cameron et al. 2022](https://doi.org/10.1016/j.cub.2022.09.035) (not read in full), Current Biology: very-low-frequency sound and dancing
- [Kim et al. 2026](https://doi.org/10.5334/tismir.288), TISMIR: Raveform dataset ([data](https://huggingface.co/datasets/taejunkim/raveform))
- [Yadati et al. 2014](https://archives.ismir.net/ismir2014/paper/000297.pdf), ISMIR: drop detection
- [Sajeer et al. 2026](https://arxiv.org/abs/2603.08759), arXiv preprint: EDMFormer and EDM-98
- [Shu et al. 2024](https://arxiv.org/abs/2409.06690), arXiv preprint: house sub-genre benchmark
- [Witek et al. 2014](https://doi.org/10.1371/journal.pone.0094446) (not read in full), PLOS ONE: syncopation and groove (a 2015 correction exists)
- [Vidas et al. 2025](https://doi.org/10.31234/osf.io/8gfzw_v2) (not read in full), PsyArXiv preprint: validating Spotify features
- [Koh et al. 2023](https://doi.org/10.3390/s23010382) (not read in full), Sensors: MERP
- [Aljanaki et al. 2017](https://doi.org/10.1371/journal.pone.0173392) (not read in full), PLOS ONE: DEAM
- [Zhang et al. 2018](https://doi.org/10.1145/3206025.3206037) (not read in full), ICMR: PMEmo
- [Chen et al. 2015](https://doi.org/10.1109/ICASSP.2015.7178058) (not read in full), ICASSP: AMG1608
- [Akiki & Burghardt 2021](https://doi.org/10.5334/johd.33) (not read in full), JOHD: MuSe
- [Kang & Herremans 2025](https://arxiv.org/abs/2406.08809), arXiv preprint: survey of emotion datasets
- [Mixed In Key energy levels](https://mixedinkey.com/workflows/use-energy-level-detection/); [Spotify API changes](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)

Coverage: papers were read through an automatic summary of their full text, not the text itself, so check an exact number against the paper before reusing it. Papers marked (not read in full) were checked by record or abstract only; no recommendation rests on them alone.
