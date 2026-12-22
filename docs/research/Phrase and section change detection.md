# Phrase and section change detection: research

Dec 21, 2026 · Martynas

_Copy exported 22 Dec 2026 from the [Claude Doc](https://claude.ai/artifact/JNfiu4ggRiyYFobUUsAoYx), which is the live version._

The strongest label-free design is a bar grid first, then barwise self-similarity over several feature views (stems, timbre, harmony, rhythm, loudness), scored by dynamic programming with a 4/8/16-bar prior. This report surveys the field without reference to the current detector.

## Ranked recommendations

The ranking is by expected gain in marker accuracy per unit of work, under two constraints: it must work on any track, and nothing is trained on hand-marked sections.

| Rank | Recommendation | Why it ranks here | Evidence |
| --- | --- | --- | --- |
| 1 | Build everything on a reliable downbeat grid, and choose the bar phase by vote | A phrase change can only sit on a downbeat, so a wrong bar phase moves every marker by 1 to 3 beats. Downbeats are the weak link: a leading tracker scores 89 beat F1 but 78 downbeat F1 on GTZAN. | [Foscarin 2024](https://doi.org/10.48550/arXiv.2407.21658); [Zehren 2022](https://doi.org/10.1162/comj_a_00652) |
| 2 | Score boundaries on a barwise self-similarity matrix with dynamic programming and a 4/8/16-bar prior, instead of peak-picking one novelty curve | Correlation Block-Matching (CBM) was the best of three segmenters in 33 of 36 conditions in a 2026 benchmark. Its length prior is the same idea as the 16-bar grid. | [Marmoret 2026](https://doi.org/10.48550/arXiv.2603.27218); [Marmoret 2023](https://doi.org/10.5334/tismir.167) (not read in full) |
| 3 | Split into stems and track each stem’s entry and exit | In DJ music, a phrase change is usually a drum, bass or vocal layer arriving or leaving. Demixing added 0.046 to boundary hit rate at 0.5 s in the All-In-One ablation. | [Kim 2023](https://doi.org/10.1109/waspaa58266.2023.10248148); [Rouard 2023](https://doi.org/10.1109/icassp49357.2023.10096956) (not read in full) |
| 4 | Fuse several feature views, each with its own similarity matrix: timbre, harmony, rhythm, loudness | EDM sections are defined by changes in energy, rhythm and timbre more than by harmony. Each view catches changes the others miss. | [Sajeer 2026](https://doi.org/10.48550/arXiv.2603.08759) (not read in full); [Nieto 2020](https://doi.org/10.5334/tismir.54) (not read in full) |
| 5 | Combine the three cues: novelty (change), homogeneity (sameness inside a section) and repetition (a section recurs later) | Novelty alone misses changes between similar-sounding parts. Repetition features beat Foote’s kernel by about 0.15 F at 3 s on Beatles data. | [Serrà 2014](https://doi.org/10.1109/tmm.2014.2310701) (not read in full); [McCallum 2019](https://doi.org/10.48550/arXiv.2108.12955) |
| 6 | Weight each candidate by a salience test and DJ priors | Requiring energy after the change cut false positives sharply: one rule set reached 86% precision. Real DJ cues cluster on 16-bar multiples and 32-beat steps. | [Zehren 2022](https://doi.org/10.1162/comj_a_00652); [Argüello 2024](https://doi.org/10.48550/arXiv.2407.06823); [Kim 2020](https://doi.org/10.5281/zenodo.4245544) |
| 7 | Add a pretrained self-supervised audio embedding as one more view | These models learn from unlabelled audio, so they respect the no-hand-marking rule. The best gained about 7 F points at 0.5 s on Harmonix, but lost to plain spectrograms on SALAMI. | [Marmoret 2026](https://doi.org/10.48550/arXiv.2603.27218) |
| 8 | Optionally, learn the hypermetre (2, 4, 8, 16 bars) from unlabelled audio | A self-supervised model rewards binary regularity with no section labels. It is weakest at the 16-bar level, so it should feed the vote, not decide it. | [Jiang 2022b](https://doi.org/10.48550/arXiv.2210.17183) |

Two cautions apply. First, every downbeat tracker and stem separator named here was trained on labelled audio (beat times, isolated stems), though not on section markers; whether that fits the no-hand-marking rule is your call. Second, the supervised section models (All-In-One, SongFormer, EDMFormer, CUE-DETR) are listed in section A for context only, since they are trained on hand-marked sections.

## A. Algorithms for boundary and phrase detection

The field splits into label-free signal methods, self-supervised learned features, and supervised deep models. Label-free methods on bar-synchronous features now come close to supervised ones on pop data, and DJ-specific rule systems reach high precision when they exploit the phrase grid.

### Label-free signal methods

- **Foote novelty.** Convolve a checkerboard kernel along the diagonal of a self-similarity matrix (SSM); peaks mark points where the past differs from the future. Simple and fast, but the weakest of the classical methods: 55.0% F at 3 s on RWC-Pop with barwise features ([Foote 2000](https://doi.org/10.1109/icme.2000.869637) (not read in full); [Marmoret 2022](https://doi.org/10.48550/arXiv.2202.04981)).
- **Structure features (Serrà).** Turn the recurrence plot into a time-lag matrix, smooth it, and take its frame-to-frame change as novelty. This uses repetition as well as change ([Serrà 2014](https://doi.org/10.1109/tmm.2014.2310701) (not read in full)).
- **Laplacian spectral clustering (McFee and Ellis).** Combine a repetition graph with a local-continuity graph and cluster the eigenvectors. It gives boundaries and section labels at several levels, and ships in librosa ([McFee 2014](https://doi.org/10.5281/zenodo.1415778) (not read in full)).
- **Correlation Block-Matching (CBM).** Work on one feature vector per bar. Score every candidate segment by how well its block of the barwise SSM matches a kernel, add a penalty that favours 4- or 8-bar lengths, and pick the best segmentation by dynamic programming ([Marmoret 2023](https://doi.org/10.5334/tismir.167) (not read in full)). On RWC-Pop its barwise pipeline reached 79–80% F at 3 s, level with a supervised CNN at 79.3% ([Marmoret 2022](https://doi.org/10.48550/arXiv.2202.04981)).
- **MSAF** packages most of these (Foote, structure features, spectral clustering, CNMF and others) under one interface for comparison ([MSAF on GitHub](https://github.com/urinieto/msaf)).

### DJ- and EDM-specific systems

- **Zehren et al., rule-based cue points.** Seven novelty curves (kick, snare, hi-hat onsets; harmonic and percussive loudness; CQT; pitch-class profiles), Foote kernels spanning 8 bars, then three rules: peak picking, choosing the one grid offset that maximises novelty on a 4-bar spacing, and a salience test on harmonic energy after the point. Result on 134 EDM tracks: 86% precision, 49% recall, against about 30% precision for MSAF ([Zehren 2022](https://doi.org/10.1162/comj_a_00652); read as the arXiv preprint). The grid-offset rule is the same weighted vote you plan.
- **Vande Veire and De Bie, automated drum and bass DJ.** Downbeat tracking plus structural segmentation constrained to phrase lengths for one genre ([Vande Veire 2018](https://doi.org/10.1186/s13636-018-0134-8) (not read in full)).
- **CUE-DETR (supervised).** An object detector on mel spectrograms, trained on 21,461 cue points from four DJs. Most cues sit on multiples of 8 and 16 bars. F1 0.46 with a 16-bar phrasing rule, against 0.22 for Mixed In Key ([Argüello 2024](https://doi.org/10.48550/arXiv.2407.06823)).
- **EDMFormer (supervised).** Self-supervised embeddings plus an EDM-specific taxonomy (build-up, drop, breakdown) and a 98-track annotated set ([Sajeer 2026](https://doi.org/10.48550/arXiv.2603.08759) (not read in full)).

### Self-supervised learned features (no section labels)

- **Per-corpus triplet embeddings.** Train a network so that nearby beats embed close and distant beats far apart; no labels needed. Fed into Foote’s method, this beat structure features on noisy live recordings (0.535 against 0.493 F at 3 s on SALAMI-IA) ([McCallum 2019](https://doi.org/10.48550/arXiv.2108.12955)). Mining positives from repeated sections instead of mere proximity improved this further on SALAMI ([Buisson 2023](https://archives.ismir.net/ismir2023/paper/000049.pdf)).
- **General pretrained audio embeddings.** A 2026 benchmark of nine models (MATPAC++, M2D, MERT, MusicFM, MuQ, CLAP and others) found MATPAC++ best, M2D and continuous CoDiCodec close, discrete codec tokens poor, and music-only models sometimes below plain spectrograms ([Marmoret 2026](https://doi.org/10.48550/arXiv.2603.27218)).
- **Hypermetre learning.** A temporal CNN with a CRF loss that rewards each level containing two units of the level below learns 2-, 4-, 8- and 16-bar structure without labels. Downbeat F1 on RWC-Pop audio was 95.8, near its supervised twin, but accuracy falls at the 16-bar level ([Jiang 2022b](https://doi.org/10.48550/arXiv.2210.17183)). The supervised version scored 0.98, 0.96, 0.89 and 0.68 F1 for levels 1 to 4 ([Jiang 2022a](https://doi.org/10.48550/arXiv.2209.10259)).

### Supervised deep models (for context)

| Model | Input | Trained on | Boundary hit rate F at 0.5 s / 3 s |
| --- | --- | --- | --- |
| [SongFormer](https://doi.org/10.48550/arXiv.2510.02797) (2025) | MuQ + MusicFM embeddings, 30 s and 420 s windows | over 14k labelled songs | 0.703 / 0.784 (Harmonix subset) |
| [All-In-One](https://doi.org/10.1109/waspaa58266.2023.10248148) (2023) | 4 Demucs stems | Harmonix, 912 songs | 0.660 / not reported (its own paper); 0.596 / 0.730 on SongFormer’s benchmark |
| [Grill and Schlüter](https://doi.org/10.1109/eusipco.2015.7362593) (2015) (not read in full) | mel spectrogram + self-similarity lag matrix | SALAMI | CNN baseline for most later work |

All-In-One also outputs beats and downbeats (0.958 and 0.915 F1 on Harmonix), which makes it a candidate grid source even if its section labels are ignored.

## B. Spectral maths and features

Every method above follows the same chain: a time-frequency transform, features that each capture one musical dimension, aggregation onto beats or bars, a similarity matrix, and a scoring rule. The standard reference for all of it is [Müller 2021](https://doi.org/10.1007/978-3-030-69808-9) (not read in full).

### Transforms

- **STFT and log-mel spectrogram.** A short-time Fourier transform, mapped to about 80–128 mel bands and log-compressed (log(1 + γ·X)) so quiet layers still count. The base input for most deep models.
- **Constant-Q transform (CQT).** Log-spaced bins, 12 or more per octave, so a pitch is one bin regardless of register. Better than the STFT for bass lines and harmony.
- **Harmonic-percussive separation (HPSS).** Median-filter the spectrogram along time (keeps sustained tones) and along frequency (keeps hits). Cheap; gives separate harmonic and percussive loudness curves, as Zehren used.

### Features, one per musical dimension

| Dimension | Feature | What a change in it means |
| --- | --- | --- |
| Timbre and texture | MFCCs (about 13–32 coefficients), spectral centroid, flatness, contrast, band energies (sub, low, mid, high) | A layer arrives or leaves, a filter opens, the mix brightens |
| Harmony | Chroma or pitch-class profiles; CENS (smoothed, normalised chroma) | Chord loop or key changes; a breakdown with new pads |
| Rhythm and onsets | Spectral flux / onset strength; tempogram; predominant local pulse | Drums drop out or a new pattern starts |
| Loudness and energy | ITU-R BS.1770 K-weighted loudness (LUFS), RMS per band | Build-ups, drops, breakdowns |
| Learned | Self-supervised embeddings (MATPAC++, M2D, MERT) | A mix of all of the above |

Spectral flux, the usual onset and novelty signal, sums only positive changes in log magnitude across bins ([Bello 2005](https://doi.org/10.1109/tsa.2005.851998) (not read in full)):

```latex
SF(n) = \sum_{k} \max\big(0,\ \log(1+\gamma|X(n,k)|) - \log(1+\gamma|X(n-1,k)|)\big)
```

The tempogram is a short-time Fourier or autocorrelation transform of that novelty curve, and the predominant local pulse fits windowed sinusoids to it to give a stable pulse even when onsets are sparse ([Grosche 2011](https://doi.org/10.1109/tasl.2010.2096216) (not read in full)).

### Aggregation onto the grid

Average or median-pool each feature per beat, then per bar. A barwise representation that keeps detail inside the bar resamples each bar to a fixed 96 frames and stacks them, so every bar is one vector of the same length whatever the tempo ([Marmoret 2022](https://doi.org/10.48550/arXiv.2202.04981)). Beat-synchronous inputs raised McCallum’s boundary F from 0.497 to 0.535 on SALAMI-IA.

### Similarity matrices

For bar features xᵢ, the SSM holds S(i, j) = cos(xᵢ, xⱼ) or exp(−‖xᵢ − xⱼ‖² / σ²). Common enhancements:

- **Time-delay embedding.** Stack several consecutive bars into one vector before comparing, so the matrix shows repeated passages, not just repeated moments.
- **Path enhancement and median filtering.** Smooth along diagonals so repetitions form clean stripes and noise drops out.
- **Key invariance.** Compare chroma under all 12 circular shifts and keep the best, so a transposed repeat still matches.
- **Time-lag matrix.** Re-index S by lag (j − i); repeated sections become horizontal lines whose starts and ends mark boundaries.

### Scoring rules

Foote novelty slides a checkerboard kernel K of size 2L along the diagonal:

```latex
N(i) = \sum_{a=-L}^{L-1}\sum_{b=-L}^{L-1} K(a,b)\,S(i+a,\,i+b)
```

K is +1 in the past-past and future-future quadrants and −1 in the cross quadrants, usually Gaussian-tapered. With bars as units, L = 4 or 8 compares 4- or 8-bar blocks directly.

CBM instead scores each candidate segment \[a, b) by convolving its block of S with a kernel, adds a regularity term that rewards 4- and 8-bar lengths, and finds the best chain of segments by dynamic programming. This makes a decision over the whole track, so one strong but off-grid peak cannot push the others around.

## C. Complementary data that raises accuracy

The biggest gains come from data that tells the detector *where a change may happen* (the grid) and *what changed* (which layer). Ranked by expected value:

1. **Downbeat probabilities, not just downbeat times.** Keep the tracker’s per-beat downbeat activation and vote the bar phase across the whole track: sum novelty at each of the 4 possible phase offsets and pick the strongest, as Zehren did with 4-bar spacing. Running two trackers (for example Beat This! and All-In-One) and checking they agree flags tracks whose grid needs care ([Foscarin 2024](https://doi.org/10.48550/arXiv.2407.21658); [Kim 2023](https://doi.org/10.1109/waspaa58266.2023.10248148)). Note that madmom’s bar tracker assumes a fixed meter and tempo range ([Böck 2016](https://doi.org/10.1145/2964284.2973795) (not read in full)).
2. **Stem activity curves.** Separate drums, bass, vocals and other with Hybrid Transformer Demucs, then compute per-stem loudness per bar. A stem crossing an on/off threshold at a downbeat is a strong, interpretable phrase cue ([Rouard 2023](https://doi.org/10.1109/icassp49357.2023.10096956) (not read in full)).
3. **Drum transcription.** Kick, snare and hi-hat onset counts per bar catch pattern switches that loudness misses (a hi-hat entering, a kick going from four-on-the-floor to broken). ADTOF models are trained on crowd-sourced rhythm-game charts, not section labels ([Zehren 2023](https://doi.org/10.3390/signals4040042) (not read in full)).
4. **Repetition map.** Which bars repeat which earlier bars. A section boundary is where one repeated block ends; this catches changes between sections that sound alike in level and timbre.
5. **Vocal activity.** From the vocal stem. Vocal entries usually start on phrase starts, and the first vocal is a common cue.
6. **Harmony and key.** Chord-loop changes from chroma, with 12-way shift invariance. Weaker for EDM than for pop, but decisive in breakdowns.
7. **Tempo map.** Non-constant tempo (live drums, older vinyl rips) breaks a fixed grid; a time-varying beat grid keeps bars aligned.
8. **Genre or style prior.** Expected phrase length and layout differ by style (8-bar house phrases, 16-bar trance and drum and bass sections, irregular pop). A cheap style tag can set the strength of the length prior instead of hard-coding 16.
9. **Real DJ behaviour.** Aligning public DJ mixes to their source tracks gives where DJs actually enter and leave tracks: cue-out points peak every 32 beats, and 86% of tempo changes are under 5% ([Kim 2020](https://doi.org/10.5281/zenodo.4245544)). This is weak supervision from behaviour, not hand-marking, and works best for validation (section below).

Data that helps less than it seems: loudness alone (catches drops, misses timbral switches), a single global novelty curve (one dimension dominates), and lyrics (absent in most DJ music).

## Testing accuracy without training on hand-marked tracks

A label-free detector still needs a yardstick. Using annotations only to *measure*, never to fit, keeps the method general.

- **Public test sets.** Harmonix (912 pop songs, beats and sections), SALAMI (884 tracks, many genres), RWC-Pop (100), EDM-98 (98 EDM tracks), and the EDM-CUE cue-point set (4,710 tracks of DJ cues) ([Marmoret 2026](https://doi.org/10.48550/arXiv.2603.27218); [Sajeer 2026](https://doi.org/10.48550/arXiv.2603.08759) (not read in full); [Argüello 2024](https://doi.org/10.48550/arXiv.2407.06823)).
- **Metrics.** Boundary hit rate F at 0.5 s and 3 s is standard. For a 16-beat grid, a tolerance of one beat is the meaningful one, as CUE-DETR used. Score with the first and last boundaries trimmed: untrimmed scores flatter every method, sometimes by 9 points ([Marmoret 2026](https://doi.org/10.48550/arXiv.2603.27218)).
- **Tune on one set, report on another.** McCallum tuned only on Beatles data and tested on SALAMI to show generalisation; the same split guards against quietly fitting to a test set.
- **Behavioural ground truth.** DJ-mix alignment gives real cue-in and cue-out bars; human section boundaries matched the cue-in point in 52% of cases ([Kim 2020](https://doi.org/10.5281/zenodo.4245544)).
- **Invariance checks.** Pitch-shift, time-stretch and level changes should not move markers; a marker that moves under these is fragile.

## Sources

Papers marked “not read in full” were checked through their abstract or record only. Numbers from arXiv papers came from an automatic summary of the full text, so check an exact figure before reusing it.

- Argüello, Lanzendörfer, Wattenhofer (2024). Cue point estimation using object detection. [arXiv:2407.06823](https://doi.org/10.48550/arXiv.2407.06823)
- Bello et al. (2005). A tutorial on onset detection in music signals. [IEEE TSAP](https://doi.org/10.1109/tsa.2005.851998) (not read in full)
- Böck et al. (2016). madmom. [ACM MM](https://doi.org/10.1145/2964284.2973795) (not read in full)
- Buisson, McFee, Essid, Crayencour (2023). A repetition-based triplet mining approach for music segmentation. [ISMIR](https://archives.ismir.net/ismir2023/paper/000049.pdf)
- Foote (2000). Automatic audio segmentation using a measure of audio novelty. [ICME](https://doi.org/10.1109/icme.2000.869637) (not read in full)
- Foscarin, Schlüter, Widmer (2024). Beat this! Accurate beat tracking without DBN postprocessing. [arXiv:2407.21658](https://doi.org/10.48550/arXiv.2407.21658)
- Grill, Schlüter (2015). Music boundary detection using neural networks on spectrograms and self-similarity lag matrices. [EUSIPCO](https://doi.org/10.1109/eusipco.2015.7362593) (not read in full)
- Grosche, Müller (2011). Extracting predominant local pulse information from music recordings. [IEEE TASLP](https://doi.org/10.1109/tasl.2010.2096216) (not read in full)
- Hao et al. (2025). SongFormer. [arXiv:2510.02797](https://doi.org/10.48550/arXiv.2510.02797)
- Jiang, Chin, Zhang, Xia (2022a). Learning hierarchical metrical structure beyond measures. [arXiv:2209.10259](https://doi.org/10.48550/arXiv.2209.10259)
- Jiang, Xia (2022b). Self-supervised hierarchical metrical structure modeling. [arXiv:2210.17183](https://doi.org/10.48550/arXiv.2210.17183)
- Kim, Choi, Sacks, Yang, Nam (2020). A computational analysis of real-world DJ mixes using mix-to-track subsequence alignment. [ISMIR](https://doi.org/10.5281/zenodo.4245544)
- Kim, Nam (2023). All-in-one metrical and functional structure analysis with neighborhood attentions on demixed audio. [WASPAA](https://doi.org/10.1109/waspaa58266.2023.10248148)
- Marmoret, Cohen, Bimbot (2022). Barwise compression schemes for audio-based music structure analysis. [arXiv:2202.04981](https://doi.org/10.48550/arXiv.2202.04981)
- Marmoret, Cohen, Bimbot (2023). Barwise music structure analysis with the Correlation Block-Matching segmentation algorithm. [TISMIR](https://doi.org/10.5334/tismir.167) (not read in full)
- Marmoret (2026). Unsupervised evaluation of deep audio embeddings for music structure analysis. [arXiv:2603.27218](https://doi.org/10.48550/arXiv.2603.27218)
- McCallum (2019). Unsupervised learning of deep features for music segmentation. [ICASSP, arXiv:2108.12955](https://doi.org/10.48550/arXiv.2108.12955)
- McFee, Ellis (2014). Analyzing song structure with spectral clustering. [ISMIR](https://doi.org/10.5281/zenodo.1415778) (not read in full)
- Müller (2021). Fundamentals of Music Processing, 2nd ed. [Springer](https://doi.org/10.1007/978-3-030-69808-9) (not read in full)
- Nieto et al. (2020). Audio-based music structure analysis: current trends, open challenges, and applications. [TISMIR](https://doi.org/10.5334/tismir.54) (not read in full)
- Rouard, Massa, Défossez (2023). Hybrid transformers for music source separation. [ICASSP](https://doi.org/10.1109/icassp49357.2023.10096956) (not read in full)
- Sajeer et al. (2026). EDMFormer. [arXiv:2603.08759](https://doi.org/10.48550/arXiv.2603.08759) (not read in full)
- Serrà, Müller, Grosche, Arcos (2014). Unsupervised music structure annotation by time series structure features and segment similarity. [IEEE TMM](https://doi.org/10.1109/tmm.2014.2310701) (not read in full)
- Vande Veire, De Bie (2018). From raw audio to a seamless mix: an automated DJ system for drum and bass. [EURASIP JASMP](https://doi.org/10.1186/s13636-018-0134-8) (not read in full)
- Zehren, Alunno, Bientinesi (2022). Automatic detection of cue points for the emulation of DJ mixing. [Computer Music Journal](https://doi.org/10.1162/comj_a_00652); read as [arXiv:2007.08411](https://arxiv.org/abs/2007.08411)
- Zehren, Alunno, Bientinesi (2023). High-quality and reproducible automatic drum transcription from crowdsourced data. [Signals](https://doi.org/10.3390/signals4040042) (not read in full)
