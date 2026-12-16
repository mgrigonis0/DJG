# Score DJ mixes by roughness, not key labels

The best-supported way to score how well two tracks mesh harmonically is to model the **sensory consonance of the combined sound**. Use a register-aware roughness term (Hutchinson–Knopoff) plus a pitch-class harmonicity term (Harrison–Pearce 2018). Then add a **soft, probability-weighted key-fit penalty** for foreign notes, rather than relying on Camelot or circle-of-fifths labels. On chord-rating data that composite predicts listener consonance at **r = .88**, against .72–.77 for its best single parts. In the only listening test of DJ-style mixing, choosing the pitch shift that minimised roughness gave mixes that **28 trained listeners rated significantly more consonant and pleasant** than a Traktor key-match shift. The key-match shift did no better than the deliberately roughest shift. The evidence base is thin, though. No public dataset of listener-rated track pairs exists. The Camelot rule has never been tested with correct keys. Nobody has measured how bass clashes, clash duration or two layered keys scale perceptually in dance music. The recommendation is a small, interpretable model with published constants, a short list of fitted weights, and a cheap listener test copied from the one published DJ-mixing experiment. A typical heuristic scorer then changes in four ways:
- Swap the fixed interval-class weights for register-aware roughness.
- Turn hard scale-membership penalties into posterior-weighted fit.
- Replace hard caps for held clashes with a fitted peak term.
- Replace the drums-only "safe" rule with a continuous tonal-salience weight.

## Three families of consonance models, and a composite at r = .88

Models of how consonant simultaneous notes sound fall into three families. Each needs different inputs, and the right combination follows from that.

**Interference (roughness) models** start from Plomp and Levelt's finding that two pure tones sound rough when they lie within a critical band, with **maximum dissonance at about a quarter of the critical bandwidth** ([Plomp & Levelt 1965](https://doi.org/10.1121/1.1909741)). Hutchinson and Knopoff turned this into a formula. The version in Harrison's `incon` package is:
- Roughness: D = Σ_{i<j} a_i·a_j·g(y_ij) / Σ_i a_i².
- Distance in critical bands: y = |f_i − f_j| / CBW, with CBW = 1.72·((f_i + f_j)/2)^0.65.
- Dissonance curve: g(y) = ((y/0.25)·exp(1 − y/0.25))², set to zero for y > 1.2.
- Each note is expanded to **11 harmonics with amplitude roll-off 1/n**.

Sources: [incon dycon source](https://rdrr.io/github/pmcharrison/incon/src/R/model-dycon.R) and [incon composite source](https://rdrr.io/github/pmcharrison/incon/src/R/model-har-2019.R). The Sethares and Vassilakis variants differ mainly in their amplitude terms. Sethares uses d* = 0.24, b1 = 3.5, b2 = 5.75, s1 = 0.0207 and s2 = 18.96, with min(a1, a2) as the amplitude weight ([incon dycon source](https://rdrr.io/github/pmcharrison/incon/src/R/model-dycon.R); [Sethares TTSS](https://sethares.engr.wisc.edu/paperspdf/ttss.pdf)). All of these models need absolute frequencies, not just pitch classes.

**Harmonicity models** ask how closely the chord resembles a single harmonic series, and they run natively on pitch-class sets. Harrison and Pearce's 2018 model (`har_18_harmonicity`) works in four steps ([har18 source](https://rdrr.io/github/pmcharrison/har18/src/R/pc-harmonicity.R)):
1. Build a Milne pitch-class spectrum of **12 harmonics weighted 1/n^0.75**, smoothed with a **6.83-cent Gaussian** over 1,200 bins.
2. Slide a harmonic template across all 1,200 positions, taking the cosine similarity at each.
3. Treat the resulting profile as a probability distribution.
4. Report its **KL divergence from uniform** as the harmonicity.

Milne's own spectral pitch-class similarity, with ρ ≈ 0.52–0.77 and σ ≈ 6–7 cents, predicted probe-tone data at cross-validated **r = .91–.96**. It carries one warning that matters for chroma input: **octave-complex (Shepard-tone) inputs "perform very poorly"**, so each pitch class must be expanded to a full harmonic spectrum before folding to pitch class ([Milne et al. 2015](https://core.ac.uk/download/82979997.pdf)).

**Familiarity models** score how common a chord type is in a corpus. Harrison and Pearce's version counts chord types relative to the bass pitch class in the Billboard corpus ([Harrison & Pearce 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7032667)).

Harrison and Pearce's 2020 *Psychological Review* paper is the key comparison. It tested these models against Bowling et al.'s ratings of all 298 dyads, triads and tetrads containing C. Partial correlations, controlling for number of notes, were:

| Model | Input needed | Partial r with listener consonance |
|---|---|---|
| Hutchinson–Knopoff roughness | absolute pitches | **.77** [.72, .81] |
| Harrison–Pearce 2018 harmonicity | pitch-class set | **.72** [.66, .77] |
| Corpus familiarity | pitch classes relative to bass | .72 [.66, .77] |
| Johnson-Laird 2012 (rule-based) | pitch classes | .63 |
| MIRtoolbox Sethares-type roughness | audio | .57 |
| Essentia dissonance | audio | **.19** |
| **Composite (roughness + harmonicity + familiarity)** | absolute pitches | **.88** [.85, .90] |

Source for all rows: [Harrison & Pearce 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7032667).

The composite also held up beyond the data it was fitted on:
- **r = .87** on Schwartz et al.'s compiled dyad rankings.
- **r = .97** on Lahdelma and Eerola's 15 chords, once the number-of-notes term was dropped.

Two cautions come with these numbers. First, off-the-shelf audio "dissonance" features in Essentia and MIRtoolbox predicted poorly, so implementation details matter a great deal. Second, every validating dataset uses isolated synthetic or piano chords, not dense full mixes ([Harrison & Pearce 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7032667)).

The composite's raw coefficients in `incon` are intercept 0.6284, **roughness −1.6200, harmonicity +1.7799** and corpus dissonance −0.0892 (chord-size term off by default) ([incon composite source](https://rdrr.io/github/pmcharrison/incon/src/R/model-har-2019.R)). A large 2024 study supports keeping both main terms. Across 4,272 participants and 235,440 judgments, interference explained what happened when spectra were stretched, and harmonicity explained what happened when harmonics were deleted ([Marjieh et al. 2024](https://www.nature.com/articles/s41467-024-45812-z.pdf)).

### Interval-class weights are a register-blind shortcut

Classic dyad rankings agree closely:
- **Most consonant:** unison, octave, P5, P4.
- **Middle:** M3, M6, m6, m3.
- **Most dissonant:** tritone, m7, M2, M7, m2.

Roughness tracks this ranking at **r = .967**. Stolzenburg's periodicity model tracks it at .982 ([Stolzenburg 2015](https://arxiv.org/pdf/1306.6458.pdf)).

Huron's 1994 interval-class weights, as coded in `incon`, are the standard pitch-class table:

| Interval class | Weight |
|---|---|
| ic1 (m2/M7) | −1.428 |
| ic2 (M2/m7) | −0.582 |
| ic3 (m3/M6) | +0.594 |
| ic4 (M3/m6) | +0.386 |
| ic5 (P4/P5) | +1.240 |
| ic6 (tritone) | −0.453 |

Source: [incon Huron source](https://rdrr.io/github/pmcharrison/incon/src/R/model-huron-1994.R). A semitone clash is therefore penalised about 2.5× a whole-tone clash and about 3× a tritone. Bernardes and colleagues tuned their Tonal Interval Vector weights to reproduce these ratings. Their audio weights are **w = {3, 8, 11.5, 15, 14.5, 7.5}** on DFT coefficients 1–6, with r > .995 against dyad ratings ([TIV.lib](https://arxiv.org/pdf/2008.11529.pdf)). The weakness of every interval-class table is the same: it gives a minor third the same score at 60 Hz and at 2 kHz.

## Only one listening test compared DJ mixing rules, and key-matching lost

Most published compatibility systems were never tested against listeners for their harmonic term specifically. The table below summarises what has been validated.

| System | Harmonic term | Listener validation | Outcome |
|---|---|---|---|
| Gebhardt, Davies & Seeber (DAFx-15; *Appl. Sci.* 2016) | Hutchinson–Knopoff roughness on the 20 strongest partials, using ERB bandwidths | **28 trained listeners**, 10 mixes × 5 pitch-shift conditions | Minimum-roughness shift beat no shift, key-match and maximum roughness; roughness vs consonance **r = −.75** |
| AutoMashUpper (Davies et al. 2014) | Beat-synchronous chroma cosine over 12 rotations, plus rhythm, 3-band balance and tempo | 15 listeners, 36 mashups, whole system only | Top-ranked 6.7/10 vs 4.7 middle-ranked and 4.3 lowest-ranked |
| Tonal Interval Space mixing (Bernardes et al. 2017) | H = R̄·(1 − C̄) from TIVs | None; fitted to published dyad and triad ratings | Reproduces the triad ranking (ρ = 1) |
| Huang et al. 2021 stem CNN | Learned from mel spectrograms | 40 listeners, 1–5 ratings | Beat AutoMashUpper on harmony (p = .001) |
| Camelot / circle-of-fifths rule | Global key labels | None directly | Lost in Gebhardt's test (see below) |
| COCOLA, CLAP and MERT embeddings | Learned | None | Near-zero agreement with each other (r ≈ .05) |

Sources by row: [DAFx-15 PDF](https://dafx.de/paper-archive/2015/DAFx-15_submission_36.pdf) and [MDPI](https://www.mdpi.com/2076-3417/6/5/123); [TASLP PDF](https://staff.aist.go.jp/m.goto/PAPER/IEEETASLP201412davies.pdf); [CMMR 2017](https://www.academia.edu/144837159/A_Perceptually_Motivated_Harmonic_Compatibility_Method_for_Music_Mixing); [Huang et al.](https://arxiv.org/pdf/2103.14208); [DAFx-15 PDF](https://dafx.de/paper-archive/2015/DAFx-15_submission_36.pdf); [AutoMashup 2025](https://arxiv.org/pdf/2508.06516).

### How the Gebhardt experiment worked

Gebhardt's design is the template for a DJ scorer.

**Stimuli.** Eight-second, 16-beat excerpts of house and other electronic tracks were forced to **120 BPM**. Track 2 was pitch-shifted across ±6 semitones in **1/8-semitone steps (97 candidate shifts)**. Roughness was computed on the merged partials using **Moore–Glasberg ERB(f) = 6.23(f/1000)² + 93.39(f/1000) + 28.52** in place of critical bandwidth, then averaged over frames lasting 1/16 of a note ([MDPI](https://mdpi.com/138694)).

**Five conditions.** Each mix was presented as:
- no shift (beat-matched only),
- Traktor key match: the smallest shift giving a circle-of-fifths match from Traktor's key detection,
- maximum roughness,
- minimum roughness,
- roughness plus Parncutt pitch commonality.

**Results.**
- Minimum roughness was rated significantly higher than no shift, key match and maximum roughness on both consonance and pleasantness. It beat key matching in **8 of 10 mixes for consonance and all 10 for pleasantness**.
- Adding pitch commonality **added nothing significant**.
- The Traktor key match "was among the lowest rated" and **did not differ significantly from maximum roughness**.

The authors suspect key detection failed on such short excerpts ([DAFx-15 PDF](https://dafx.de/paper-archive/2015/DAFx-15_submission_36.pdf)). That confound is real. Even so, the experiment shows that a scorer driven by the actual sounding partials outperforms a label-driven rule in practice. Consonance and pleasantness ratings correlated **r = .94** in this test, so one rating scale probably suffices for validation.

### What the other systems add

AutoMashUpper's harmonic term is cheap and directly computable from per-beat chroma, but it was only validated as part of a whole system. A later study found it separated good from bad mashups only on timbre ([Huang et al.](https://arxiv.org/pdf/2103.14208)). Bernardes et al. showed why raw chroma cosine misleads: it **ranks m2/M7 dyads as closer than thirds and sixths**, whereas the perceptually weighted Tonal Interval Space preserves the expected preference for thirds and sixths ([CMMR 2017](https://www.academia.edu/144837159/A_Perceptually_Motivated_Harmonic_Compatibility_Method_for_Music_Mixing)).

Datasets are the binding constraint. **No public dataset of listener-rated track pairs exists.** The available ratings are small, unreleased tests:
- 15 listeners × 36 mashups (AutoMashUpper),
- 28 listeners × 50 mixes (Gebhardt),
- 40 listeners rating 350 samples (Huang).

## Key context matters, but as soft probabilities rather than wheel positions

### Probe-tone profiles measure how badly a foreign note fits

Probe-tone profiles are the perceptual ground truth for "does this note belong". Krumhansl and Kessler's ten trained listeners rated each chromatic tone from 1 to 7 after a key context. Indexed from the tonic, the profiles are:
- **Major:** 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88.
- **Minor:** 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17.

Source: [AMADS profiles](https://music-computing.github.io/amads/_autosummary/amads.pitch.key.profiles.html). The hierarchy (tonic, then tonic triad, then other diatonic tones, then chromatic tones) is robust; for example, diatonic over non-diatonic gave t(9) = 6.05 in major. Individual listeners agree only moderately, though: **mean inter-subject r = .585** ([Krumhansl & Kessler 1982](https://static1.squarespace.com/static/61509123dbba3159acb3709f/t/615093380580ec0880020ca5/1380667475029/KrumhanslKessler1982TracingPerceviedTonalOrg-SpatialRep-Keys.pdf)). That sets a realistic ceiling for any small listener test.

Two properties of these profiles shape the penalty:
- **Perceived wrongness is compressed.** A foreign note rates about 2.2–2.5 against 6.35 for the tonic, so it sounds bad but not catastrophic.
- **Popular-music listeners are more tolerant.** In Vuvan and Hughes's rock-context profile, ♭2 rises to 3.33 (against 2.65 in a classical context) and ♭3 to 3.39 ([AMADS](https://music-computing.github.io/amads/_autosummary/amads.pitch.key.profiles.html)).

Corpus profiles are much steeper. Albrecht–Shanahan major gives ♭2 = .006 against tonic .238, roughly −3.7 nats in log terms ([AMADS](https://music-computing.github.io/amads/_autosummary/amads.pitch.key.profiles.html)). They describe **how likely a note is**, not **how wrong it sounds**. Use corpus profiles for estimating the key and probe-tone profiles for the penalty.

### Key labels are wrong too often to drive hard rules

Hard key labels are a weak foundation. On the 604-track GiantSteps EDM set ([Knees et al. 2015](https://archives.ismir.net/ismir2015/paper/000246.pdf); [Korzeniowski & Widmer 2018](https://arxiv.org/pdf/1808.05340)):

| System | Exact accuracy |
|---|---|
| Rekordbox | **71.9%** |
| CNN (Korzeniowski & Widmer) | 67.9% |
| Mixed In Key | 67.2% |
| Open-source tools | 30–45% |

The errors are not equally harmful:
- **Relative-key errors** leave the pitch-class set unchanged, so they do no harm.
- **Parallel errors (about 4–7%)** change the 3rd, 6th and 7th, while Camelot places parallel keys three numbers apart.
- **"Other" errors** affect **7–13% of tracks** even for the best tools.

The GiantSteps set is **85% minor**, and much EDM is modal or has a sparse 3rd. Short excerpts are especially fragile: misclassified Rock items had a median length of 51 s against 131 s for correct ones ([Korzeniowski & Widmer 2018](https://arxiv.org/pdf/1808.05340)).

The principled fix is a key posterior rather than a key label:
- **Key prior.** Estimate P(key) from the track's global chroma, using the software label as a prior.
- **Local updates.** Update the posterior over the overlap with a sticky transition probability. Mauch and Dixon use **0.02 per beat** for a key change ([Mauch & Dixon 2010](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-TASLP-2010-real.pdf)).
- **Scoring.** Score foreign notes against the posterior-weighted fit profile.

With this approach, a pentatonic or 3rd-less phrase that fits several keys is not penalised for notes that any of its plausible keys would accept. This is an inference built on Temperley-style Bayesian key finding, not a published, validated compatibility method.

### Layering two keys: what polytonality research shows

Research on polytonality qualifies any "out-of-key" term in two ways.

**The dominant key wins.** Thompson and Mor found that listeners registered both keys in a bitonal passage, each weighted by its prominence. When one key predominated, the other could drop out of the perceived structure. With keys in widely separated registers, ratings in every octave followed the **upper** stave's key ([Thompson & Mor 1992](https://www.researchgate.net/publication/226038069_A_perceptual_investigation_of_polytonality)).

**A two-semitone offset already sounds wrong.** Hamamoto et al. shifted song accompaniments up 2 semitones, which is two steps on the circle of fifths with five of seven scale tones shared. Listeners described the results as "out of tune". Musicians detected bitonality better at first, but non-musicians matched them after brief training ([Hamamoto et al. 2010](https://journals.sagepub.com/doi/10.1177/0305735609351917)).

**No study measures pleasantness as a function of the distance between two simultaneous keys.** Camelot adjacency is therefore plausible through shared pitch classes, but untested as a perceptual law. Navarro-Cáceres et al.'s fitted tension model points the same way: **surface dissonance (weight .402) outweighs distance to the key (.202)** ([Navarro-Cáceres et al. 2020](https://www.mdpi.com/1099-4300/22/11/1291)). Clashes between the notes actually sounding matter more than abstract key distance.

## Register, duration and detuning reshape the penalty

### Low register multiplies roughness

Register effects are large and validated. In Eerola and Lahdelma's study, 55 listeners rated piano chords across seven registers. The two lowest registers averaged **2.91 against 5.58** for the rest. Roughness explained most of the chord-level variance (R² = .726 of a total .78). The authors predict that chords rooted **below about C3 (130 Hz)** sound dissonant, and musical expertise had no effect ([Eerola & Lahdelma 2021](https://durham-repository.worktribe.com/OutputFile/1229064)).

Hutchinson–Knopoff roughness reproduces this automatically. Its bandwidth formula gives the fundamental pair of an equal-tempered major third these roughness values:

| Lower note | g(y) |
|---|---|
| C2 | 0.35 |
| C3 | 0.15 |
| C4 | 0.045 |
| C5 | 0 |

That is about **8× rougher at C2 than at C4** (calculated from [incon's](https://rdrr.io/github/pmcharrison/incon/src/R/model-dycon.R) formula). A roughness term computed on a sensible voicing therefore **already weights bass clashes heavily**, without a hand-set bass multiplier.

### Bass versus upper registers: the evidence is mixed

Engineering evidence supports separate bass and treble chroma. Mauch and Dixon's bass modelling gave "the greatest enhancement" in chord recognition ([Mauch & Dixon 2010](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-TASLP-2010-real.pdf)). But Thompson and Mor's key attribution followed the upper register, so **bass dominates root and chord clashes while the upper register dominates key and scale judgements**. No study quantifies a bass-clash multiplier directly.

### Duration and timing are nearly unstudied

Consonance experiments use fixed stimuli of 1.3–2 s and never manipulate duration ([Marjieh et al. 2024](https://www.nature.com/articles/s41467-024-45812-z.pdf); [Lahdelma & Eerola 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7250829)). Psychoacoustics fixes only the fast scale: roughness corresponds to amplitude fluctuations of roughly **15–100 Hz**, and slow beats (fluctuation strength) peak near **4 Hz** ([McBride review](https://www.arxiv.org/pdf/2510.14159)). Gebhardt simply **averaged roughness over 1/16-note frames** ([MDPI](https://mdpi.com/138694)). Any rule that a held clash is worse than a passing one is therefore an untested design assumption.

### Detuning has measured thresholds

Mistuning has firmer numbers. Listeners detect it from both beats and inharmonicity, and flat intervals are detected more easily than sharp ones ([Madsen & Oxenham 2024](https://doaj.org/article/858c722644da4add9ec54b22fc6a59ef)). Thresholds for a vocal shifted against its own pop backing track ([Larrouy-Maestri et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6478636)):
- **Median about 55 cents**; 95% of listeners fell between 36 and 83 cents.
- Untrained listeners (Gold-MSI 10) about 65 cents; trained listeners (Gold-MSI 40) about 43 cents.
- Earlier studies of interval mistuning report 10–40 cents.

Small offsets can even help. With harmonic tones, listeners preferred octaves and sixths mistuned by about **6–9 cents** either side of just, apparently because slow beats are liked ([Marjieh et al. 2024](https://www.nature.com/articles/s41467-024-45812-z.pdf)).

Arithmetic shows where the trouble starts. A 20-cent offset at A4 beats at about 5 Hz on the fundamental but about 20 Hz on the 4th harmonic, which is inside the roughness range. Twelve-bin chroma cannot see such offsets, so tuning must be estimated separately and fed into the roughness term.

## Recommended model, heuristic audit, and a 15-pair validation plan

### The model

For each beat t, candidate transposition s and mixer gains g_A and g_B, the scorer computes the terms below. Every constant comes from the cited sources unless marked as a fitted or untested choice.

| Term | Computation | Constants |
|---|---|---|
| **1. Voicing** | Place each register's 12 energies at nominal octaves: bass at MIDI 36–47 (C2–B2), mid at MIDI 60–71, high at MIDI 84–95. Each pitch class becomes a tone with amplitude √E·g, expanded to harmonics with amplitude a_n = a/n at frequency n·f₀·2^(c/1200), where c is the track's estimated tuning offset in cents. | Octave placement is an **untested choice**: match it to the centre of the extractor's bands. Harmonics: 11, roll-off 1 ([incon](https://rdrr.io/github/pmcharrison/incon/src/R/model-har-2019.R)) |
| **2. Cross-track roughness D_x** | Hutchinson–Knopoff over pairs where i comes from A and j from B: D_x = Σ a_i·a_j·g(y_ij) / Σ_{A∪B} a². Using only cross-track pairs keeps each track's own internal dissonance out of the pair score; the full merged D as in Gebhardt is the alternative. | CBW = 1.72·f̄^0.65, peak at y = 0.25, cut-off 1.2. The ERB formula (Gebhardt) is an acceptable swap ([incon](https://rdrr.io/github/pmcharrison/incon/src/R/model-dycon.R); [MDPI](https://mdpi.com/138694)) |
| **3. Harmonicity ΔH** | har18 on the energy-weighted combined chroma (all registers, Milne spectrum weighted by energy), minus the energy-weighted mean of each track's own har18 | 12 harmonics, ρ = 0.75, σ = 6.83 cents, 1,200 bins, KL from uniform ([har18](https://rdrr.io/github/pmcharrison/har18/src/R/pc-harmonicity.R)) |
| **4. Key-fit penalty K** | K = Σ_pc w_B(pc)·(1 − fit_A(pc)) + Σ_pc w_A(pc)·(1 − fit_B(pc)), where fit_X(pc) = Σ_k P(k \| X)·(profile_k(pc) − 1)/6 and w_X is X's mid+high chroma, normalised and scaled by X's relative loudness | Probe-tone profile: K–K, or the Vuvan–Hughes rock profile for pop and EDM. Key posterior from corpus (Temperley or Albrecht–Shanahan) correlation, with software label prior and 0.02/beat key-change probability ([AMADS](https://music-computing.github.io/amads/_autosummary/amads.pitch.key.profiles.html); [Mauch & Dixon](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-TASLP-2010-real.pdf)) |
| **5. Tonal salience τ** | τ_X(t) = fraction of X's beat energy that is tonal (for example 1 − chroma flatness). Multiply terms 2–4 by min(τ_A, τ_B) | **Untested**; replaces the drums-only rule |
| **6. Beat score** | S(t) = −1.62·D_x + 1.78·ΔH − β_K·K | Starting weights are `incon`'s raw coefficients ([incon](https://rdrr.io/github/pmcharrison/incon/src/R/model-har-2019.R)). β_K is **fitted**; start so that K's typical spread matches D_x's |
| **7. Pair score** | mean_t S(t) − β_P·(10th percentile of S(t) over sliding windows of 1–2 bars) | β_P **fitted**; covers held clashes |
| **8. Detuning** | Handled inside term 2 through the tuning offset c. As a sanity floor, flag a residual offset above 25 cents, and treat 50 cents as clearly audible to most listeners | Thresholds from [Larrouy-Maestri et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6478636) |
| **9. Shift search** | Search s over ±6 semitones; use 1/8-semitone steps only if the pipeline can retune audio | [DAFx-15](https://dafx.de/paper-archive/2015/DAFx-15_submission_36.pdf) |

The corpus-familiarity term (−0.089) can be omitted at first. It needs a chord-type frequency table relative to the bass, and its contribution in the published composite is small compared with the other two terms. The `incon` coefficients were fitted on MIDI chords, not chroma voicings, so treat them as **starting ratios (about 1:1.1 roughness to harmonicity), to be refitted** on your own scale rather than as calibrated constants.

### What to keep and what to drop from a heuristic scorer

**Interval-class weights.** Keep Huron's table only as a fallback or a diagnostic feature. Drop it as the main consonance term, because it cannot see register, and register is where the biggest validated effect lies (2.91 vs 5.58). Roughness reproduces the same interval ranking (r = .967) and adds the register dependence for free. If the table stays, use Huron's actual values rather than ad hoc ones. Note that they score **ic3 (+0.594) above ic4 (+0.386)** and the **tritone (−0.453) as milder than ic2 (−0.582)**.

**Scale-membership penalties.** Keep the idea, but make it soft:
- Base it on probe-tone graded fit rather than in/out membership.
- Weight it by the key posterior rather than one label.
- Scale it by the salience of the track that introduces the note.

Then let the fitted weight decide how much it adds beyond roughness. Navarro-Cáceres's weights and Gebhardt's result both suggest the key term should be smaller than the surface-dissonance term. Drop Camelot adjacency as a gate. At most, keep it as a prior for the shift search, because its only listener test went badly and roughly one track in ten carries a substantially wrong label.

**Strict caps for held clashes.** Replace them with the fitted low-percentile term in row 7. The intuition is reasonable, but no published study quantifies how duration changes perceived dissonance. A hard cap hard-codes a magnitude nobody has measured, and the cap's threshold becomes an unvalidated cliff.

**Drums-only "safe" rule.** Replace it with the continuous salience weight τ:
- A purely percussive track has near-flat chroma, so τ ≈ 0 and the harmonic terms vanish naturally.
- Tuned kicks and 808s put real pitch energy in the bass register. A binary "drums are safe" rule would wave through exactly the low-register clashes that the Eerola–Lahdelma data shows are most audible.

No study tests either the binary rule or τ. Include such pairs in the validation set.

### Validation with listener-judged pairs

Copy Gebhardt's within-pair design, because it removes track-level confounds such as genre, loudness and liking.

**Stimuli.**
- Take **12–20 track pairs**, beat-matched, as **8–16 s overlaps**.
- Render each pair at **5 shifts**: no shift, Camelot/key-label shift, the model's best shift, the model's worst shift, and one mid-ranked shift. That gives 60–100 stimuli.
- Deliberately include probes for the open questions:
  - a pair whose clash sits only in the bass and one whose clash sits only in the mid range,
  - a brief versus a held clash,
  - the same pair detuned by 0, 10, 25 and 50 cents,
  - a drum-only or tuned-808 track over a tonal track.

**Listeners and ratings.**
- Recruit **15–30 listeners**, mixing DJs and untrained listeners. Expertise effects are inconsistent (none for register; strong at first for bitonality detection).
- Use one **6-point consonance or pleasantness scale**; the two correlated r = .94 in Gebhardt's test.
- Repeat about 10% of stimuli to estimate reliability. With individual probe-tone agreement around r = .5–.6, the averaged ratings, not individual ones, are the target.

**Analysis.**
- Report the **within-pair Spearman ρ** between model score and mean rating across shifts.
- Report **pairwise accuracy**: how often the model's preferred shift is the listeners' preferred shift.
- Report the across-pair correlation.
- Fit only β_K, β_P and the roughness/harmonicity ratio, with **leave-one-pair-out cross-validation**.

**Baselines.** Compare against:
- Camelot adjacency,
- AutoMashUpper chroma cosine,
- Tonal Interval Space H,
- Huron interval-class sums,
- roughness alone.

The published benchmark to beat is Gebhardt's **|r| = .75** between roughness and rated consonance. Before spending listener time, you can sanity-check the weights on proxy labels as Huang et al. did: stems from the same song are positives, and key-mismatched combinations are negatives ([Huang et al.](https://arxiv.org/pdf/2103.14208)). Remember that this proxy confuses "co-occurred in the original song" with "harmonically compatible".

## Conclusion

The research converges on one point that DJ practice has not absorbed: harmonic meshing is a property of the **sound that results** when the tracks are layered, not of the **labels the tracks carry**. Key labels are useful mainly as priors, both for the key posterior and for narrowing the shift search. The scoring signal comes from the actual partials, and the low register is where that signal is strongest. A scorer that works from per-beat bass, mid and high chroma can recover most of this by giving the chroma a nominal voicing and running a 1978 roughness formula on it, with a modern harmonicity term alongside. It does not need the full audio.

The open questions are also the cheapest to answer. Nobody has measured three things a DJ scorer most needs:
- how much a bass clash outweighs a treble clash beyond what roughness predicts,
- how dissonance accumulates when a clash is held,
- whether Camelot works when keys are correct.

A within-pair listening test with about 20 participants and a few designed probe pairs would produce the first evidence on all three. Until that test is run, those three parameters should be treated as fitted weights to be estimated, not as rules.
