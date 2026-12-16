"""
PROTOTYPE / BENCHMARK ONLY - NOT PART OF THE PRODUCT.

This script uses Essentia (AGPL-3.0) purely as a local measuring stick to
sanity-check our own energy algorithm (../energy.py). Rules we follow:
  * Run locally only. Nothing here is shipped, bundled, linked or served.
  * No Essentia source code is copied into energy.py.
  * No Essentia pretrained models are downloaded or used (they are
    CC BY-NC-ND, non-commercial). Only classic signal-processing
    algorithms that ship inside the pip package are called.

Usage:  python essentia_reference.py meta.json audio_dir out.json
"""
import sys, os, json
import numpy as np
import essentia.standard as es

meta = json.load(open(sys.argv[1]))
audio_dir, out_path = sys.argv[2], sys.argv[3]
out = {}
for fname, info in meta.items():
    path = os.path.join(audio_dir, fname)
    stereo, sr, nch, *_ = es.AudioLoader(filename=path)()
    mono = es.MonoMixer()(stereo, nch)
    mono = es.Resample(inputSampleRate=sr, outputSampleRate=44100)(mono) if sr != 44100 else mono
    if stereo.shape[1] == 1:
        stereo = np.hstack([stereo, stereo])
    _, _, integrated, lra = es.LoudnessEBUR128(sampleRate=44100)(stereo)
    dyn_complexity, _ = es.DynamicComplexity(sampleRate=44100)(mono)
    dance, _ = es.Danceability(sampleRate=44100)(mono)
    onset_rate = es.OnsetRate()(mono)[1]
    w, spec, cen, hfc = es.Windowing(type='hann'), es.Spectrum(), es.Centroid(range=22050), es.HFC()
    cents, hfcs = [], []
    for frame in es.FrameGenerator(mono, frameSize=2048, hopSize=1024):
        s = spec(w(frame)); cents.append(cen(s)); hfcs.append(hfc(s))
    out[fname] = dict(info, ess_loudness_lufs=float(integrated), ess_lra=float(lra),
                      ess_dyn_complexity=float(dyn_complexity), ess_danceability=float(dance),
                      ess_onset_rate=float(onset_rate), ess_centroid_hz=float(np.mean(cents)),
                      ess_hfc_log=float(np.log10(np.mean(hfcs) + 1e-9)))
    print(info['artist'], '-', info['title'], {k: round(v, 2) for k, v in out[fname].items() if k.startswith('ess_')})
json.dump(out, open(out_path, 'w'), indent=1)
