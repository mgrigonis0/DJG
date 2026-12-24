"""How far the recording sits from A = 440 Hz, and a listener that corrects for it: the note network goes nearly deaf between the piano keys"""
import numpy as np, scipy.signal as ss, librosa


def tuning(m, df):
    """in keys, -.5 to .5, from the strongest peaks of the mean power spectrum m; 0 when the peaks do not agree"""
    dB = lambda x: 10 * np.log10(np.maximum(x, 1e-20)); dev = []
    for i in ss.find_peaks(dB(m), prominence=8)[0]:
        f = i * df
        if 200 < f < 2500:
            d = dB(m[i - 1:i + 2]); f = (i + .5 * (d[0] - d[2]) / (d[0] - 2 * d[1] + d[2])) * df; q = 69 + 12 * np.log2(f / 440); dev.append((q - round(q), m[i]))
    dev = np.array(dev)
    if len(dev) <= 5: return 0.
    z = (np.exp(2j * np.pi * dev[:, 0]) * dev[:, 1] ** .5).sum() / (dev[:, 1] ** .5).sum(); return float(np.angle(z) / 2 / np.pi) if abs(z) > .5 else 0.


def in_tune(net, tune, least=.05):
    """the same listener, with the sound played slightly faster or slower so that it lands on the keys; its frames are put back at their true times"""
    if abs(tune) < least: return net
    r = 2 ** (-tune / 12)
    def listen(y22):
        o = net(librosa.resample(y22, orig_sr=22050 * r, target_sr=22050)); n = len(y22) // 256 + 1; out = []
        for v in o:
            x = np.minimum(np.arange(n) / r, len(v) - 1); i = np.minimum(x.astype(int), len(v) - 2); w = (x - i)[:, None].astype(np.float32); out.append(v[i] * (1 - w) + v[i + 1] * w)
        return out
    return listen
