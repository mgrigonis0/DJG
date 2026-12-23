"""Compare layer in/out events from Demucs stems with events from cheap filters, on a shared bar grid."""
import glob, numpy as np

JUMP_DB = 6.0      # level change between the 4 bars before and the 4 bars after
TOL = 1            # bars
AUDIBLE_DB = 25.0  # a stem jump only counts if that stem is within 25 dB of the loudest stem bar of the track

def events(d, floor=None):
    n = len(d); J = np.zeros(n)
    for b in range(4, n - 3):
        J[b] = d[b:b + 4].mean() - d[b - 4:b].mean()
    ev = []
    for b in range(4, n - 3):
        if abs(J[b]) < JUMP_DB or abs(J[b]) < np.abs(J[max(0, b - 2):b + 3]).max():
            continue
        if floor is not None and max(d[b:b + 4].mean(), d[b - 4:b].mean()) < floor:
            continue
        ev.append(b)
    return np.array(ev, int)

def merge(lists):
    allb = np.unique(np.concatenate([l for l in lists if len(l)] or [np.array([], int)]))
    out = []
    for b in allb:
        if not out or b - out[-1] > TOL:
            out.append(b)
    return np.array(out, int)

def hits(ref, est):
    return sum(1 for r in ref if len(est) and np.abs(est - r).min() <= TOL)

STEMS = ['drums', 'bass', 'other', 'vocals']
CHEAP = ['drums proxy', 'bass proxy', 'mid harmonic', 'side', 'full level', 'kick band']
PAIR = {'drums': 0, 'bass': 1, 'other': 2, 'vocals': 2}

def run(files):
    R = {s: [0, 0, 0, 0] for s in STEMS}  # n events, hit by paired proxy, hit by any cheap, hit by full level
    U = [0, 0, 0, 0]                      # union: demucs events, caught by cheap union, cheap events, cheap events matching demucs
    L = [0, 0]                            # full level alone: demucs union caught, level events
    Lp = 0
    global CH; CH = [0.0]
    times = []
    for fn in sorted(files):
        z = np.load(fn)
        sd, cd = z['stem_db'], z['cheap_db']
        floor = sd.max() - AUDIBLE_DB
        sev = [events(sd[:, i], floor) for i in range(4)]
        cev = [events(cd[:, j]) for j in range(6)]
        cheap_union = merge([cev[j] for j in (0, 1, 2, 3, 5)])
        for i, s in enumerate(STEMS):
            R[s][0] += len(sev[i]); R[s][1] += hits(sev[i], cev[PAIR[s]])
            R[s][2] += hits(sev[i], cheap_union); R[s][3] += hits(sev[i], cev[4])
        du = merge(sev)
        n = len(sd); rng = np.random.default_rng(0)
        for k in range(50):  # chance level: cheap events shifted by a random number of bars (wrapped)
            off = rng.integers(8, n - 8); sh = np.sort((cheap_union + off - 4) % (n - 8) + 4)
            CH[0] += hits(du, sh) / 50
        U[0] += len(du); U[1] += hits(du, cheap_union); U[2] += len(cheap_union); U[3] += hits(cheap_union, du)
        L[0] += hits(du, cev[4]); L[1] += len(cev[4]); Lp += hits(cev[4], du)
        times.append((float(z['dur']), float(z['cheap_wall']), float(z['dm_wall']), float(z['cheap_cpu']), float(z['dm_cpu'])))
    return R, U, L, Lp, np.array(times)

if __name__ == '__main__' or True:
    files = glob.glob('/home/user/stemtest/out/*.npz')
    R, U, L, Lp, T = run(files)
    print(f'{len(files)} tracks')
    for s in STEMS:
        n, p, a, l = R[s]
        print(f'{s:7s} events {n:4d} | paired filter {p/n:5.0%} | any cheap filter {a/n:5.0%} | full level only {l/n:5.0%}')
    print(f'union: {U[0]} stem events; cheap filters catch {U[1]/U[0]:.0%}; cheap events {U[2]}, {U[3]/U[2]:.0%} of them match a stem event')
    print(f'chance level for the cheap union (random shift): {CH[0]/U[0]:.0%}')
    print(f'full level only: catches {L[0]/U[0]:.0%}; {L[1]} events, {Lp/max(L[1],1):.0%} match')
    d, cw, dw, cc, dc = T.sum(0)
    print(f'audio {d/60:.1f} min; cheap filters wall {cw:.1f}s ({cw/d*60:.2f}s per min audio); demucs wall {dw:.0f}s ({dw/d*60:.1f}s per min audio); speed ratio {dw/cw:.0f}x')
