"""A made-up track with known answers, in the same format, to test the analyser and the player on."""
import json, sys, numpy as np
sys.path.insert(0, '/home/user/w/x'); import play
E_ = [20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 12000, 20000]; Z = [-99, 10, 30]
rng = np.random.default_rng(5)
nz = lambda d: [d.get(i, Z) for i in range(10)]
D = [dict(id='kick', name='kick', length_ms=260, body=dict(start_hz=190, end_hz=52, glide_ms=22, db=-9, t10_ms=130, t30_ms=260), noise=nz({5: [-32, 6, 20], 6: [-34, 5, 15]}), rings=[], pan_db=0, corr=.95),
     dict(id='snare', name='snare', length_ms=170, body=dict(start_hz=230, end_hz=185, glide_ms=15, db=-20, t10_ms=50, t30_ms=120), noise=nz({4: [-28, 50, 120], 5: [-25, 60, 140], 6: [-24, 70, 160], 7: [-25, 70, 160], 8: [-30, 60, 140], 9: [-34, 50, 130]}), rings=[], pan_db=0, corr=.6),
     dict(id='hat', name='closed hat', length_ms=60, body=None, noise=nz({7: [-34, 20, 55], 8: [-32, 22, 60], 9: [-33, 20, 55]}), rings=[[8300, -38, 60]], pan_db=2, corr=.7)]
S = [dict(id='bass', recipe_db=[0, -9, -16, -24, -31, -38] + [-60] * 10, attack_ms=8, fall_db_s=5, release_ms=40, pan_db=0, corr=1., shimmer_cents=0),
     dict(id='pad', recipe_db=[0, -5, -9, -13, -17, -21, -25, -28, -31, -34, -37, -40, -43, -46, -49, -52], attack_ms=90, fall_db_s=1, release_ms=200, pan_db=0, corr=-.3, shimmer_cents=8),
     dict(id='lead', recipe_db=[0, -14, -6, -20, -12, -26, -17, -31, -22, -36, -26, -40, -30, -44, -34, -48], attack_ms=5, fall_db_s=25, release_ms=60, pan_db=-2, corr=.8, shimmer_cents=3)]
hits, notes = [], []
ch = [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])]
mel = [(1, 76, .5), (1.5, 79, .5), (2, 81, 1), (3.5, 76, .5), (4, 74, .75)]
for b in range(1, 41):
    if b not in (17, 18, 19, 20):
        for k in (1, 2, 3, 4): hits.append([b, k, 'kick', round(rng.uniform(-1, 0), 1)])
        for k in np.arange(1.5, 5, 1): hits.append([b, k, 'hat', round(rng.uniform(-3, 0), 1)])
        if b > 4:
            for k in (2, 4): hits.append([b, k, 'snare', 0.])
            for k in (1.75, 3.75): hits.append([b, k, 'hat', -5.])
    r, c = ch[(b - 1) % 4]
    if b > 4:
        for k in (1.5, 2.5, 3.5, 4.5): notes.append(dict(sound='bass', bar=b, beat=k, beats=.42, pitch=r, db=-16.))
    if b > 8:
        for p in c: notes.append(dict(sound='pad', bar=b, beat=1, beats=3.9, pitch=p, db=-27.))
    if b > 12 and b % 2:
        for k, p, l in mel: notes.append(dict(sound='lead', bar=b, beat=k, beats=l * .95, pitch=p - (2 if b % 4 == 3 else 0), db=round(-24 + rng.uniform(-2, 0), 1)))
R = dict(track=dict(duration_s=78, tuning_hz=440.), grid=[dict(time=.5, bpm=124., sure=True)], mix=dict(band_edges_hz=E_), drums=dict(sounds=D, hits=hits), sounds=S, notes=notes)
if __name__ == '__main__':
    json.dump(R, open('/home/user/w/made_up.json', 'w')); y, _ = play.build(R, balance=False); print(abs(y).max()); play.save('/home/user/w/made_up.wav', y, .98)
    print('gain', 20 * np.log10(min(1, .98 / abs(y).max())))
