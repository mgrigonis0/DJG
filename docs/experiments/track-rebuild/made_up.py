"""Made-up tracks with known answers in the new format. 'a' is the first test track; 'b' adds bass on the kick's own pitch, played with the kick, and a low-tuned snare."""
import json, sys
sys.path.insert(0, '/home/user/w/x'); import made_up as M
sys.path.insert(0, '/home/user/w/v2')
import importlib.util; sp = importlib.util.spec_from_file_location('play2', '/home/user/w/v2/play.py'); play = importlib.util.module_from_spec(sp); sp.loader.exec_module(play)
for v in 'ab':
    R = json.loads(json.dumps(M.R)); ib = 60 / 124; T = lambda b, k: round(.5 + ((b - 1) * 4 + k - 1) * ib, 4)
    if v == 'b':
        for q in R['notes']:
            if q['sound'] == 'bass': q['pitch'] = {45: 32, 41: 31, 48: 33, 43: 32}[q['pitch']]; q['beat'] = {1.5: 1, 2.5: 2.5, 3.5: 3, 4.5: 4.5}[q['beat']]; q['beats'] = .8 if q['beat'] in (1, 3) else .42
        for s in R['drums']['sounds']:
            if s['id'] == 'snare': s['body'].update(start_hz=180, end_hz=140, db=-14)
    O = dict(format='truth', duration=78, grid=[dict(time=.5, bpm=124., sure=True)], drums=dict(band_edges_hz=M.E_, sounds=R['drums']['sounds'], hits=[[T(b, k), s, g] for b, k, s, g in R['drums']['hits']]),
             sounds=[{k: s[k] for k in ('id', 'recipe_db', 'fall_db_s', 'release_ms')} for s in R['sounds']],
             notes=[dict(sound=q['sound'], time=T(q['bar'], q['beat']), held=round(q['beats'] * ib, 3), attack_ms={s['id']: s['attack_ms'] for s in R['sounds']}[q['sound']], pitch=q['pitch'], hz=440 * 2 ** ((q['pitch'] - 69) / 12), db=q['db']) for q in R['notes']])
    json.dump(O, open(f'/home/user/w/v2/truth_{v}.json', 'w')); y, _ = play.build(O); play.save(f'/home/user/w/v2/made_{v}.wav', y, .98)
