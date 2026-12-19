"""Harmony values for every pair: planned, worked out (here in-process), saved, looked up; redone after re-analysis."""
import json
import os

from djg_backend.harmony import barscore, job, scorer
from djg_backend.storage.sqlite_store import SQLiteAnalysisStore

FIX = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'harmony_fixture.json')))
V = {'key_pipeline': 'test'}


def run_all(ana):
    jobs, top = job.plan(ana)
    for tid, n, bids, bns in jobs:
        ana.harm_save(tid, n, list(zip(bns, job.values(tid, bids))), top)
    return sum(len(j[2]) for j in jobs)


def test_every_pair_saved_and_redone_after_reanalysis(tmp_path):
    ana = SQLiteAnalysisStore(str(tmp_path / 'a.db'))
    ids = list(FIX['det'])
    for t in ids[:2]:
        ana.save_analysis(t, V, {}, [], FIX['det'][t])
    job.worker_init(None, ana.path)
    assert run_all(ana) == 2
    assert run_all(ana) == 0                          # nothing left
    ana.save_analysis(ids[2], V, {}, [], FIX['det'][ids[2]])
    assert run_all(ana) == 4                          # only the new track's pairs, both ways
    T = {t: scorer.Track(FIX['det'][t]) for t in ids}
    TN = {t: scorer.Track(scorer.without_bass(FIX['det'][t])) for t in ids}     # the playing track, bass cut
    for a in ids:
        row, complete = ana.harm_row(a)
        assert complete and set(row) == set(ids) - {a}
        for b, v in row.items():
            h = barscore.pair_runs(TN[a], T[b])
            want = [None if x is None else round(x * 100) / 100 for g in scorer.GRIDS for x in h[g]]
            assert v == want, (a, b, v, want)
    ana.save_analysis(ids[0], V, {}, [], FIX['det'][ids[0]])      # re-analysed: its pairs are dropped and redone
    row, complete = ana.harm_row(ids[1])
    assert ids[0] not in row and not complete
    assert run_all(ana) == 4
    assert ana.harm_row(ids[1])[1]
