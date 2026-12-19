/* Suggestion scoring: how well a candidate track fits what's around it, per filter, and overall.
   Taken from the agreed alpha mockup unchanged in behaviour, moved out of the UI so it can be unit-tested
   (test/scoring.test.js). No DOM, no storage: everything it needs about your layer comes in through `ctx`.

   Every filter slider is a target. Key and BPM: how close to what is playing (100 = as close as possible).
   Energy: the level you want (50 = 5.0). Tags and your ratings: the stars you want (20 = 1 star). 0 = off.
   All active filters count equally. */
(function (root) {
  /* Camelot distance -> 0..1. Same letter: steps around the wheel. Other letter: relative (0 steps) or 1 step. */
  function camRaw(a, b) {
    const na = parseInt(a), nb = parseInt(b), la = a.slice(-1), lb = b.slice(-1);
    let d = Math.abs(na - nb); d = Math.min(d, 12 - d);
    if (la === lb) return [1, .9, .55, .3, .15, .1, .05][d];
    return d === 0 ? .85 : d === 1 ? .55 : .15;
  }
  /* strict: very picky about notes outside the scale, but still a sliding score, never a hard 0 */
  function camStrict(a, b) {
    const na = parseInt(a), nb = parseInt(b), la = a.slice(-1), lb = b.slice(-1);
    let d = Math.abs(na - nb); d = Math.min(d, 12 - d);
    if (la === lb) return [1, .7, .18, .06, .03, .02, .02][d];
    return d === 0 ? .65 : d === 1 ? .2 : .03;
  }
  /* half and double time count as a match (87 vs 174) */
  const bpmScore = (a, b) => Math.max(...[b, b * 2, b / 2].map(v => Math.max(0, 1 - Math.abs(a - v) / a * 100 / 8)));
  const enScore = (a, b) => Math.max(0, 1 - Math.abs(a - b) / 3);
  const avg = (xs, f) => xs.length ? xs.reduce((s, x) => s + f(x), 0) / xs.length : 0;
  const stars = f => Math.max(1, Math.round(f.w / 20));
  const near = (v, tgt, span) => Math.max(0, 1 - Math.abs(v - tgt) / span);
  const tagLabel = t => t.name || (t.shape ? t.color + ' ' + t.shape : t.sym || '');   // v2: shape + colour tags

  /* ctx: { trackRating(id) -> 1..5|undefined, transRating(a,b) -> 1..5|null|undefined,
            tagOn(trackId, tagId) -> {rating}|undefined, tagById(id) -> {id,sym,name}|undefined } */
  function makeScorer(ctx) {
    function priorRatings(c, x) {
      return [...x.before.map(a => ctx.transRating(a.id, c.id)), ...x.after.map(b => ctx.transRating(c.id, b.id))].filter(r => r)
    }
    const relFit = fn => (c, x, f) => avg([...x.before, ...x.after], a => 1 - Math.abs(fn(a, c) - f.w / 100));
    const FT = {
      key: { label: () => 'Key match', rel: 1, out: f => f.w + '%', val: c => c.cam, fit: relFit((a, c) => camRaw(a.cam, c.cam)) },
      keys: { label: () => 'Key match, strict', rel: 1, out: f => f.w + '%', val: c => c.cam, fit: relFit((a, c) => camStrict(a.cam, c.cam)) },
      bpm: { label: () => 'BPM match', rel: 1, out: f => f.w + '%', val: c => c.bpm, fit: relFit((a, c) => bpmScore(a.bpm, c.bpm)) },
      energy: { label: () => 'Energy', out: f => (f.w / 10).toFixed(1), val: c => 'E ' + c.energy.toFixed(1), fit: (c, x, f) => near(c.energy, f.w / 10, 4) },
      trating: { label: () => 'My track rating', st: 1, out: f => '★' + stars(f), val: c => ctx.trackRating(c.id) ? '★' + ctx.trackRating(c.id) : '★–',
        fit: (c, x, f) => ctx.trackRating(c.id) ? near(ctx.trackRating(c.id), stars(f), 4) : 0 },
      arating: { label: () => 'My A→B rating', st: 1, rel: 1, out: f => '★' + stars(f),
        val: (c, x) => { const r = priorRatings(c, x); return r.length ? '★' + r.join('/') : '–' },
        fit: (c, x, f) => { const r = priorRatings(c, x); return r.length ? near(r.reduce((s, v) => s + v, 0) / r.length, stars(f), 4) : 0 } },
      tag: { label: f => { const t = ctx.tagById(f.tag); return t ? 'Tag ' + tagLabel(t) : 'Tag (deleted)' }, st: 1, out: f => '★' + stars(f),
        val: (c, x, f) => { const a = ctx.tagOn(c.id, f.tag); const t = ctx.tagById(f.tag); return a && t ? (t.sym || t.name) + (a.rating ? ' ' + a.rating : '') : '–' },
        fit: (c, x, f) => { const a = ctx.tagOn(c.id, f.tag); return a ? (a.rating ? near(a.rating, stars(f), 4) : .6) : 0 } },
    };
    const activeF = filters => filters.filter(f => f.w > 0 && (f.type !== 'tag' || ctx.tagById(f.tag)));
    /* x = {before:[tracks], after:[tracks]} around the gap, c = candidate. Filters that compare with what's around
       ("rel") are skipped when there is nothing around. Returns each filter's fit and their plain average. */
    function score(filters, x, c) {
      const fs = activeF(filters); const anch = x.before.length + x.after.length;
      const parts = fs.map(f => FT[f.type].rel && !anch ? null : FT[f.type].fit(c, x, f));
      const ok = parts.filter(p => p != null);
      return { fs, parts, score: ok.length ? ok.reduce((s, v) => s + v, 0) / ok.length : null };
    }
    /* best first; ties, and lists with nothing to compare against, by title */
    function rank(filters, x, cands) {
      const rows = cands.map(c => ({ c, s: score(filters, x, c).score }));
      const plain = !x.before.length && !x.after.length;
      rows.sort((a, b) => a.s == null || plain || a.s === b.s ? a.c.title.localeCompare(b.c.title) : b.s - a.s);
      return rows;
    }
    return { FT, activeF, score, rank, priorRatings };
  }
  const fsig = fs => JSON.stringify(fs.map(f => [f.type, f.tag || '', f.w]).sort());

  /* Bass clash meter (cue view). o: Now's bass under Next's notes, n: Next's bass under Now's notes, b: the two basses
     together; each 40 (red) .. 90 (green) from the backend (harmony/bassclash.py), with the clashing note pair
     [Now's note, Next's note] as pitch classes. The meter shows the worst of the three and what to do about it. */
  const NN = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  const BASS_OK = 74;
  function bassAdvice(o, n, b, op, np, bp) {
    const v = Math.min(o, n, b);
    const ok = p => p && p[0] >= 0 && p[1] >= 0;
    let txt, notes = '';
    if (o < BASS_OK && n < BASS_OK) txt = 'One bass at a time';
    else if (o < BASS_OK) txt = 'Cut Now\'s bass early';
    else if (n < BASS_OK) txt = 'Bring Next\'s bass in late';
    else if (b < BASS_OK) txt = 'Swap the basses, don\'t cross';
    else txt = 'Basses can cross';
    if (v < BASS_OK) {
      if (v === o) { if (ok(op)) notes = `${NN[op[0]]} bass vs ${NN[op[1]]}` }
      else if (v === n) { if (ok(np)) notes = `${NN[np[1]]} bass vs ${NN[np[0]]}` }
      else if (ok(bp)) notes = `${NN[bp[0]]} vs ${NN[bp[1]]} bass`;
    }
    return { v, txt, notes };
  }

  const api = { bassAdvice, camRaw, camStrict, bpmScore, enScore, stars, near, tagLabel, makeScorer, fsig };
  if (typeof module !== 'undefined') module.exports = api; else root.DJGScoring = api;
})(this);
