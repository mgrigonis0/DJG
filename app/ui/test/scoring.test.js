// node --test app/ui/test/
const test = require('node:test');
const assert = require('node:assert');
const S = require('../js/scoring.js');

const tr = (id, cam, bpm, energy) => ({ id, title: id, cam, bpm, energy });
const ctx = (o = {}) => ({ trackRating: id => (o.tr || {})[id], transRating: (a, b) => (o.x || {})[a + '>' + b],
  tagOn: (t, g) => ((o.tags || {})[t] || {})[g], tagById: id => (o.tagDefs || {})[id] });

test('camelot: same key 1, neighbours high, far keys low, relative major/minor close', () => {
  assert.equal(S.camRaw('8A', '8A'), 1);
  assert.equal(S.camRaw('8A', '9A'), .9);
  assert.equal(S.camRaw('12A', '1A'), .9);           // wraps around the wheel
  assert.equal(S.camRaw('8A', '8B'), .85);
  assert.ok(S.camRaw('8A', '2A') < .1);
});

test('strict key is a sliding score, pickier than normal, never a hard 0', () => {
  for (const b of ['9A', '10A', '8B', '9B', '2A', '3B']) {
    assert.ok(S.camStrict('8A', b) <= S.camRaw('8A', b), b);
    assert.ok(S.camStrict('8A', b) > 0, b);
  }
  assert.equal(S.camStrict('8A', '8A'), 1);
});

test('BPM: half and double time count as a match, 8% off is zero', () => {
  assert.equal(S.bpmScore(128, 128), 1);
  assert.equal(S.bpmScore(87, 174), 1);
  assert.equal(S.bpmScore(174, 87), 1);
  assert.equal(S.bpmScore(100, 108), 0);
  assert.ok(Math.abs(S.bpmScore(100, 104) - .5) < 1e-9);
});

test('every active filter counts equally; sliders at 0 are off', () => {
  const sc = S.makeScorer(ctx());
  const a = tr('a', '8A', 128, 6), c = tr('c', '8A', 128, 2);
  const x = { before: [a], after: [] };
  const r = sc.score([{ type: 'key', w: 100 }, { type: 'bpm', w: 100 }, { type: 'energy', w: 60 }], x, c);
  // key 1, bpm 1, energy near(2, 6, 4) = 0  -> 2/3
  assert.ok(Math.abs(r.score - 2 / 3) < 1e-9);
  const off = sc.score([{ type: 'key', w: 100 }, { type: 'energy', w: 0 }], x, c);
  assert.equal(off.fs.length, 1);
  assert.equal(off.score, 1);
});

test('key/BPM sliders are targets: 50% prefers a half-matching key', () => {
  const sc = S.makeScorer(ctx());
  const a = tr('a', '8A', 128, 6), x = { before: [a], after: [] };
  const f = [{ type: 'key', w: 55 }];
  assert.ok(sc.score(f, x, tr('far', '10A', 128, 6)).score > sc.score(f, x, tr('same', '8A', 128, 6)).score);
});

test('filters that compare with what is around are skipped with nothing around', () => {
  const sc = S.makeScorer(ctx());
  const r = sc.score([{ type: 'key', w: 100 }, { type: 'energy', w: 50 }], { before: [], after: [] }, tr('c', '8A', 128, 5));
  assert.deepEqual(r.parts, [null, 1]);
  assert.equal(r.score, 1);
});

test('in between: fit is averaged over the track before and the track after', () => {
  const sc = S.makeScorer(ctx());
  const x = { before: [tr('a', '8A', 128, 6)], after: [tr('b', '2A', 128, 6)] };
  const r = sc.score([{ type: 'key', w: 100 }], x, tr('c', '8A', 128, 6));
  assert.ok(Math.abs(r.score - (1 + S.camRaw('8A', '2A')) / 2) < 1e-9);
});

test('your ratings and tags as filters', () => {
  const sc = S.makeScorer(ctx({ tr: { c: 5 }, x: { 'a>c': 4 }, tags: { c: { g1: { rating: 3 } }, d: { g1: { rating: null } } }, tagDefs: { g1: { id: 'g1', sym: '🔥', name: 'peak' } } }));
  const x = { before: [tr('a', '8A', 128, 6)], after: [] };
  assert.equal(sc.score([{ type: 'trating', w: 100 }], x, tr('c', '8A', 128, 6)).score, 1);
  assert.equal(sc.score([{ type: 'trating', w: 100 }], x, tr('d', '8A', 128, 6)).score, 0);   // unrated
  assert.equal(sc.score([{ type: 'arating', w: 80 }], x, tr('c', '8A', 128, 6)).score, 1);    // ★4 wanted, A→C is ★4
  assert.equal(sc.score([{ type: 'tag', tag: 'g1', w: 60 }], x, tr('c', '8A', 128, 6)).score, 1);
  assert.equal(sc.score([{ type: 'tag', tag: 'g1', w: 60 }], x, tr('d', '8A', 128, 6)).score, .6); // tagged, no rating
  assert.equal(sc.score([{ type: 'tag', tag: 'gone', w: 60 }], x, tr('c', '8A', 128, 6)).fs.length, 0); // deleted tag ignored
});

test('ranking: best first, ties by title; plain lists by title', () => {
  const sc = S.makeScorer(ctx());
  const a = tr('a', '8A', 128, 6);
  const cands = [tr('zz', '8A', 128, 6), tr('bb', '3A', 128, 6), tr('aa', '8A', 128, 6)];
  assert.deepEqual(sc.rank([{ type: 'key', w: 100 }], { before: [a], after: [] }, cands).map(r => r.c.id), ['aa', 'zz', 'bb']);
  assert.deepEqual(sc.rank([{ type: 'key', w: 100 }], { before: [], after: [] }, cands).map(r => r.c.id), ['aa', 'bb', 'zz']);
});

test('preset signature ignores order and ids', () => {
  assert.equal(S.fsig([{ id: 1, type: 'key', w: 100 }, { id: 2, type: 'bpm', w: 50 }]), S.fsig([{ type: 'bpm', w: 50 }, { type: 'key', w: 100 }]));
});

test('bass clash meter: note names only when it is not green', () => {
  assert.deepEqual(S.bassMeter(43, [7, 6]), { v: 43, notes: 'G vs F#' });
  assert.deepEqual(S.bassMeter(88, [7, 6]), { v: 88, notes: '' });
  assert.deepEqual(S.bassMeter(50, [-1, -1]), { v: 50, notes: '' });
});

test('open key (Traktor) labels match Camelot: 8A = 1m, 8B = 1d, whole wheel', () => {
  assert.equal(S.openKey('8A'), '1m');
  assert.equal(S.openKey('8B'), '1d');
  assert.equal(S.openKey('1A'), '6m');    // G# minor
  assert.equal(S.openKey('12B'), '5d');   // E major
  assert.equal(S.openKey('7A'), '12m');   // D minor
  const all = new Set(); for (let n = 1; n <= 12; n++) for (const l of 'AB') all.add(S.openKey(n + l));
  assert.equal(all.size, 24);
  assert.equal(S.openKey(null), null);
});
