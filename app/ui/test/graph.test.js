const test = require('node:test');
const assert = require('node:assert');
const G = require('../js/graph.js');

const g = () => ({ nodes: [['a', 'A'], ['b', 'B'], ['c1', 'C1'], ['c2', 'C2'], ['f', 'F'], ['a2', 'A'], ['d1', 'D'], ['d2', 'D']].map(([id, track]) => ({ id, track })),
  links: [['a', 'b'], ['b', 'c1'], ['b', 'c2'], ['c1', 'f'], ['c2', 'f']] });

test('branch and rejoin: reach forward and backward', () => {
  const x = g();
  assert.deepEqual([...G.reach(x, ['b'], 1)].sort(), ['b', 'c1', 'c2', 'f']);
  assert.deepEqual([...G.reach(x, ['f'], -1)].sort(), ['a', 'b', 'c1', 'c2', 'f']);
});

test('a track is never played twice on one route: loops and repeats refused', () => {
  const x = g();
  assert.notEqual(G.linkOK(x, 'f', 'a'), true);   // loop back (a loop repeats every track on it)
  assert.equal(G.linkOK(x, 'f', 'a2'), 'A');      // same track again further on
  assert.equal(G.linkOK(x, 'f', 'f'), 'F');
  assert.equal(G.linkOK(x, 'f', 'd1'), true);
});

test('the same track on two branches is fine', () => {
  const x = g();
  assert.equal(G.linkOK(x, 'c1', 'd1'), true); x.links.push(['c1', 'd1']);
  assert.equal(G.linkOK(x, 'c2', 'd2'), true); x.links.push(['c2', 'd2']);
  // but joining the two copies on one route is not
  assert.equal(G.linkOK(x, 'd1', 'd2'), 'D');
});

test('layout puts each track right of everything before it', () => {
  const x = g(); const { pos } = G.geo(x, null, 11);
  for (const [a, b] of x.links) assert.ok(pos[a].x < pos[b].x, a + '->' + b);
});
