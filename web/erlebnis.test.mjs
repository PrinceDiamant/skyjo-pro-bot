import test from 'node:test';
import assert from 'node:assert/strict';
import * as r from './erlebnis-regeln.js';

const feld = (value, revealed = true) => ({ value, revealed, removed: false });

test('Tagesrunde: gleicher Tag gibt gleiche Karten, anderer Tag oder andere Runde nicht', () => {
  const zieh = (tag, runde) => Array.from({ length: 5 }, r.deckRng(tag, runde));
  assert.deepEqual(zieh('2026-12-28', 1), zieh('2026-12-28', 1));
  assert.notDeepEqual(zieh('2026-12-28', 1), zieh('2026-12-28', 2));
  assert.notDeepEqual(zieh('2026-12-28', 1), zieh('2026-12-29', 1));
  for (const x of zieh('2026-12-28', 1)) assert.ok(x >= 0 && x < 1);
  assert.equal(r.deckRng(undefined, 1), Math.random);
});

test('Serie zählt über den Jahreswechsel und reißt nach einem Tag Pause', () => {
  const a = r.tagesergebnis(null, '2026-12-31', 30, 2);
  const b = r.tagesergebnis(a, '2027-01-01', 20, 1);
  assert.equal(b.serie, 2);
  assert.equal(r.tagesergebnis(b, '2027-01-03', 20, 1).serie, 1);
  assert.equal(r.aktuelleSerie(b, '2027-01-02'), 2);
  assert.equal(r.aktuelleSerie(b, '2027-01-03'), 0);
});

test('Zugvergleich: gleichwertige Felder zählen als Treffer', () => {
  const board = Array.from({ length: 12 }, () => feld(null, false));
  board[0] = feld(5);
  const tausch = (cellIndex) => ({ type: 'swap_card', cellIndex });
  assert.ok(r.gleicherZug(board, tausch(1), tausch(6)));
  assert.ok(!r.gleicherZug(board, tausch(1), tausch(4)));
  assert.ok(!r.gleicherZug(board, tausch(1), { type: 'discard_drawn' }));
  assert.ok(r.gleicherZug(board, { type: 'draw_deck' }, { type: 'draw_deck' }));
});

test('Tipp nennt den Drilling nur, wenn er wirklich entsteht', () => {
  const board = Array.from({ length: 12 }, () => feld(3));
  board[0] = feld(9);
  board[4] = feld(9);
  const state = { players: [{ board }], activePlayerIndex: 0, discardPile: [1], drawnCard: 9 };
  assert.match(r.tippText(state, { type: 'swap_card', cellIndex: 8 }), /räumt die Spalte/);
  assert.doesNotMatch(r.tippText(state, { type: 'swap_card', cellIndex: 1 }), /räumt die Spalte/);
});

test('Erfolge gibt es einmal, und mit Tipps nicht für Godmode', () => {
  const c = {
    stats: { wins: 1, bestStreak: 1, triplesCleared: 0 }, runde: 0, partieEnde: true, gewonnen: true,
    tipps: false, zuege: 30, genauigkeit: 85, elo: 900, gegner: ['expert'], tagesserie: 0,
  };
  assert.deepEqual(r.neueErfolge([], c), ['sieg', 'null', 'genau', 'godmode']);
  assert.deepEqual(r.neueErfolge(['sieg', 'null'], { ...c, tipps: true }), []);
  for (const k of r.KARTENRUECKEN) assert.ok(k.erfolg === null || r.ERFOLGE.some((e) => e.id === k.erfolg));
});
