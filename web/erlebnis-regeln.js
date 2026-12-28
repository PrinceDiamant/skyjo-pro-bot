/**
 * Reine Spiellogik für Tagesrunde, Zug-Genauigkeit, Tipps und Erfolge.
 * Kein DOM, kein Speicher: testbar mit `node --test web/erlebnis.test.mjs`.
 */

// ---- Zufall mit festem Startwert (alle bekommen dieselbe Tagesrunde) ----

export function rngAus(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return () => {
    h = (h + 0x6d2b79f5) | 0;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Kartendeck einer Runde: hängt nur von Tag und Runde ab, nie vom Spielverlauf. */
export function deckRng(tag, runde) {
  return tag ? rngAus(`${tag}|runde${runde}`) : Math.random;
}

/** Alles andere (Bots, Startspieler, Nachmischen): aus dem Spielstand, damit es Neuladen übersteht. */
export function zugRng(state) {
  if (!state.tagesrunde) return Math.random;
  const start = state.players.reduce((n, p) => n + p.setupFlipsDone, 0);
  return rngAus([state.tagesrunde, state.roundNumber, state.turnCounter, state.phase, start].join('|'));
}

export function tagKey(datum = new Date()) {
  const zwei = (n) => String(n).padStart(2, '0');
  return `${datum.getFullYear()}-${zwei(datum.getMonth() + 1)}-${zwei(datum.getDate())}`;
}

function vortag(key) {
  const [j, m, t] = key.split('-').map(Number);
  return tagKey(new Date(j, m - 1, t - 1));
}

export function tagesergebnis(alt, tag, punkte, platz) {
  const serie = alt?.tag === vortag(tag) ? alt.serie + 1 : 1;
  return { tag, punkte, platz, serie };
}

/** Serie, die heute noch zählt: gestern oder heute gespielt. */
export function aktuelleSerie(ergebnis, heute) {
  return ergebnis && (ergebnis.tag === heute || ergebnis.tag === vortag(heute)) ? ergebnis.serie : 0;
}

// ---- Zug-Genauigkeit ----

function feldBild(board, idx) {
  const zelle = (c) => (c.removed ? 'x' : c.revealed ? String(c.value) : '?');
  const spalte = [idx % 4, (idx % 4) + 4, (idx % 4) + 8].filter((i) => i !== idx);
  return `${zelle(board[idx])}:${spalte.map((i) => zelle(board[i])).sort().join(',')}`;
}

/** Gleicher Zug? Felder mit gleicher Karte und gleicher Spalte sind gleich gut. */
export function gleicherZug(board, a, b) {
  if (a.type !== b.type) return false;
  if (a.cellIndex === undefined || a.cellIndex === null) return true;
  return a.cellIndex === b.cellIndex || feldBild(board, a.cellIndex) === feldBild(board, b.cellIndex);
}

export function prozent(gut, gesamt) {
  return gesamt > 0 ? Math.round((gut / gesamt) * 100) : null;
}

// ---- Tipps ----

export function tippText(state, zug) {
  const board = state.players[state.activePlayerIndex].board;
  const ablage = state.discardPile[state.discardPile.length - 1];
  switch (zug.type) {
    case 'draw_discard':
      return `Nimm die ${ablage} von der Ablage.`;
    case 'draw_deck':
      return `Zieh vom Stapel, die ${ablage} bringt dir gerade zu wenig.`;
    case 'discard_drawn':
      return `Wirf die ${state.drawnCard} ab und deck eine Karte auf.`;
    case 'flip_card':
      return 'Deck die markierte Karte auf.';
    case 'swap_card': {
      const i = zug.cellIndex;
      const andere = [i % 4, (i % 4) + 4, (i % 4) + 8].filter((k) => k !== i).map((k) => board[k]);
      const drilling = andere.every((c) => c.revealed && !c.removed && c.value === state.drawnCard);
      const ziel = board[i].revealed ? `deine ${board[i].value}` : 'die markierte verdeckte Karte';
      return `Tausch die ${state.drawnCard} gegen ${ziel}${drilling ? '. Das räumt die Spalte ab!' : '.'}`;
    }
    default:
      return 'Deck zwei Karten in verschiedenen Spalten auf.';
  }
}

// ---- Erfolge ----

export const ERFOLGE = [
  { id: 'sieg', titel: 'Erster Sieg', text: 'Gewinne eine Partie.', ok: (c) => c.stats.wins >= 1 },
  { id: 'serie3', titel: 'Drei in Folge', text: 'Gewinne 3 Partien hintereinander.', ok: (c) => c.stats.bestStreak >= 3 },
  { id: 'drilling', titel: 'Aufgeräumt', text: 'Räum deinen ersten Drilling ab.', ok: (c) => c.stats.triplesCleared >= 1 },
  { id: 'drilling25', titel: 'Drillingsjagd', text: 'Räum 25 Drillinge ab.', ok: (c) => c.stats.triplesCleared >= 25 },
  { id: 'minus', titel: 'Unter null', text: 'Beende eine Runde mit Minuspunkten.', ok: (c) => c.runde < 0 },
  { id: 'null', titel: 'Punktlandung', text: 'Beende eine Runde mit genau 0 Punkten.', ok: (c) => c.runde === 0 },
  { id: 'genau', titel: 'Scharfer Blick', text: 'Spiel eine Partie ohne Tipps mit 80 % Genauigkeit.', ok: (c) => c.partieEnde && !c.tipps && c.zuege >= 20 && c.genauigkeit >= 80 },
  { id: 'elo1000', titel: 'Vierstellig', text: 'Erreiche 1000 Elo.', ok: (c) => c.elo >= 1000 },
  { id: 'elo1250', titel: 'Taktiker', text: 'Erreiche 1250 Elo.', ok: (c) => c.elo >= 1250 },
  { id: 'godmode', titel: 'Endboss besiegt', text: 'Gewinne ohne Tipps gegen Godmode.', ok: (c) => c.gewonnen && !c.tipps && c.gegner.includes('expert') },
  { id: 'tag', titel: 'Tagesgast', text: 'Spiel eine Tagesrunde.', ok: (c) => c.tagesserie >= 1 },
  { id: 'tag7', titel: 'Volle Woche', text: 'Spiel 7 Tage hintereinander die Tagesrunde.', ok: (c) => c.tagesserie >= 7 },
];

export function neueErfolge(schonDa, kontext) {
  return ERFOLGE.filter((e) => !schonDa.includes(e.id) && e.ok(kontext)).map((e) => e.id);
}

export const KARTENRUECKEN = [
  { id: 'mosaik', name: 'Mosaik', erfolg: null },
  { id: 'nacht', name: 'Nacht', erfolg: 'sieg' },
  { id: 'welle', name: 'Welle', erfolg: 'tag' },
  { id: 'raute', name: 'Raute', erfolg: 'elo1250' },
  { id: 'gold', name: 'Gold', erfolg: 'godmode' },
];
