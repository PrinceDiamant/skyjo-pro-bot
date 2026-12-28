/**
 * Spielerlebnis für Skyjo Online: Austeilen, Effekte, Rundenende, Tipps, Tagesrunde,
 * Erfolge, Kartenrücken und Bot-Tempo. app.js ruft nur die exportierten Funktionen auf.
 */

import { PHASES } from './engine.js';
import { chooseBotAction } from './bot.js';
import { sound } from './audio.js';
import { captureRect, flyCard } from './card-anim.js';
import * as regeln from './erlebnis-regeln.js';

const $ = (id) => document.getElementById(id);
const RUHIG = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const AUS = 'cubic-bezier(0.22, 1, 0.36, 1)';
const FARBEN = ['#5d4d91', '#6cb8e6', '#6ab550', '#f1ce47', '#dc4343'];
const TEMPO = { ruhig: 1.6, normal: 1, schnell: 0.6 };

let app = null; // { startDaily, resume, showToast, confirm }

// ---- Speicher ----

function lies(key, ersatz) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? ersatz;
  } catch {
    return ersatz;
  }
}

function schreib(key, wert) {
  try {
    localStorage.setItem(key, JSON.stringify(wert));
  } catch {}
}

const ERFOLGE_KEY = 'skyjo_erfolge_v1';
const RUECKEN_KEY = 'skyjo_kartenruecken_v1';
const TEMPO_KEY = 'skyjo_bot_tempo_v1';
const TAG_KEY = 'skyjo_tagesrunde_v1';

const geschafft = () => {
  const liste = lies(ERFOLGE_KEY, []);
  return Array.isArray(liste) ? liste : [];
};

// ---- Start: neue Bedienelemente einhängen ----

export function initErlebnis(hooks) {
  app = hooks;
  document.documentElement.dataset.ruecken = lies(RUECKEN_KEY, 'mosaik');

  $('btn-go-multi').insertAdjacentHTML(
    'afterend',
    `<button id="btn-tagesrunde" class="tages-btn" type="button">
      <strong>Tagesrunde</strong><span id="tages-info"></span>
    </button>`
  );
  $('btn-tagesrunde').addEventListener('click', tagesrundeKlick);

  document.querySelector('#view-sp-setup .page-scroll').insertAdjacentHTML(
    'beforeend',
    `<div class="surface-card">
      <span class="setting-title">Bot-Tempo</span>
      <div class="seg-control tempo-wahl" role="group" aria-label="Bot-Tempo">
        <button class="seg-btn" data-tempo="ruhig" type="button">Gemütlich</button>
        <button class="seg-btn" data-tempo="normal" type="button">Normal</button>
        <button class="seg-btn" data-tempo="schnell" type="button">Schnell</button>
      </div>
    </div>`
  );
  document.querySelector('.tempo-wahl').addEventListener('click', (e) => {
    const wahl = e.target.closest('[data-tempo]');
    if (!wahl) return;
    schreib(TEMPO_KEY, wahl.dataset.tempo);
    zeigeTempo();
  });
  zeigeTempo();

  $('stats-body').closest('.surface-card').insertAdjacentHTML(
    'afterend',
    '<div id="ruecken-karte" class="surface-card"></div><div id="erfolge-karte" class="surface-card"></div>'
  );
  $('ruecken-karte').addEventListener('click', (e) => {
    const wahl = e.target.closest('[data-wahl]');
    if (!wahl) return;
    schreib(RUECKEN_KEY, wahl.dataset.wahl);
    document.documentElement.dataset.ruecken = wahl.dataset.wahl;
    sound.playFlip();
    zeigeSammlung();
  });

  document.querySelector('.my-bar-left').insertAdjacentHTML(
    'beforeend',
    '<button id="btn-tipp" class="tipp-btn hidden" type="button">Tipp</button>'
  );
  document.addEventListener('visibilitychange', bildschirmWach);
  beiAnsicht('home');
}

export function beiAnsicht(name) {
  if (name === 'home') zeigeTagesrunde();
  if (name === 'stats') zeigeSammlung();
  bildschirmWach();
}

// ---- Bildschirm bleibt am Spieltisch an ----

let wach = null;

async function bildschirmWach() {
  const noetig = $('view-game').classList.contains('active') && document.visibilityState === 'visible';
  try {
    if (noetig && (!wach || wach.released)) wach = await navigator.wakeLock?.request('screen');
    else if (!noetig && wach) {
      await wach.release();
      wach = null;
    }
  } catch {} // z. B. Energiesparmodus: Spiel läuft normal weiter
}

// ---- Bot-Tempo ----

export const botTempo = () => TEMPO[lies(TEMPO_KEY, 'normal')] ?? 1;

function zeigeTempo() {
  const aktiv = lies(TEMPO_KEY, 'normal');
  document.querySelectorAll('[data-tempo]').forEach((b) => {
    b.classList.toggle('active', b.dataset.tempo === aktiv);
    b.setAttribute('aria-pressed', String(b.dataset.tempo === aktiv));
  });
}

// ---- Tagesrunde ----

export const TAGES_GEGNER = 'elo:1250';
export const TAGES_REGELN = { endMode: 'rounds', targetRounds: 3 };

function zeigeTagesrunde() {
  const heute = regeln.tagKey();
  const e = lies(TAG_KEY, null);
  const serie = regeln.aktuelleSerie(e, heute);
  const fertig = e?.tag === heute;
  const serienText = serie > 1 ? ` Serie: ${serie} Tage.` : '';
  $('tages-info').textContent = fertig
    ? `Heute ${e.punkte} Punkte, Platz ${e.platz}. Antippen zum Teilen.${serienText}`
    : `3 Runden, für alle die gleichen Karten.${serienText}`;
}

async function tagesrundeKlick() {
  sound.playTap();
  const heute = regeln.tagKey();
  const e = lies(TAG_KEY, null);
  if (e?.tag !== heute) {
    app.startDaily(heute);
    return;
  }
  const [j, m, t] = e.tag.split('-');
  const text = `Skyjo Tagesrunde ${t}.${m}.${j}: ${e.punkte} Punkte, Platz ${e.platz} von 4. Schaffst du weniger? ${location.origin}`;
  try {
    if (navigator.share) await navigator.share({ text });
    else {
      await navigator.clipboard.writeText(text);
      app.showToast('Ergebnis kopiert.');
    }
  } catch (err) {
    if (err?.name !== 'AbortError') app.showToast('Teilen ist hier nicht möglich.');
  }
}

// ---- Tipps und Zug-Genauigkeit ----

export function bewerteZug(state, zug) {
  if (state.phase === PHASES.SETUP_FLIP) return null;
  const idx = state.players.findIndex((p) => p.id === 'me');
  if (idx !== state.activePlayerIndex) return null;
  const bester = chooseBotAction(state, 'me', 'hard');
  return bester ? regeln.gleicherZug(state.players[idx].board, zug, bester) : null;
}

export function merkeZug(state, treffer) {
  if (treffer === null) return;
  const a = (state.analyse ??= { gut: 0, alle: 0, runde: state.roundNumber, rundeGut: 0, rundeAlle: 0 });
  if (a.runde !== state.roundNumber) Object.assign(a, { runde: state.roundNumber, rundeGut: 0, rundeAlle: 0 });
  a.alle += 1;
  a.rundeAlle += 1;
  if (treffer) {
    a.gut += 1;
    a.rundeGut += 1;
  }
}

function zeigeTippKnopf(game, roh) {
  const ich = game.players.find((p) => p.id === 'me');
  const dran =
    game.phase === PHASES.SETUP_FLIP ? ich?.setupFlipsDone < 2 : game.activePlayerId === 'me';
  const spielt = game.phase !== PHASES.ROUND_OVER && game.phase !== PHASES.GAME_OVER;
  const btn = $('btn-tipp');
  btn.classList.toggle('hidden', !(roh && !roh.tagesrunde && dran && spielt));
  btn.onclick = () => {
    if (roh.tippGenutzt) zeigeTipp(roh);
    else {
      app.confirm({
        title: 'Tipp vom Profi-Bot?',
        description: 'Er zeigt dir den Zug, den er selbst machen würde. Mit Tipps ändert diese Partie dein Elo nicht.',
        confirmLabel: 'Tipp zeigen',
        danger: false,
        onConfirm: () => {
          roh.tippGenutzt = true;
          zeigeTipp(roh);
        },
      });
    }
  };
}

function zeigeTipp(roh) {
  const setup = roh.phase === PHASES.SETUP_FLIP;
  if (!setup && roh.players[roh.activePlayerIndex].id !== 'me') return;
  const zug = chooseBotAction(roh, 'me', 'hard');
  if (!zug) return;
  const ziel = { draw_deck: 'pile-deck', draw_discard: 'pile-discard', discard_drawn: 'btn-discard-drawn' }[zug.type];
  const el = ziel ? $(ziel) : document.querySelector(`#my-board-grid [data-cell="${zug.cellIndex}"]`);
  document.querySelectorAll('.tipp-ziel').forEach((x) => x.classList.remove('tipp-ziel'));
  if (!setup) el?.classList.add('tipp-ziel');
  sound.playTap();
  app.showToast(regeln.tippText(roh, zug), 2600);
}

// ---- Effekte am Tisch ----

function ebene() {
  let el = $('effekt-ebene');
  if (!el) {
    el = document.createElement('div');
    el.id = 'effekt-ebene';
    el.setAttribute('aria-hidden', 'true');
    document.body.appendChild(el);
  }
  return el;
}

function funken(x, y, anzahl, weite, dauer, fall = 60) {
  if (RUHIG) return;
  for (let i = 0; i < anzahl; i++) {
    const p = document.createElement('i');
    p.className = 'funke';
    p.style.cssText = `left:${x}px;top:${y}px;background:${FARBEN[i % FARBEN.length]}`;
    ebene().appendChild(p);
    const w = Math.random() * Math.PI * 2;
    const r = weite * (0.4 + Math.random() * 0.6);
    const dx = Math.cos(w) * r;
    const dy = Math.sin(w) * r;
    const dreh = Math.random() * 540 - 270;
    p.animate(
      [
        { transform: 'translate(-50%, -50%) scale(0.6)', opacity: 1 },
        { transform: `translate(${dx}px, ${dy}px) rotate(${dreh / 2}deg)`, opacity: 1, offset: 0.45 },
        { transform: `translate(${dx * 1.15}px, ${dy + fall}px) rotate(${dreh}deg)`, opacity: 0 },
      ],
      { duration: dauer * (0.75 + Math.random() * 0.25), easing: AUS, fill: 'both' }
    ).onfinish = () => p.remove();
  }
}

function punktePop(rect, text, art) {
  if (!rect) return;
  const el = document.createElement('b');
  el.className = `punkte-pop ${art}`;
  el.textContent = text;
  el.style.left = `${Math.min(innerWidth - 90, Math.max(90, rect.left + rect.width / 2))}px`;
  el.style.top = `${rect.top + rect.height / 2}px`;
  ebene().appendChild(el);
  const weg = RUHIG ? 0 : -46;
  el.animate(
    [
      { transform: `translate(-50%, -50%) scale(${RUHIG ? 1 : 0.7})`, opacity: 0 },
      { transform: 'translate(-50%, -60%) scale(1)', opacity: 1, offset: 0.18 },
      { transform: `translate(-50%, calc(-50% + ${weg * 0.7}px))`, opacity: 1, offset: 0.7 },
      { transform: `translate(-50%, calc(-50% + ${weg}px))`, opacity: 0 },
    ],
    { duration: 1000, easing: AUS, fill: 'both' }
  ).onfinish = () => el.remove();
}

const mitVorzeichen = (n) => (n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '±0');

let austeilenBis = 0;

/** Zusätzliche Wartezeit für Bots, solange noch ausgeteilt wird. */
export const wartezeitAusteilen = () => Math.max(0, austeilenBis - performance.now());

function austeilen(game, meId, zelle, stapel) {
  if (RUHIG) return;
  const start = captureRect(stapel());
  let i = 0;
  for (const p of game.players) {
    if (p.id !== meId) continue;
    for (let c = 0; c < 12; c++) {
      const el = zelle(p.id, c);
      flyCard({
        fromRect: start, toRect: captureRect(el), faceDownOnly: true,
        duration: 300, delay: c * 38, arcLift: 18, hideTargetEl: el,
      });
      if (c % 3 === 0) setTimeout(() => sound.playTap(), c * 38 + 120);
    }
  }
  document.querySelectorAll('.opp-card').forEach((el) => {
    el.animate([{ opacity: 0, transform: 'scale(0.95)' }, { opacity: 1, transform: 'none' }], {
      duration: 220, delay: 70 * i++, easing: AUS, fill: 'backwards',
    });
  });
  austeilenBis = performance.now() + 760;
}

/** Nach jedem Zeichnen des Tisches: vorher/nachher vergleichen und Effekte zeigen. */
export function nachZeichnen({ vorher, game, meId, dauer, roh, zelle, stapel }) {
  zeigeTippKnopf(game, roh);
  bildschirmWach();

  const neueRunde = game.phase === PHASES.SETUP_FLIP && game.players.every((p) => p.setupFlipsDone === 0);
  if (neueRunde && vorher?.roundNumber !== game.roundNumber) {
    austeilen(game, meId, zelle, stapel);
    return;
  }
  if (!vorher || vorher.roundNumber !== game.roundNumber) return;
  if (vorher.roundEnderId === null && game.roundEnderId !== null) sound.playFinalRound();

  for (const p of game.players) {
    const alt = vorher.players.find((x) => x.id === p.id);
    if (!alt) continue;
    const weg = p.board.flatMap((c, i) => (c.removed && !alt.board[i].removed ? [i] : []));
    const mitte = weg.length ? captureRect(zelle(p.id, weg[1])) : null;
    if (weg.length) {
      const wert = weg.map((i) => alt.board[i]).find((c) => c.revealed)?.value ?? 0;
      setTimeout(() => {
        if (!mitte) return;
        const ich = p.id === meId;
        funken(mitte.left + mitte.width / 2, mitte.top + mitte.height / 2, ich ? 26 : 10, ich ? 120 : 50, 900);
        if (ich) punktePop(mitte, `Drilling ${mitVorzeichen(-3 * wert)}`, 'gross');
      }, 200);
    } else if (p.id === meId && alt.setupFlipsDone === p.setupFlipsDone && p.visibleScore !== alt.visibleScore) {
      const i = p.board.findIndex((c, k) => c.revealed !== alt.board[k].revealed || c.value !== alt.board[k].value);
      const rundeVorbei = game.phase === PHASES.ROUND_OVER || game.phase === PHASES.GAME_OVER;
      if (i >= 0 && !rundeVorbei) {
        const d = p.visibleScore - alt.visibleScore;
        const ort = captureRect(zelle(p.id, i));
        setTimeout(() => punktePop(ort, mitVorzeichen(d), d < 0 ? 'gut' : 'schlecht'), Math.min(dauer, 330));
      }
    }
  }
}

// ---- Rundenende ----

/** So lange bleiben die aufgedeckten Karten sichtbar, bevor das Ergebnis kommt. */
export const pauseVorErgebnis = (dauer) => (RUHIG ? 1200 : dauer + 1300);

export function werteAus({ roh, stats, elo }) {
  const ich = roh.players.find((p) => p.id === 'me');
  const partieEnde = roh.phase === PHASES.GAME_OVER;
  if (partieEnde && roh.tagesrunde) {
    const platz = 1 + roh.players.filter((p) => p.totalScore < ich.totalScore).length;
    const alt = lies(TAG_KEY, null);
    if (alt?.tag !== roh.tagesrunde) {
      schreib(TAG_KEY, regeln.tagesergebnis(alt, roh.tagesrunde, ich.totalScore, platz));
    }
  }
  const a = roh.analyse ?? { gut: 0, alle: 0 };
  const da = geschafft();
  const neu = regeln.neueErfolge(da, {
    stats,
    elo,
    partieEnde,
    runde: ich.lastRoundScore,
    gewonnen: partieEnde && roh.winners.includes('me'),
    tipps: Boolean(roh.tippGenutzt),
    zuege: a.alle,
    genauigkeit: regeln.prozent(a.gut, a.alle),
    gegner: roh.players.filter((p) => p.isBot).map((p) => p.botDifficulty),
    tagesserie: regeln.aktuelleSerie(lies(TAG_KEY, null), regeln.tagKey()),
  });
  if (neu.length) schreib(ERFOLGE_KEY, [...da, ...neu]);
  roh.neueErfolge = neu;
}

export function ergebnisExtras(game, meId, roh) {
  let html = '';
  for (const id of roh?.neueErfolge ?? []) {
    const e = regeln.ERFOLGE.find((x) => x.id === id);
    const k = regeln.KARTENRUECKEN.find((x) => x.erfolg === id);
    if (e) {
      html += `<div class="erfolg-neu"><strong>Erfolg: ${e.titel}</strong>${k ? `<span>Neuer Kartenrücken „${k.name}“ in der Statistik.</span>` : ''}</div>`;
    }
  }
  html += verlauf(game, meId);
  const a = roh?.analyse;
  if (a?.runde === game.roundNumber && a.rundeAlle > 0) {
    html += `<div class="genauigkeit">
      <strong>${regeln.prozent(a.rundeGut, a.rundeAlle)} %</strong>
      <span>deiner Züge in dieser Runde hätte der Profi-Bot auch so gespielt. Ganze Partie: ${regeln.prozent(a.gut, a.alle)} %.</span>
    </div>`;
  }
  if (roh?.tippGenutzt && game.phase === PHASES.GAME_OVER) {
    html += '<p class="muted-tiny">Mit Tipps gespielt, dein Elo bleibt gleich.</p>';
  }
  return html;
}

const sicher = (s) => String(s).replace(/[&<>"]/g, (z) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[z]);

/** Punkteverlauf: eigene Linie betont, alle anderen zurückgenommen. Genaue Werte stehen in der Tabelle. */
export function verlauf(game, meId) {
  const runden = game.roundHistory ?? [];
  if (runden.length < 2) return '';
  const B = 320, H = 124, L = 26, R = 62, O = 8, U = 20;
  const reihe = (id) => [0, ...runden.map((r) => r.scores[id]?.total ?? 0)];
  const ziel = game.settings.endMode === 'points' ? game.settings.targetPoints : 0;
  const alle = game.players.flatMap((p) => reihe(p.id));
  const max = Math.max(ziel, ...alle, 10);
  const min = Math.min(0, ...alle);
  const x = (i) => L + (i / runden.length) * (B - L - R);
  const y = (v) => O + ((max - v) / (max - min)) * (H - O - U);
  const linie = (p, klasse) =>
    `<polyline class="${klasse}" points="${reihe(p.id).map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}"><title>${sicher(p.name)}: ${p.totalScore}</title></polyline>`;
  const ich = game.players.find((p) => p.id === meId);
  const andere = game.players.filter((p) => p.id !== meId);
  const bester = andere.reduce((a, b) => (b.totalScore < a.totalScore ? b : a), andere[0]);
  const schild = (p, text) => `<text x="${x(runden.length) + 8}" y="${(y(p.totalScore) + 4).toFixed(1)}">${sicher(text)}</text>`;
  const platz = ich && bester && Math.abs(y(ich.totalScore) - y(bester.totalScore)) >= 13;
  const raster = [...new Set([0, ziel || max])]
    .map((v) => `<line class="raster" x1="${L}" x2="${B - R}" y1="${y(v)}" y2="${y(v)}"/><text class="achse" x="${L - 5}" y="${y(v) + 4}" text-anchor="end">${v}</text>`)
    .join('');
  return `<figure class="verlauf">
    <figcaption>Punkteverlauf, weniger ist besser</figcaption>
    <svg viewBox="0 0 ${B} ${H}" role="img" aria-label="Punkteverlauf über ${runden.length} Runden">
      ${raster}
      <text class="achse" x="${x(1)}" y="${H - 4}" text-anchor="middle">Runde 1</text>
      <text class="achse" x="${x(runden.length)}" y="${H - 4}" text-anchor="middle">${runden.length}</text>
      ${andere.map((p) => linie(p, 'andere')).join('')}
      ${ich ? `${linie(ich, 'ich')}<circle cx="${x(runden.length)}" cy="${y(ich.totalScore)}" r="4"/>${schild(ich, 'Du')}` : ''}
      ${platz ? schild(bester, bester.name.slice(0, 8)) : ''}
    </svg>
  </figure>`;
}

/** Beim Öffnen des Ergebnisses: Punkte hochzählen, Zeilen einblenden, Sieg feiern. */
export function ergebnisGeoeffnet(game, meId) {
  if (game.phase === PHASES.GAME_OVER && game.winners.includes(meId)) {
    for (let i = 0; i < 4; i++) {
      setTimeout(() => funken(innerWidth * (0.2 + 0.2 * i), innerHeight * 0.28, 24, 170, 2000, 260), i * 180);
    }
  }
  if (RUHIG) return;
  document.querySelectorAll('#modal-summary-body tbody tr').forEach((tr, i) => {
    tr.animate([{ opacity: 0, transform: 'translateY(6px)' }, { opacity: 1, transform: 'none' }], {
      duration: 220, delay: i * 70, easing: AUS, fill: 'backwards',
    });
    const feld = tr.querySelector('td:last-child strong');
    const ende = Number(feld?.textContent);
    const plus = parseInt(tr.querySelector('td.num')?.textContent, 10);
    if (!feld || !Number.isFinite(ende) || !Number.isFinite(plus)) return;
    const start = performance.now() + i * 70;
    const schritt = (jetzt) => {
      const t = Math.min(1, Math.max(0, (jetzt - start) / 650));
      feld.textContent = String(Math.round(ende - plus * (1 - t) ** 3));
      if (t < 1 && feld.isConnected) requestAnimationFrame(schritt);
      else feld.textContent = String(ende);
    };
    requestAnimationFrame(schritt);
  });
}

// ---- Sammlung in der Statistik ----

function zeigeSammlung() {
  const da = geschafft();
  const aktiv = document.documentElement.dataset.ruecken;
  $('ruecken-karte').innerHTML = `
    <span class="setting-title">Kartenrücken</span>
    <div class="ruecken-reihe">
      ${regeln.KARTENRUECKEN.map((k) => {
        const frei = !k.erfolg || da.includes(k.erfolg);
        const wie = regeln.ERFOLGE.find((e) => e.id === k.erfolg)?.titel;
        return `<button type="button" class="ruecken-wahl" ${frei ? `data-wahl="${k.id}"` : 'disabled'} aria-pressed="${k.id === aktiv}">
          <span class="skyjo-card card-back" data-muster="${k.id}"></span>
          <strong>${k.name}</strong><small>${frei ? (k.id === aktiv ? 'Aktiv' : 'Auswählen') : `Für „${wie}“`}</small>
        </button>`;
      }).join('')}
    </div>`;
  $('erfolge-karte').innerHTML = `
    <div class="setting-head"><span class="setting-title">Erfolge</span><span class="setting-badge">${da.length} von ${regeln.ERFOLGE.length}</span></div>
    <ul class="erfolge">
      ${regeln.ERFOLGE.map((e) => {
        const ok = da.includes(e.id);
        return `<li class="${ok ? 'ok' : ''}"><i aria-hidden="true">${ok ? '✓' : ''}</i><div><strong>${e.titel}</strong><span>${e.text}</span></div><span class="nur-vorlesen">${ok ? 'geschafft' : 'offen'}</span></li>`;
      }).join('')}
    </ul>`;
}
