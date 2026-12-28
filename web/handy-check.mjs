// Spielt auf acht Handygrößen mit 2, 4 und 8 Spielern je eine Runde und prüft nach jedem Zug:
// Ist jeder Button sichtbar, frei, mindestens 44 px groß, und überlappt am Tisch nichts?
//
//   npm i --no-save playwright-core
//   node web/handy-check.mjs http://localhost:3000 [Pfad zu Chrome/Edge/Brave]
import { chromium } from 'playwright-core';

const [url, executablePath] = process.argv.slice(2);
if (!url) throw new Error('Aufruf: node web/handy-check.mjs <URL> [Browser-Pfad]');

const SIZES = [[320, 568], [360, 640], [375, 667], [390, 664], [390, 844], [430, 932], [667, 375], [844, 390]];

function findProblems() {
  const problems = [];
  const layer =
    [...document.querySelectorAll('.modal-backdrop:not(.hidden)')].pop() || document.querySelector('.view.active');
  const isTable = layer.id === 'view-game';

  for (const el of layer.querySelectorAll('button, summary, input, [role=button]')) {
    if (!el.checkVisibility()) continue;
    const name = el.id || el.getAttribute('aria-label') || el.className || el.textContent.trim();
    if (!isTable) el.scrollIntoView({ block: 'center' });
    const r = el.getBoundingClientRect();
    if (r.top < -1 || r.left < -1 || r.bottom > innerHeight + 1 || r.right > innerWidth + 1) {
      problems.push(`abgeschnitten: ${name}`);
      continue;
    }
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    if (!el.disabled && !el.contains(hit)) problems.push(`verdeckt: ${name}`);
    const text = document.createRange();
    text.selectNodeContents(el);
    if (el.classList.contains('btn') && text.getBoundingClientRect().width > r.width) problems.push(`Text läuft über: ${name}`);
    const touch = getComputedStyle(el, '::before');
    const w = Math.max(r.width, parseFloat(touch.width) || 0);
    const h = Math.max(r.height, parseFloat(touch.height) || 0);
    if (Math.min(w, h) < 43.5) problems.push(`zu klein: ${name} ${Math.round(w)}x${Math.round(h)}`);
  }

  if (isTable) {
    const parts = ['.game-top-left', '.game-top-right', '#opponents-strip', '#turn-banner', '#pile-deck',
      '#drawn-spotlight', '#pile-discard', '#btn-discard-drawn', '.my-bar', '#my-board-grid']
      .map((s) => [s, document.querySelector(s)])
      .filter(([, el]) => el.checkVisibility())
      .map(([s, el]) => [s, el.getBoundingClientRect()]);
    parts.forEach(([a, p], i) => {
      for (const [b, q] of parts.slice(i + 1)) {
        const x = Math.min(p.right, q.right) - Math.max(p.left, q.left);
        const y = Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top);
        if (x > 1 && y > 1) problems.push(`überlappt: ${a} und ${b}`);
      }
    });
  }
  return problems;
}

const browser = await chromium.launch({ executablePath });
const found = new Map();
let checks = 0;
let rounds = 0;

async function checkSize([width, height]) {
  for (const players of [2, 4, 8]) {
    const context = await browser.newContext({
      viewport: { width, height }, isMobile: true, hasTouch: true, serviceWorkers: 'block', reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    const note = (text) => found.set(text, (found.get(text) || new Set()).add(`${width}x${height}`));
    page.on('pageerror', (e) => note(`JS-Fehler: ${e.message}`));
    await page.addInitScript(() => {
      const wait = window.setTimeout;
      window.setTimeout = (fn, ms, ...args) => wait(fn, ms / 40, ...args);
    });
    const check = async () => {
      checks += 1;
      for (const p of await page.evaluate(findProblems)) note(p);
    };
    const tap = (id) => page.evaluate((i) => document.getElementById(i).click(), id);

    await page.goto(url);
    await check();
    for (const [open, back] of [['btn-home-rules', 'btn-rules-back'], ['btn-home-stats', 'btn-stats-back'], ['btn-go-multi', 'btn-online-back']]) {
      await tap(open);
      await check();
      await tap(back);
    }
    await tap('btn-go-single');
    await tap('sp-mode-manual');
    await tap('sp-preset-custom');
    await check();
    for (let i = 0; i < 7; i++) await tap('sp-players-dec');
    for (let i = 2; i < players; i++) await tap('sp-players-inc');
    await tap('btn-start-single');

    let done = false;
    for (let step = 0; step < 3000 && !done; step++) {
      await check();
      const state = await page.evaluate(() => {
        const summary = document.getElementById('modal-summary');
        if (!summary.classList.contains('hidden')) {
          summary.querySelector('#modal-summary-actions button').click();
          return 'round';
        }
        const moves = [...document.querySelectorAll('#view-game .selectable, #view-game .flip-target, #btn-discard-drawn')]
          .filter((el) => !el.disabled && el.checkVisibility());
        moves[Math.floor(Math.random() * moves.length)]?.click();
        return 'move';
      });
      done = state === 'round';
      await page.waitForTimeout(12);
    }
    if (done) rounds += 1;
    else note(`Partie mit ${players} Spielern hängt`);
    await context.close();
  }
}
for (let i = 0; i < SIZES.length; i += 4) await Promise.all(SIZES.slice(i, i + 4).map(checkSize));
await browser.close();

for (const [text, sizes] of found) console.log(`${text}  (${[...sizes].join(', ')})`);
console.log(`${checks} Prüfungen, ${rounds} Runden, ${found.size} Probleme`);
process.exitCode = found.size ? 1 : 0;
