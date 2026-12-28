# Handy-Ansicht für Skyjo Online

Der Web-Client liegt nicht in diesem Repo. Deshalb ist die Handy-Ansicht eine eigene CSS-Datei, die du nur dazulädst.

## Einbauen

1. `handy.css` nach `css/` im Web-Ordner kopieren.
2. In `index.html` direkt nach `styles.css` einfügen:
   ```html
   <link rel="stylesheet" href="/css/handy.css" />
   ```
3. In `sw.js` `'/css/handy.css'` zu `PRECACHE_ASSETS` hinzufügen und `CACHE_NAME` hochzählen.

Rückgängig machen: die Zeile wieder entfernen.

## Was sich ändert

- Alle 12 eigenen Karten sind auf jedem Handy ganz zu sehen, auch in Safari mit Leisten.
- Ab 5 Gegnern gibt es zwei Reihen. Bisher lagen Mitspieler seitlich außerhalb des Bildes.
- Auf flachen Bildschirmen stehen Hinweis und „Abwerfen & aufdecken“ neben dem Stapel.
- Im Querformat liegt der Tisch links und das eigene Feld rechts.
- Jeder Knopf hat mindestens 44 px Tippfläche.
- Meldungen verdecken keine eigenen Karten mehr.

Farben, Inhalte, Tablet und Desktop bleiben gleich. Die Datei braucht `:has()` (Safari ab 15.4, Chrome ab 105, Firefox ab 121).

![Vorher und nachher](vorher-nachher.png)

## Prüfen

`handy-check.mjs` spielt auf acht Handygrößen mit 2, 4 und 8 Spielern je eine Runde und prüft nach jedem Zug alle Knöpfe.
Es braucht zusätzlich die Fixes aus dem Branch `fix/web-client`, sonst bleibt das Spiel bei „Bewegung reduzieren“ stehen.

```bash
npm i --no-save playwright-core
node web/handy-check.mjs http://localhost:3000 "<Pfad zu Chrome, Edge oder Brave>"
```
