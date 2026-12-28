# Spielerlebnis für Skyjo Online

Neue Funktionen und Animationen für den Web-Client. Fast alles steckt in eigenen Dateien,
`js/app.js` bekommt nur kurze Aufrufe. Am Server ändert sich nichts.

![Austeilen, Drilling, Sieg, Rundenende, Erfolge](erlebnis.png)

## Was neu ist

| Neu | Was passiert | Wo |
| --- | --- | --- |
| **Austeilen** | Karten fliegen zu Rundenbeginn vom Stapel auf dein Feld | überall |
| **Punkte-Effekte** | `+5` oder `−3` direkt an der Karte, Funken beim Drilling | überall |
| **Rundenende** | Aufgedeckte Karten bleiben kurz sichtbar, dann zählen die Punkte hoch. Dazu ein Verlauf über alle Runden | überall |
| **Sieg und Niederlage** | Konfetti nur beim Sieg. Wer verliert, hört nicht mehr den Siegton | überall |
| **Töne** | Ton beim letzten Zug, im Multiplayer auch, wenn du dran bist | überall |
| **Tagesrunde** | 3 Runden, jeden Tag für alle dieselben Karten, mit Serie und Teilen | Singleplayer |
| **Tipp** | Zeigt den Zug des Profi-Bots. Partien mit Tipps ändern das Elo nicht | Singleplayer, nicht in der Tagesrunde |
| **Genauigkeit** | Wie viele deiner Züge der Profi-Bot auch gespielt hätte | Singleplayer |
| **Erfolge und Kartenrücken** | 12 Erfolge, 4 davon schalten einen Kartenrücken frei | Statistik |
| **Bot-Tempo** | Gemütlich, Normal, Schnell | Singleplayer |
| **Bildschirm bleibt an** | Solange du am Spieltisch bist | überall |
| **Rückfrage** | Eine neue Partie überschreibt die gespeicherte nicht mehr ungefragt | Singleplayer |

Mit „Bewegung reduzieren“ fallen Flüge und Funken weg, spielbar bleibt alles.

## Einbauen

Vorher müssen `client-fixes.patch` ([Anleitung](CLIENT-FIXES.md)) und `handy.css` ([Anleitung](README.md)) drin sein.

1. `erlebnis.css` nach `css/` kopieren, `erlebnis.js` und `erlebnis-regeln.js` nach `js/`. `handy.css` neu kopieren.
2. Im Web-Ordner: `git apply erlebnis.patch`
3. In `index.html` nach `handy.css` einfügen:
   ```html
   <link rel="stylesheet" href="/css/erlebnis.css" />
   ```
4. In `sw.js` zu `PRECACHE_ASSETS` hinzufügen und `CACHE_NAME` hochzählen:
   ```js
   '/css/erlebnis.css',
   '/js/erlebnis.js',
   '/js/erlebnis-regeln.js',
   ```

## Prüfen

```bash
node --test web/erlebnis.test.mjs     # Tagesrunde, Serie, Tipps, Erfolge
node web/handy-check.mjs http://localhost:3000 "<Pfad zu Chrome, Edge oder Brave>"
```

## Gut zu wissen

- Erfolge, Serie und Tagesergebnis liegen nur im Browser (`localStorage`). Eine Rangliste bräuchte den Server.
- Kommt eine neue Version von `engine.js` mit anderem Mischen, ändern sich auch die Karten der Tagesrunde.
