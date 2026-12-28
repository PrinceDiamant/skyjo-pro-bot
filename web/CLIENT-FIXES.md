# Fehlerbehebungen für den Web-Client

Der Web-Client liegt nicht in diesem Repo. Deshalb gibt es die Fixes als Patch für `js/app.js` und `js/bot.js`
(Stand der Live-Seite vom 27.12.2026).

## Einspielen

Im Web-Ordner, also dort, wo `index.html` liegt:

```bash
git apply --check client-fixes.patch
git apply client-fixes.patch
```

Danach in `sw.js` `CACHE_NAME` hochzählen, damit alle die neue Version bekommen.

## Was behoben ist

| Fehler | So stellst du ihn nach | Jetzt |
| --- | --- | --- |
| **Spiel bleibt hängen** | Am Handy „Bewegung reduzieren“ einschalten, Singleplayer starten. „Du bist dran“ erscheint, Stapel und Ablage bleiben gesperrt. | Beide werden auch ohne Animation freigegeben. |
| **Partie ist weg** | Mitten im Spiel neu laden, oder das Handy schließt den Tab. | Nach jedem Zug wird gespeichert, „Fortsetzen“ steht auf der Startseite. |
| **Zurück-Taste verlässt die App** | Im Spiel die Zurück-Taste drücken. | Schließt offene Fenster oder fragt „Partie verlassen?“. |
| **Kein Ton am Rundenende** | Runde beenden. Der Client wartet auf `round_ended`, die Engine sendet `round_over`. | Der Ton kommt. |
| **Bot verschenkt Punkte im letzten Zug** | Der letzte Spieler hält Karten zurück, obwohl nach ihm niemand mehr zieht. | Er nimmt den besten Zug für sich (wie `fix/bot-last-turn` in Python). |

Hat der Server eine eigene Kopie von `bot.js`, braucht sie dieselbe Änderung.
