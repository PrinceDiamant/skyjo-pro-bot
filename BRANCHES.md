# Was steckt in welchem Branch?

Jeder Branch behandelt genau ein Thema. Alle starten bei `main` und lassen sich in beliebiger Reihenfolge einzeln übernehmen.
Einzige Ausnahme: `feature/spielerlebnis` baut auf den anderen sechs auf und kommt zuletzt.

| Branch | Was er bringt | Geänderte Dateien | Test |
| --- | --- | --- | --- |
| `fix/web-client` | **Zuerst ansehen.** Spiel hängt bei „Bewegung reduzieren“, Partie nach Neuladen weg, Zurück-Taste, Rundenton, letzter Bot-Zug | `web/client-fixes.patch`, Anleitung in `web/CLIENT-FIXES.md` | im Browser geprüft |
| `feature/handy-ansicht` | Alle Karten, Gegner und Knöpfe auf jedem Handy sichtbar, hoch und quer | `web/handy.css`, Anleitung in `web/README.md` | `web/handy-check.mjs` |
| `fix/bot-last-turn` | Profi und Godmode spielen den letzten Zug einer Runde optimal | `bot.py` | `test_last_turn.py` |
| `fix/elo-rating` | Niederlage brachte ohne Bot-Stufen +15 Elo, alte `adaptive:0..1`-Bots waren bis 135 Elo zu niedrig bewertet | `skill_curriculum.py` | `test_elo.py` |
| `fix/engine-validation` | Falsche Spielerzahl, doppelte IDs, ungültige Felder und zu früher Rundenstart werden sauber abgelehnt | `engine.py` | `test_engine_validation.py` |
| `fix/benchmark` | `benchmarks/benchmark.py` startet wieder | `benchmark.py` | `test_benchmark.py` |
| `feature/spielerlebnis` | **Neue Funktionen:** Tagesrunde, Tipps, Erfolge, Kartenrücken, Bot-Tempo, Austeilen, Drilling- und Siegeffekte, Punkteverlauf | `web/erlebnis*`, Anleitung in `web/ERLEBNIS.md` | `web/erlebnis.test.mjs`, `web/handy-check.mjs` |
| `alles-zusammen` | Alle sieben Branches zusammengeführt, dazu diese Übersicht | alle oben | alle |

## Ansehen und übernehmen

```bash
git diff main...fix/bot-last-turn     # nur die Änderungen dieses Branches
git merge fix/bot-last-turn           # einzeln übernehmen
git merge alles-zusammen              # oder alles auf einmal
```

## Was sich für vorhandenen Code ändern kann

- `create_game_state` wirft jetzt `ValueError` bei weniger als 2 oder mehr als 8 Spielern und bei doppelten IDs.
- `start_new_round` wirft `ValueError`, solange die laufende Runde nicht beendet ist.
- `update_pairwise_elo` wirft `ValueError`, wenn Punkte- und Stufenliste verschieden lang sind.
