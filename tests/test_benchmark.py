"""The benchmark script must stay runnable when BotConfig gains new fields."""

from __future__ import annotations

import runpy
import unittest
from pathlib import Path


class TestBenchmark(unittest.TestCase):
    def test_script_loads_and_plays_one_pair(self) -> None:
        script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
        bench = runpy.run_path(str(script))
        baseline = bench["TEXTBOOK_BASELINE"]
        win_rate, _, _ = bench["run_mirrored_matchup"](baseline, baseline, num_players=2, pairs=1)
        self.assertEqual(win_rate, 50.0)


if __name__ == "__main__":
    unittest.main()
