import unittest
from pathlib import Path
from quality_check import load_rules, load_transcript, evaluate_transcript


class QualityTest(unittest.TestCase):
    def test_examples(self):
        rules = load_rules(Path("qc_rules.json"))
        for call, score in [("A", 100), ("B", 40)]:
            with self.subTest(call=call):
                summary, rows = evaluate_transcript(load_transcript(Path(f"examples/{call}.json")), rules)
                self.assertEqual(summary["score"], score)
                self.assertEqual(len(rows), 5)
                self.assertEqual(summary["passed"], call == "A")
