"""Run the offline tests and print a Markdown pass/fail table (paste into test-log.md).
Usage:  python tests/run_tests.py
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


class Recorder(unittest.TextTestResult):
    rows = []

    def _log(self, test, status):
        doc = (test._testMethodDoc or test._testMethodName).strip()
        Recorder.rows.append((test._testMethodName, doc, status))

    def addSuccess(self, test):
        super().addSuccess(test); self._log(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err); self._log(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err); self._log(test, "FAIL (error)")


suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
unittest.TextTestRunner(stream=open("/dev/null", "w"), resultclass=Recorder).run(suite)
print("| # | Test | What it checks | Result |\n|---|------|----------------|--------|")
for i, (name, doc, status) in enumerate(sorted(Recorder.rows), 1):
    print(f"| {i} | `{name}` | {doc} | **{status}** |")
passed = sum(r[2] == "PASS" for r in Recorder.rows)
print(f"\n**{passed} / {len(Recorder.rows)} passed.**")
