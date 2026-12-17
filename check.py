"""Run the six Chapter 08 tests and export the measured count."""

import json
from pathlib import Path

import pytest


class Results:
    def __init__(self):
        self.passed = set()

    def pytest_runtest_logreport(self, report):
        # Setup and teardown also emit reports. Count only the test body.
        if report.when == "call" and report.passed:
            self.passed.add(report.nodeid)
        if report.failed:
            self.passed.discard(report.nodeid)


def main():
    root = Path(__file__).resolve().parent
    results = Results()
    status = pytest.main([str(root / "test_ablation.py")], plugins=[results])
    report = {"session": "08", "passed": len(results.passed), "total": 6}
    path = root / "progress.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path.name, report)
    return int(status) or int(report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
