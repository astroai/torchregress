from __future__ import annotations

import json

from tools import benchmark_smoke


def test_every_case_runs_and_has_a_limit() -> None:
    limits = json.loads(benchmark_smoke.LIMITS.read_text())
    assert set(benchmark_smoke.run(repeats=1)) == set(limits)
