from src.monitor import analyze, percentile, psi, read_events, summarize


def test_percentile():
    assert percentile([10, 20, 30], 0.5) == 20
    assert percentile([], 0.95) is None


def test_psi():
    assert abs(psi([10, 20, 40, 90], [10, 20, 40, 90])) < 1e-10
    assert psi([10] * 20, [100] * 20) > 0.2


def test_alerts():
    report = analyze(read_events('data/baseline.jsonl'), read_events('data/current.jsonl'))
    assert report['current']['requests'] == 20
    assert len(report['alerts']) >= 2


def test_empty_current():
    report = analyze(read_events('data/baseline.jsonl'), [])
    assert report['current']['requests'] == 0
    assert report['alerts'][0]['metric'] == 'requests'
