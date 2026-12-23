"""Issue 12: a skipped test is never counted as passed."""
import pytest


def test_runner_counts_skip_separately(tmp_path):
    import test_phase1
    f = tmp_path / "test_sample.py"
    f.write_text(
        "import pytest\n"
        "def test_ok():\n    assert True\n"
        "def test_bad():\n    assert False\n"
        "@pytest.mark.skip(reason='no data')\ndef test_skipped():\n    assert True\n"
        "def test_skip_inside():\n    pytest.skip('missing model')\n",
        encoding="utf-8")
    counter = test_phase1._Counter()
    pytest.main([str(f), "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path)],
                plugins=[counter])
    assert (len(counter.passed), len(counter.failed), len(counter.skipped)) == (1, 1, 2)
    assert test_phase1.summarize(1, 1, 2) == "passed=1  failed=1  skipped=2"

