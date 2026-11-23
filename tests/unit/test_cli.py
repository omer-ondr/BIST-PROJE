import subprocess
import sys


def test_cli_help():
    result = subprocess.run([sys.executable, "-m", "bist_harness.cli", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert "BIST" in result.stdout


def test_unknown_command_fails():
    result = subprocess.run([sys.executable, "-m", "bist_harness.cli", "trade"],
                            capture_output=True, text=True)
    assert result.returncode == 2


def test_data_pilot_help():
    result = subprocess.run([sys.executable, "-m", "bist_harness.cli", "data-pilot", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert "--config" in result.stdout
