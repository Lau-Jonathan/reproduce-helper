"""Test the CLI skeleton."""

from click.testing import CliRunner
from reproduce_helper.cli import main


def test_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_help():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "scan" in result.output
    assert "generate" in result.output
    assert "diagnose" in result.output
    assert "export" in result.output
    assert "report-env" in result.output


def test_scan_stub():
    runner = CliRunner()
    result = runner.invoke(main, ["scan", "."])
    assert result.exit_code == 0
    assert "Scanning" in result.output


def test_generate_help():
    runner = CliRunner()
    result = runner.invoke(main, ["generate", "--help"])
    assert result.exit_code == 0
    assert "--format" in result.output


def test_diagnose_help():
    runner = CliRunner()
    result = runner.invoke(main, ["diagnose", "--help"])
    assert result.exit_code == 0
    assert "--llm" in result.output
