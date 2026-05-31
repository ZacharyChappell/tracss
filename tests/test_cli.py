from __future__ import annotations

from tracss.cli import main


def test_cli_help_runs() -> None:
    assert main([]) == 0
