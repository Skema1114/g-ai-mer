"""CLI smoke tests using Click CliRunner."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from gaimer.cli import main


def test_cli_doctor_and_calibrate_sim(tmp_path: Path) -> None:
    runner = CliRunner()

    res_doc = runner.invoke(main, ["doctor", "--config", "configs/sim_dev.yaml"])
    assert res_doc.exit_code == 0
    assert "gAImer Environment Doctor" in res_doc.output

    out_png = tmp_path / "overlay.png"
    res_cal = runner.invoke(
        main,
        ["calibrate", "--profile", "sim_fighter", "--out", str(out_png)],
    )
    assert res_cal.exit_code == 0
    assert out_png.exists()
