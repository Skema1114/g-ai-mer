"""Safety guard preventing execution while competitive online games/anti-cheats are active."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

DEFAULT_BLOCKED_PROCESSES: tuple[str, ...] = (
    "vgtray",
    "vgc.exe",
    "valorant",
    "cs2",
    "csgo",
    "easyanticheat",
    "beservice",
    "battleye",
    "faceit",
    "esea",
)


class SafetyViolationError(RuntimeError):
    """Raised when a forbidden online competitive game or kernel anti-cheat is active."""


def list_running_processes() -> list[str]:
    """Return active OS process names (lowercased) without external dependencies."""
    if sys.platform == "win32":
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        names: list[str] = []
        for row in csv.reader(io.StringIO(proc.stdout)):
            if row:
                names.append(row[0].strip().lower())
        return names

    names = []
    proc_root = Path("/proc")
    if proc_root.exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            comm = entry / "comm"
            try:
                names.append(comm.read_text(encoding="utf-8", errors="ignore").strip().lower())
            except OSError:
                continue
    return names


class SafetyGuard:
    """Checks running processes before launching live screen/input automation."""

    def __init__(
        self,
        blocked_keywords: tuple[str, ...] = DEFAULT_BLOCKED_PROCESSES,
        process_lister: Callable[[], list[str]] = list_running_processes,
    ) -> None:
        self.blocked_keywords = tuple(k.lower() for k in blocked_keywords)
        self._lister = process_lister

    def find_conflicts(self) -> list[str]:
        """Return matching active process names that conflict with safe offline experimentation."""
        procs = self._lister()
        conflicts: list[str] = []
        for proc_name in procs:
            low = proc_name.lower()
            if any(kw in low for kw in self.blocked_keywords):
                conflicts.append(proc_name)
        return sorted(set(conflicts))

    def assert_safe(self) -> None:
        """Raise SafetyViolationError if any online/competitive anti-cheat process is active."""
        conflicts = self.find_conflicts()
        if conflicts:
            raise SafetyViolationError(
                "Detected active online/anti-cheat processes: "
                + ", ".join(conflicts)
                + ". Close competitive online games before running gAImer."
            )
