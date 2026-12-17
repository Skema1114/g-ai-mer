"""Real-time opponent pattern profiling and per-move combat telemetry for gAImer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gaimer.env.reward import OFFENSIVE_ACTIONS
from gaimer.input.actions import FightAction


@dataclass
class MoveStats:
    attempts: int = 0
    hits: int = 0
    total_dmg_dealt: float = 0.0
    total_dmg_taken: float = 0.0
    ema_score: float = 0.0


@dataclass
class OpponentTracker:
    """Learns opponent blocking habits, pressure, and best/worst counters online."""

    num_actions: int
    ema_alpha: float = 0.30
    _stats: dict[int, MoveStats] = field(default_factory=dict)
    _total_attacks: int = 0
    _total_hits: int = 0
    _total_blocks_defended: int = 0
    _recent_taken: list[float] = field(default_factory=list)
    _recent_dealt: list[float] = field(default_factory=list)

    def record(self, action: int, dmg_dealt: float, dmg_taken: float) -> None:
        """Update per-move and opponent tendency statistics from one combat step."""
        act_enum = FightAction(action)
        # Defensive/passive moves cannot deal real damage; ignore HUD particle glitches
        effective_dealt = dmg_dealt if act_enum in OFFENSIVE_ACTIONS else 0.0
        st = self._stats.setdefault(action, MoveStats())
        st.attempts += 1
        st.total_dmg_dealt += effective_dealt
        st.total_dmg_taken += dmg_taken

        net = (effective_dealt * 2.0) - (dmg_taken * 1.5)
        st.ema_score = (1.0 - self.ema_alpha) * st.ema_score + self.ema_alpha * net

        if act_enum in OFFENSIVE_ACTIONS:
            self._total_attacks += 1
            if effective_dealt > 0.005:
                self._total_hits += 1
                st.hits += 1
        elif dmg_taken == 0.0 and act_enum in {FightAction.BLOCK_HIGH, FightAction.BLOCK_LOW}:
            self._total_blocks_defended += 1

        self._recent_dealt.append(effective_dealt)
        self._recent_taken.append(dmg_taken)
        if len(self._recent_dealt) > 40:
            self._recent_dealt.pop(0)
            self._recent_taken.pop(0)

    def ema_vector(self) -> np.ndarray:
        """Return array of shape `(num_actions,)` with per-action EMA performance scores."""
        vec = np.zeros(self.num_actions, dtype=np.float32)
        for idx, st in self._stats.items():
            if 0 <= idx < self.num_actions:
                vec[idx] = st.ema_score
        return vec

    @property
    def hit_rate(self) -> float:
        return (self._total_hits / self._total_attacks) if self._total_attacks > 0 else 0.0

    @property
    def opp_block_rate(self) -> float:
        return 1.0 - self.hit_rate if self._total_attacks > 0 else 0.0

    def classify_opponent(self) -> str:
        """Return a concise Portuguese diagnosis of opponent behavior and counter-plan."""
        if self._total_attacks < 6:
            return "Coletando dados do oponente..."
        recent_taken = sum(self._recent_taken)
        recent_dealt = sum(self._recent_dealt)
        if self.opp_block_rate >= 0.72 and recent_taken >= 0.20:
            return "CPU fecha guarda e contra-ataca pesado -> usar LOW_MIXUP, COMBO_112 (7f), OVERHEAD_STRIKE e BLOCK_LOW/HIGH adaptativo"
        if self.opp_block_rate >= 0.72:
            return "CPU bloqueando muito -> quebrar guarda com LOW_MIXUP, OVERHEAD_STRIKE e COMBO_112"
        if recent_taken > recent_dealt + 0.15:
            return "CPU pressionando com combos -> priorizar BLOCK_HIGH, ROLL_ESCAPE e COMBO_112 (7f)"
        if self.hit_rate >= 0.35:
            return "Oponente abrindo brechas -> manter pressão com strings e SPEAR_AMP_COMBO"
        return "Troca equilibrada -> alternar mixups baixo/overhead e punir de perto"

    def top_moves(self, limit: int = 3) -> list[tuple[str, float, int, int]]:
        """Return `[(name, ema_score, hits, attempts), ...]` sorted best-first."""
        ranked = [
            (FightAction(idx).name, st.ema_score, st.hits, st.attempts)
            for idx, st in self._stats.items()
            if st.attempts >= 2 and st.ema_score > 0.005
        ]
        ranked.sort(key=lambda item: (-item[1], -item[2]))
        return ranked[:limit]

    def punished_moves(self, limit: int = 3) -> list[tuple[str, float, float, int]]:
        """Return `[(name, ema_score, total_dmg_taken, attempts), ...]` sorted worst-first."""
        ranked = [
            (FightAction(idx).name, st.ema_score, st.total_dmg_taken, st.attempts)
            for idx, st in self._stats.items()
            if idx not in {int(FightAction.BLOCK_HIGH), int(FightAction.BLOCK_LOW)}
            and st.attempts >= 2
            and st.ema_score < -0.02
        ]
        ranked.sort(key=lambda item: item[1])
        return ranked[:limit]

    def format_study_report(self, rounds_summary: list[str] | None = None) -> str:
        """Render a complete post-session study report for terminal pasting."""
        best = ", ".join(
            f"{n} ({h}/{a} hits, {st.total_dmg_dealt * 100:.0f}% dmg, ema={s:+.2f})"
            for n, s, h, a in self.top_moves(5)
            for st in [self._stats[int(FightAction[n])]]
        ) or "nenhum ainda"
        worst = ", ".join(
            f"{n} (-{t * 100:.0f}% sofrido em {a}x)"
            for n, _, t, a in self.punished_moves(5)
        ) or "nenhum"
        summary_line = (
            f"Ataques={self._total_attacks} | Acertos={self._total_hits} ({self.hit_rate:.0%}) | "
            f"Bloqueio CPU={self.opp_block_rate:.0%}"
        )
        lines = [
            "================ [RESUMO DA SESSAO PARA ESTUDO] ================",
            summary_line,
            f"Diagnostico: {self.classify_opponent()}",
            f"Melhores golpes: {best}",
            f"Mais punidos:    {worst}",
        ]
        if rounds_summary:
            lines.append("Rounds:")
            lines.extend(f"  - {line}" for line in rounds_summary[-10:])
        lines.append("================================================================")
        return "\n".join(lines)

    def coach_summary(self) -> str:
        """Compact summary string passed to Ollama Tactical Coach."""
        best = ", ".join(f"{n}:{s:+.2f}" for n, s, _, _ in self.top_moves(3)) or "none"
        worst = ", ".join(f"{n}:{s:+.2f}" for n, s, _, _ in self.punished_moves(2)) or "none"
        return (
            f"OppBlockRate={self.opp_block_rate:.0%}, HitRate={self.hit_rate:.0%}, "
            f"BestCounters=[{best}], PunishedMoves=[{worst}]"
        )

    def save_report(self, path: str | Path) -> None:
        """Persist human-readable opponent study JSON for post-match inspection."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_attacks": self._total_attacks,
            "total_hits": self._total_hits,
            "hit_rate": round(self.hit_rate, 3),
            "opp_block_rate": round(self.opp_block_rate, 3),
            "diagnosis": self.classify_opponent(),
            "top_moves": [
                {"action": n, "ema": round(s, 4), "hits": h, "attempts": a}
                for n, s, h, a in self.top_moves(5)
            ],
            "punished_moves": [
                {"action": n, "ema": round(s, 4), "dmg_taken": round(t, 3), "attempts": a}
                for n, s, t, a in self.punished_moves(5)
            ],
            "moves": {
                FightAction(idx).name: {
                    "attempts": st.attempts,
                    "hits": st.hits,
                    "dmg_dealt": round(st.total_dmg_dealt, 3),
                    "dmg_taken": round(st.total_dmg_taken, 3),
                    "ema_score": round(st.ema_score, 4),
                }
                for idx, st in sorted(self._stats.items())
            },
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
