"""Camera policy: turns per-player scores into cuts.

The greedy rule matches the RL Bellman backup exactly:
    switch to b  iff  W(b) - switch_cost > W(current)
plus broadcast rules the Q-values alone don't encode:
  * minimum dwell, so the camera never flickers;
  * kill follow-through: the player on camera who gets a kill keeps the camera for a beat,
    and if the player on camera dies, the camera goes to whoever killed them (trades included);
  * anti-stuck: the switch margin decays after `patience_s`, and after `max_hold_s` with no
    strong reason to stay the camera rotates - to the other team when it can;
  * round openings rotate faster and alternate sides until the first contact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DirectorConfig:
    switch_cost: float = 0.15
    min_dwell_s: float = 2.0
    # anti-"stuck": after `patience_s` on one player the switch margin shrinks linearly to 0
    # over `decay_s`; after `max_hold_s` with no strong reason to stay, cut to the next-best.
    patience_s: float = 12.0
    decay_s: float = 10.0
    max_hold_s: float = 25.0
    # optional exponential margin (margin_half_life_s > 0 replaces the flat + linear shape above):
    #   margin(hold) = floor + (start - floor) * 0.5 ** ((hold - min_dwell_s) / half_life)
    margin_half_life_s: float = 5.0   # chosen on Dust2 val (scratch sweep, 2026-11-22): fewer cuts + flicks
    margin_start: float = 0.30
    margin_floor: float = 0.05
    # kill follow-through
    follow_killer: bool = True
    follow_s: float = 3.0            # after a kill on camera, hold the killer at least this long
    follow_margin: float = 0.20      # ...unless someone else beats them by this much (soft lock)
    follow_delay_s: float = 0.5      # when the camera's player dies, stay on the death this long, then cut
    # round openings: until opening_s into the round (or the first kill), rotate every
    # opening_hold_s, alternating sides
    opening_s: float = 20.0
    opening_hold_s: float = 6.0


class Director:
    """Stateful, works on player keys so it is agnostic to slot ordering."""

    def __init__(self, cfg: DirectorConfig | None = None):
        self.cfg = cfg or DirectorConfig()
        self.reset()

    def reset(self):
        self.current: str | None = None
        self.since: float = -1e9
        self.round_t0: float | None = None
        self.first_kill = False
        self.lock_until = -1e9
        self.reason = ""
        self.pending: tuple[str | None, float] | None = None   # (killer or None, cut at t) after a death

    def observe_current(self, key: str | None, t: float):
        """Live: sync with whoever the game is actually spectating."""
        if key != self.current:
            self.current, self.since = key, t

    def margin(self, t: float) -> float:
        """How much better another player must score to take the camera right now."""
        c, hold = self.cfg, t - self.since
        if c.margin_half_life_s > 0:
            k = max(0.0, hold - c.min_dwell_s) / c.margin_half_life_s
            return c.margin_floor + (c.margin_start - c.margin_floor) * 0.5 ** k
        return c.switch_cost * min(1.0, max(0.0, 1.0 - (hold - c.patience_s) / max(c.decay_s, 1e-6)))

    def opening(self, t: float) -> bool:
        return (self.round_t0 is not None and not self.first_kill
                and t - self.round_t0 < self.cfg.opening_s)

    def _cut(self, key: str, t: float, why: str, lock_s: float = 0.0):
        self.current, self.since, self.reason = key, t, why
        self.lock_until = t + lock_s if lock_s else self.lock_until

    def step(self, t: float, keys: list[str], scores: np.ndarray, alive: np.ndarray,
             teams: np.ndarray | None = None, events=()) -> str | None:
        """events: (killer_key | None, victim_key) pairs that happened since the last step.
        teams: per-slot side (any two distinct values), used to alternate sides."""
        c = self.cfg
        if self.round_t0 is None:
            self.round_t0 = t
        valid = [i for i, k in enumerate(keys) if alive[i] and k]
        if not valid:
            return self.current

        # --- kill follow-through (overrides dwell and margins) ---
        for killer, victim in events:
            self.first_kill = True
            if not c.follow_killer or not killer or killer == victim or killer not in keys:
                continue
            ki = keys.index(killer)
            if not alive[ki]:
                continue
            if victim == self.current:
                self.pending = (killer, t + c.follow_delay_s)            # beat on the death, then the killer
            elif killer == self.current:
                self.lock_until = t + c.follow_s                       # our player got one: stay
                self.reason = "kill on camera"

        best = max(valid, key=lambda i: scores[i])
        cur = keys.index(self.current) if self.current in keys else None
        if cur is not None and not alive[cur]:
            # our player just died: hold the death for follow_delay_s (no jump cut), then cut
            if self.pending is None:
                self.pending = (None, t + c.follow_delay_s)
            killer, due = self.pending
            if t < due:
                return self.current
            self.pending = None
            if killer in keys and alive[keys.index(killer)]:
                self._cut(killer, t, "follow killer", c.follow_s)
            else:
                self._cut(keys[best], t, "camera player dead")
            return self.current
        self.pending = None
        if cur is None:
            self._cut(keys[best], t, "camera player dead" if cur is not None else "start")
            return self.current
        hold = t - self.since
        if t < self.lock_until:
            # the soft lock can be broken by a clearly better player, but never before min_dwell_s
            # (otherwise a follow-killer cut can be undone half a second later: a jump cut)
            if hold >= c.min_dwell_s and best != cur and scores[best] - c.follow_margin > scores[cur]:
                self._cut(keys[best], t, "better (over follow)")
            return self.current
        if hold < c.min_dwell_s:
            return self.current
        margin = self.margin(t)
        if best != cur and scores[best] - margin > scores[cur]:
            self._cut(keys[best], t, "better")
            return self.current
        max_hold = c.opening_hold_s if self.opening(t) else c.max_hold_s
        if hold >= max_hold and len(valid) > 1:
            # quiet stretch: unless the current player clearly stands out, show someone else -
            # preferably on the other team, so both sides get screen time
            others = [i for i in valid if i != cur]
            if teams is not None:
                other_side = [i for i in others if teams[i] != teams[cur]]
                others = other_side or others
            nxt = max(others, key=lambda i: scores[i])
            if scores[cur] - np.median(scores[valid]) < c.switch_cost:
                self._cut(keys[nxt], t, "opening rotation" if self.opening(t) else "rotation")
        return self.current
