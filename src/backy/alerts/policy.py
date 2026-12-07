"""Alert decision layer: turns a stream of window predictions into reminders.

Two alert kinds:

* ``move_break``          no meaningful movement (``active`` window) for ``still_limit_s``
* ``posture_correction``  the same lean class held for ``posture_limit_s`` with enough confidence

Personalisation (simple, explainable, stored per user):

* Every alert is followed for ``response_window_s``.  It counts as *responded* if the user
  moves (move_break) or returns to Upright (posture_correction) in that window.
* An ignored alert stretches that user's limit by 10 % and raises the escalation level
  (1 = gentle vibration, 2 = vibration + app notification, 3 = notification with a
  suggested exercise).  A responded alert shrinks the stretch back toward the base value
  and resets the escalation.  Limits are clipped to the ranges in ``AlertConfig``.
* Static bouts the user ends by themselves (no alert) are logged; their median is shown
  in the app as the user's natural break rhythm.

Rules first, learning later: once enough Backy usage logs exist, the same interface can
be driven by a learned response model (e.g. a contextual bandit over timing/escalation).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from backy.config import AlertConfig

KINDS = ("move_break", "posture_correction")
MESSAGES = {
    "move_break": "You have been still for {minutes:.0f} min. Stand up and move for a minute.",
    "posture_correction": "You have been leaning {posture} for {seconds:.0f} s. Sit back upright.",
}


@dataclass
class UserProfile:
    user_id: str = "demo"
    stretch: dict = field(default_factory=lambda: {k: 1.0 for k in KINDS})
    escalation: dict = field(default_factory=lambda: {k: 1 for k in KINDS})
    alerts_sent: dict = field(default_factory=lambda: {k: 0 for k in KINDS})
    alerts_responded: dict = field(default_factory=lambda: {k: 0 for k in KINDS})
    natural_breaks_s: list = field(default_factory=list)

    def response_rate(self, kind: str) -> float | None:
        n = self.alerts_sent[kind]
        return self.alerts_responded[kind] / n if n else None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "UserProfile":
        return cls(**d)


class AlertPolicy:
    def __init__(self, cfg: AlertConfig | None = None, profile: UserProfile | None = None):
        self.cfg = cfg or AlertConfig()
        self.profile = profile or UserProfile()
        self.static_since: float | None = None
        self.posture: str | None = None
        self.posture_since: float | None = None
        self.last_alert: dict = {k: -np.inf for k in KINDS}
        self.pending: dict = {}          # kind -> alert time, waiting for a response
        self.alerted_this_bout = False

    # ---- limits -------------------------------------------------------------------
    def limit(self, kind: str) -> float:
        base, rng = ((self.cfg.still_limit_s, self.cfg.still_limit_range_s) if kind == "move_break"
                     else (self.cfg.posture_limit_s, self.cfg.posture_limit_range_s))
        value = float(np.clip(base * self.profile.stretch[kind], *rng))
        return value / self.cfg.demo_time_scale

    def _scaled(self, seconds: float) -> float:
        return seconds / self.cfg.demo_time_scale

    # ---- response tracking --------------------------------------------------------
    def _resolve(self, kind: str, responded: bool) -> None:
        p = self.profile
        p.alerts_responded[kind] += int(responded)
        if responded:
            p.stretch[kind] = max(1.0, p.stretch[kind] * 0.95)
            p.escalation[kind] = 1
        else:
            p.stretch[kind] = p.stretch[kind] * 1.10
            p.escalation[kind] = min(3, p.escalation[kind] + 1)
        self.pending.pop(kind, None)

    # ---- main step ----------------------------------------------------------------
    def update(self, t: float, posture: str | None, confidence: float, movement: str) -> dict:
        cfg = self.cfg
        alert = None

        # movement / static bout
        if movement == "active":
            if "move_break" in self.pending:
                self._resolve("move_break", True)
            elif self.static_since is not None and not self.alerted_this_bout:
                self.profile.natural_breaks_s.append((t - self.static_since) * cfg.demo_time_scale)
            self.static_since = None
            self.alerted_this_bout = False
        elif self.static_since is None:
            self.static_since = t
        static_s = 0.0 if self.static_since is None else t - self.static_since

        # posture bout (low-confidence windows neither start nor break a bout)
        if posture is not None and confidence >= cfg.min_confidence:
            if posture == "Upright":
                if "posture_correction" in self.pending:
                    self._resolve("posture_correction", True)
                self.posture, self.posture_since = "Upright", None
            elif posture != self.posture:
                self.posture, self.posture_since = posture, t
        posture_s = 0.0 if self.posture_since is None else t - self.posture_since

        # expire unanswered alerts
        for kind, t_alert in list(self.pending.items()):
            if t - t_alert > self._scaled(cfg.response_window_s):
                self._resolve(kind, False)

        # decide
        cooldown = self._scaled(cfg.cooldown_s)
        if static_s >= self.limit("move_break") and t - self.last_alert["move_break"] >= cooldown:
            alert = self._fire("move_break", t, minutes=static_s * cfg.demo_time_scale / 60)
            self.alerted_this_bout = True
        elif (self.posture_since is not None and posture_s >= self.limit("posture_correction")
              and t - self.last_alert["posture_correction"] >= cooldown):
            alert = self._fire("posture_correction", t, posture=self.posture.lower(),
                               seconds=posture_s * cfg.demo_time_scale)

        return {
            "static_duration_s": round(static_s * cfg.demo_time_scale, 1),
            "posture_duration_s": round(posture_s * cfg.demo_time_scale, 1),
            "alert": alert,
        }

    def _fire(self, kind: str, t: float, **fmt) -> dict:
        self.last_alert[kind] = t
        self.pending[kind] = t
        self.profile.alerts_sent[kind] += 1
        return {"type": kind, "level": self.profile.escalation[kind],
                "message": MESSAGES[kind].format(**fmt),
                "limit_s": round(self.limit(kind) * self.cfg.demo_time_scale, 1)}
