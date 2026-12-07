"""Alert decisions: turn the stream of window results into reminders.

Two kinds of alert:
  move_break           no "active" window for still_limit_s (sitting still too long)
  posture_correction   leaning (any label except Upright) for posture_limit_s

Personalisation (simple and explainable, saved per user in UserProfile):
  * After an alert we wait response_window_s. The user "responded" if they move
    (move_break) or come back to Upright (posture_correction).
  * Ignored alert: that time limit gets 10 % longer and the alert gets stronger
    (level 1 = vibration, 2 = + phone notification, 3 = + suggested exercise).
    For a posture alert the user's lean threshold also goes up by threshold_step_deg:
    maybe this person's normal posture simply leans a bit more.
  * Responded alert: the time limit moves back toward its base value, the level goes
    back to 1, and the extra threshold goes down by half a step.
  * Still periods the user ends by themselves (no alert) are saved as "natural breaks",
    so the app can show the user their own rhythm.
All changes stay inside the ranges in AlertConfig.
"""
import numpy as np

from backy.config import AlertConfig

KINDS = ("move_break", "posture_correction")
MESSAGES = {
    "move_break": "You have been still for {minutes:.0f} min. Stand up and move for a minute.",
    "posture_correction": "You have been leaning {direction} for {seconds:.0f} s. Sit back upright.",
}


class UserProfile:
    """What we remember about one user."""

    def __init__(self, user_id="demo", lean_threshold_deg=10.0):
        self.user_id = user_id
        self.lean_threshold_deg = lean_threshold_deg   # chosen in the app (true-angle degrees)
        self.threshold_extra_deg = 0.0                 # learned from ignored posture alerts
        self.stretch = {"move_break": 1.0, "posture_correction": 1.0}   # time limit multiplier
        self.escalation = {"move_break": 1, "posture_correction": 1}    # alert level 1-3
        self.alerts_sent = {"move_break": 0, "posture_correction": 0}
        self.alerts_responded = {"move_break": 0, "posture_correction": 0}
        self.natural_breaks_s = []

    def to_dict(self):
        return {
            "user_id": self.user_id,
            "lean_threshold_deg": self.lean_threshold_deg,
            "threshold_extra_deg": self.threshold_extra_deg,
            "stretch": dict(self.stretch),
            "escalation": dict(self.escalation),
            "alerts_sent": dict(self.alerts_sent),
            "alerts_responded": dict(self.alerts_responded),
            "natural_breaks_s": list(self.natural_breaks_s),
        }


class AlertPolicy:
    def __init__(self, cfg=None, profile=None):
        self.cfg = cfg or AlertConfig()
        self.profile = profile or UserProfile()
        self.still_since = None          # start time of the current still period
        self.lean_since = None           # start time of the current leaning period
        self.lean_label = None
        self.last_alert = {"move_break": -np.inf, "posture_correction": -np.inf}
        self.waiting = {}                # kind -> time of an alert still waiting for a response
        self.alerted_this_still = False

    # ---- personal limits ------------------------------------------------------------
    def lean_threshold(self):
        """The user's current lean threshold in degrees (their choice + what was learned)."""
        low, high = self.cfg.lean_threshold_range_deg
        return float(np.clip(self.profile.lean_threshold_deg + self.profile.threshold_extra_deg, low, high))

    def limit(self, kind):
        """Seconds before an alert of this kind (divided by demo_time_scale for demos)."""
        if kind == "move_break":
            base, (low, high) = self.cfg.still_limit_s, self.cfg.still_limit_range_s
        else:
            base, (low, high) = self.cfg.posture_limit_s, self.cfg.posture_limit_range_s
        value = float(np.clip(base * self.profile.stretch[kind], low, high))
        return value / self.cfg.demo_time_scale

    def scaled(self, seconds):
        return seconds / self.cfg.demo_time_scale

    # ---- response tracking ------------------------------------------------------------
    def resolve(self, kind, responded):
        p = self.profile
        if responded:
            p.alerts_responded[kind] += 1
            p.stretch[kind] = max(1.0, p.stretch[kind] * 0.95)
            p.escalation[kind] = 1
            if kind == "posture_correction":
                p.threshold_extra_deg = max(0.0, p.threshold_extra_deg - self.cfg.threshold_step_deg / 2)
        else:
            p.stretch[kind] = p.stretch[kind] * 1.10
            p.escalation[kind] = min(3, p.escalation[kind] + 1)
            if kind == "posture_correction":
                p.threshold_extra_deg = p.threshold_extra_deg + self.cfg.threshold_step_deg
        del self.waiting[kind]

    # ---- one window ---------------------------------------------------------------------
    def update(self, t, label, confidence, movement):
        """t in seconds, label = posture label of the window, movement = still / micro / active."""
        cfg = self.cfg

        # still period
        if movement == "active":
            if "move_break" in self.waiting:
                self.resolve("move_break", True)
            elif self.still_since is not None and not self.alerted_this_still:
                self.profile.natural_breaks_s.append((t - self.still_since) * cfg.demo_time_scale)
            self.still_since = None
            self.alerted_this_still = False
        elif self.still_since is None:
            self.still_since = t
        still_s = 0.0 if self.still_since is None else t - self.still_since

        # leaning period (windows too close to the threshold neither start nor stop it)
        if label is not None and confidence >= cfg.min_confidence:
            if label == "Upright":
                if "posture_correction" in self.waiting:
                    self.resolve("posture_correction", True)
                self.lean_since = None
            elif self.lean_since is None:
                self.lean_since = t
            if label != "Upright":
                self.lean_label = label
        lean_s = 0.0 if self.lean_since is None else t - self.lean_since

        # alerts nobody answered in time count as ignored
        for kind, t_alert in list(self.waiting.items()):
            if t - t_alert > self.scaled(cfg.response_window_s):
                self.resolve(kind, False)

        # decide
        alert = None
        cooldown = self.scaled(cfg.cooldown_s)
        if still_s >= self.limit("move_break") and t - self.last_alert["move_break"] >= cooldown:
            alert = self.fire("move_break", t, minutes=still_s * cfg.demo_time_scale / 60)
            self.alerted_this_still = True
        elif (self.lean_since is not None and lean_s >= self.limit("posture_correction")
              and t - self.last_alert["posture_correction"] >= cooldown):
            alert = self.fire("posture_correction", t, direction=self.lean_label.lower(),
                              seconds=lean_s * cfg.demo_time_scale)

        return {
            "static_duration_s": round(still_s * cfg.demo_time_scale, 1),
            "posture_duration_s": round(lean_s * cfg.demo_time_scale, 1),
            "alert": alert,
        }

    def fire(self, kind, t, **message_values):
        self.last_alert[kind] = t
        self.waiting[kind] = t
        self.profile.alerts_sent[kind] += 1
        return {"type": kind, "level": self.profile.escalation[kind],
                "message": MESSAGES[kind].format(**message_values),
                "limit_s": round(self.limit(kind) * self.cfg.demo_time_scale, 1)}
