"""Per-object predictive model → learning progress, NOT raw prediction error.

This is the anti 'Noisy TV' mechanism: an object is attractive while the pet
is still LEARNING from it (error decreasing), not while it is merely noisy.
Each object streams discrete symbols from a generator; the pet keeps a
frequency predictor per object and tracks EMA error + learning progress
(old_error - new_error).
"""
import random


class ObjectMind:
    """Predictor + learning-progress tracker for one world object."""

    def __init__(self, oid, kind, n_symbols=8, symbols=None):
        self.oid = oid
        self.kind = kind
        self.n = n_symbols
        self.counts = [0.0] * n_symbols
        self.error_ema = 1.0
        self.prev_error = 1.0
        self.progress_ema = 0.0     # d(error)/dt proxy, positive = learning
        self.observations = 0
        self.symbols = symbols      # deterministic pattern vs random
        self._t = 0
        self.boredom = 0.0          # rises when observed with zero progress
        self.valence = 0.1          # learned affect toward this object

    def step_signal(self):
        """Next symbol emitted by the object right now."""
        self._t += 1
        if self.kind == "tv":
            return random.randrange(self.n)                       # pure noise
        if self.kind == "bug":
            # semi-regular wiggle pattern + jitter: learnable, then mastered
            base = (self._t // 3) % 4
            return base if random.random() < 0.8 else random.randrange(self.n)
        if self.kind == "toy":
            # novelty that decays toward a fixed repertoire
            if self.observations < 25 and random.random() < 0.6:
                return random.randrange(self.n)
            return self._t % 3
        return 0                                                    # bowl/bed/door: constant

    def observe(self, sym):
        self.observations += 1
        prev_err = self.error_ema
        self.counts[sym % self.n] += 1.0
        tot = sum(self.counts) + self.n  # laplace
        best = max(self.counts) + 1.0
        inst_err = 1.0 - best / tot
        self.error_ema = 0.9 * self.error_ema + 0.1 * inst_err
        dp = max(-0.05, min(0.05, prev_err - inst_err))
        self.progress_ema = 0.97 * self.progress_ema + 0.03 * dp
        if dp <= 0.002:
            self.boredom = min(1.0, self.boredom + 0.02)
        else:
            self.boredom = max(0.0, self.boredom - 0.05)

    @property
    def surprise(self):
        """Instantaneous-ness of what happened: used by L1 reflex, not choice."""
        return self.error_ema

    @property
    def appeal(self):
        """Approach attractiveness = learning progress + novelty, minus boredom."""
        novelty = max(0.0, 1.0 - self.observations / 40.0)
        lp = max(0.0, min(1.0, self.progress_ema * 12.0))
        return max(0.0, 0.75 * lp + 0.45 * novelty) * (1.0 - self.boredom) + 0.12 * self.valence


class MindBank:
    def __init__(self):
        self.minds = {}

    def get(self, oid, kind):
        if oid not in self.minds:
            self.minds[oid] = ObjectMind(oid, kind)
        return self.minds[oid]

    def drop(self, oid):
        self.minds.pop(oid, None)

    def export(self):
        return {oid: {"kind": m.kind, "error": round(m.error_ema, 3),
                      "progress": round(m.progress_ema, 4),
                      "appeal": round(m.appeal, 3), "boredom": round(m.boredom, 2),
                      "obs": m.observations, "valence": round(m.valence, 2)}
                for oid, m in self.minds.items()}
