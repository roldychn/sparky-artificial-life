"""L1 fast reflexes — super-light, always-on, CPU-cheap.

Deliberately model-free at embryo stage (a tiny logistic head replaces these
rules at Stage 2). Reflexes bypass deliberation: startle retreat, orient
toward a sudden event, flinch from scold. Rate-limited so the pet never
seizures in a startle loop.
"""
import time

STARTLE_COOLDOWN = 5.0
STARTLE_THRESHOLD = 0.72


class ReflexLayer:
    def __init__(self, state, clock=None):
        self.st = state
        # animals feel TIME, not wall clocks: the agent injects its simulated
        # clock so accelerated harnesses (bench) stay physiologically honest.
        self.clock = clock if clock is not None else time.time
        self.startle_until = 0.0
        self.startle_vector = (0.0, 0.0)

    def on_salient_event(self, kind, source_xy, surprise, valence):
        """Called by agent/senses with (kind, (x,y), surprise 0..1, valence -1..1)."""
        now = self.clock()
        with self.st.lock:
            if (kind in ("scold", "loud") and surprise > 0.5) or surprise > STARTLE_THRESHOLD:
                if now - self.st.stats["last_reflex_ts"] < STARTLE_COOLDOWN:
                    return False
                self.st.stats["last_reflex_ts"] = now
                self.st.stats["startle_count"] += 1
                self.startle_until = now + 1.6
                px, py = self.st.pet["x"], self.st.pet["y"]
                dx, dy = px - source_xy[0], py - source_xy[1]
                n = (dx * dx + dy * dy) ** 0.5 or 1.0
                self.startle_vector = (dx / n, dy / n)
                self.st.brain_state = "STARTLED"
                self.st.drives["vigilance"] = min(1.0, self.st.drives["vigilance"] + 0.35)
                self.st.pet["anim"] = "tremble"
                return True
            if surprise > 0.45 and valence >= 0:
                self.st.pet["anim"] = "orient"
                self.st.pet["facing"] = 1.0 if source_xy[0] >= self.st.pet["x"] else -1.0
        return False

    def tick(self, dt):
        """Apply startle displacement; return True while overridden."""
        now = self.clock()
        if now < self.startle_until:
            with self.st.lock:
                self.st.pet["x"] = max(0.03, min(0.97, self.st.pet["x"] + self.startle_vector[0] * 0.10 * dt * 10))
                self.st.pet["y"] = max(0.05, min(0.97, self.st.pet["y"] + self.startle_vector[1] * 0.10 * dt * 10))
                self.st.pet["anim"] = "tremble"
            return True
        return False
