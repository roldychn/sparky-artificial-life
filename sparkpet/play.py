"""A small contact instrument and an experience-based model of its movements."""
from dataclasses import asdict, dataclass, field

CENTER = (0.64, 0.54)
SPACING = 0.024
EDGE = 4
MOVES = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass
class PlaySurface:
    # Coordinates of a wooden bead and a resonant ring on the same small tray.
    pieces: list = field(default_factory=lambda: [[1, 2], [2, 2]])

    def stroke(self, motor):
        """Slide a piece and emit a sensation on contact or entering shadow."""
        previous = offset(self.pieces)
        p = self.pieces[motor // len(MOVES)]
        for axis, delta in enumerate(MOVES[motor % len(MOVES)]):
            p[axis] = max(0, min(EDGE, p[axis] + delta))
        relative = offset(self.pieces)
        if relative != previous:
            if relative == [0, 0]:
                return "chime"
            # Low side lighting casts the bead's shadow onto the ring.
            if relative == [-1, 0]:
                return "shadow"
        return None

    def objects(self):
        for i, (x, y) in enumerate(self.pieces):
            yield {"id": ("bead", "ring")[i], "kind": "prop", "label": ("木珠", "铜环")[i],
                   "emoji": ("🟤", "⭕")[i], "x": CENTER[0] + (x-2)*SPACING,
                   "y": CENTER[1] + (y-2)*SPACING}


def offset(positions):
    a, b = positions
    return [a[0]-b[0], a[1]-b[1]]


@dataclass
class PlayMemory:
    # Each observed displacement includes both objects. Motor indices start
    # out interchangeable. A silent stroke at a wall is not a motor model.
    motions: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    strokes: int = 0
    sounds: int = 0
    planned: int = 0
    misses: dict = field(default_factory=dict)
    visits: dict = field(default_factory=dict)

    def pick_goal(self, rng):
        events = sorted(self.effects)
        if not events or rng.random() < 0.15:
            return None
        weights = [1 / (1 + self.visits.get(name, 0)) for name in events]
        return rng.choices(events, weights=weights, k=1)[0]

    def choose(self, positions, rng, event):
        motors = list(range(8))
        rng.shuffle(motors)
        if event not in self.effects or rng.random() < 0.12:
            return motors[0], None
        goal = self.effects[event]
        current = offset(positions)
        best = sum(abs(x-y) for x, y in zip(current, goal))
        chosen = None
        for motor in motors:
            delta = self.motions.get(str(motor))
            if delta is None:
                continue
            predicted = [max(0, min(EDGE, x+d))
                         for p, ds in zip(positions, delta) for x, d in zip(p, ds)]
            after = offset((predicted[:2], predicted[2:]))
            distance = sum(abs(x-y) for x, y in zip(after, goal))
            if distance < best:
                best, chosen = distance, motor
        if chosen is None:
            return motors[0], None
        return chosen, event

    def observe(self, motor, before, after, event, goal):
        self.strokes += 1
        if before != after:
            self.motions[str(motor)] = [[y-x for x, y in zip(a, b)] for a, b in zip(before, after)]
        if goal:
            self.planned += 1
        # Only entering a predicted configuration is an experiment: remaining
        # against a wall provides no new evidence about the sound.
        observed = offset(after)
        if offset(before) != observed:
            for name, predicted in list(self.effects.items()):
                if observed == predicted and event != name:
                    self.misses[name] = self.misses.get(name, 0) + 1
                    if self.misses[name] >= 3:
                        del self.effects[name]
                        del self.misses[name]
        if event:
            self.misses[event] = 0
            self.visits[event] = self.visits.get(event, 0) + 1
            self.sounds += int(event == "chime")
            self.effects[event] = offset(after)

    def snapshot(self):
        return asdict(self)
