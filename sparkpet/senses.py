"""Digital sensory event queue with peripheral discovery.

Device flags report availability. Camera and microphone event extraction
is a contribution opportunity.
"""
import glob
import os
import random
import time


class Senses:
    def __init__(self, state, world, minds):
        self.st = state
        self.w = world
        self.minds = minds
        self._queue = []
        self._last_probe = 0.0
        self.has_camera = False
        self.has_mic = False
        self.mode = "digital_ecosphere"
        self._probe()

    def _probe(self, force=False):
        now = time.time()
        if not force and now - self._last_probe < 60:
            return
        self._last_probe = now
        cams = glob.glob("/dev/video*")
        mics = os.path.isdir("/proc/asound") and any(
            "capture" in line.lower() or "Mic" in line
            for line in open("/proc/asound/cards") if line.strip()) if os.path.exists("/proc/asound/cards") else False
        cv2 = None
        if cams:
            try:
                import cv2  # noqa: F401
            except Exception:
                cv2 = None
        self.has_camera = bool(cams) and cv2 is not None
        self.has_mic = bool(mics)
        self.mode = ("real+digital" if (self.has_camera or self.has_mic)
                     else "digital_ecosphere")

    # public: the agent drains salient events each tick
    def poll_events(self):
        self._probe()
        evs, self._queue = self._queue, []
        return evs

    def inject(self, kind, xy, surprise, valence):
        """Used by real-sensor backends (and PetBench) to feed events."""
        self._queue.append({"kind": kind, "xy": xy, "surprise": surprise, "valence": valence})

    def status(self):
        return {"mode": self.mode, "camera": self.has_camera, "mic": self.has_mic}
