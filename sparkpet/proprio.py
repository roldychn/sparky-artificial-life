"""Hardware proprioception: the Spark's own body as the pet's body.

Reads thermal zones, loadavg, /proc/stat CPU delta and GPU temp via a cached
nvidia-smi poll (every 5 s, subprocess kept cheap). No sudo, read-only.
Falls back to neutral values on any failure — the pet never dies from a
missing sensor.
"""
import subprocess
import threading
import time


class Proprioception:
    def __init__(self, state):
        self.st = state
        self._last_cpu = None       # (idle, total)
        self._gpu_cache = (40.0, 0.0)  # (temp, ts)
        self._last_activity_ts = time.time()

    def touch(self):
        """Called on any owner interaction so 'idle time' means true solitude."""
        self._last_activity_ts = time.time()

    def sample(self):
        now = time.time()
        temps = self._thermal_temps()
        gpu_t = self._gpu_temp(now)
        load = self._loadavg_1m()
        cpu_pct = self._cpu_pct()
        with self.st.lock:
            p = self.st.proprio
            p["gpu_temp_c"] = round(gpu_t, 1)
            p["body_temp_c"] = round(36.6 + max(0.0, gpu_t - 38.0) * 0.05
                                     + max(0.0, (sum(temps) / len(temps) - 40.0) if temps else 0.0) * 0.03, 1)
            # hardware load is SYMPATHETIC arousal on top of the brain's own
            # rhythm (EMA fusion), never a replacement — the heart beats in
            # the cortex, the body only excites it.
            base = p.get("heart_rate", 110.0)
            p["heart_rate"] = round(base * 0.8
                                    + (105.0 + load * 55.0 + cpu_pct * 0.6) * 0.2, 0)
            p["cpu_load"] = round(load, 2)
            p["idle_s"] = round(now - self._last_activity_ts, 0)

    # ------------------------------------------------------------- sensors
    def _thermal_temps(self):
        out = []
        try:
            import glob
            for zp in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
                try:
                    with open(zp) as f:
                        out.append(int(f.read().strip()) / 1000.0)
                except Exception:
                    pass
        except Exception:
            pass
        return out

    def _gpu_temp(self, now):
        temp, ts = self._gpu_cache
        if now - ts > 5.0:
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3)
                temp = float(r.stdout.strip().splitlines()[0])
            except Exception:
                pass
            self._gpu_cache = (temp, now)
        return temp

    def _loadavg_1m(self):
        try:
            return float(open("/proc/loadavg").read().split()[0])
        except Exception:
            return 0.0

    def _cpu_pct(self):
        try:
            with open("/proc/stat") as f:
                parts = f.readline().split()[1:]
            vals = [int(v) for v in parts]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            if self._last_cpu is None:
                self._last_cpu = (idle, total)
                return 0.0
            di, dt = idle - self._last_cpu[0], total - self._last_cpu[1]
            self._last_cpu = (idle, total)
            return 0.0 if dt <= 0 else (1.0 - di / dt) * 100.0
        except Exception:
            return 0.0
