"""Sparky entrypoint: 10 Hz brainstem loop + proprio + world + web window.

Run from the repository root: python3 -m sparkpet.main
The body runs locally and can be observed through its HTTP dashboard.
"""
from collections import deque
import os
import signal
import sys
import traceback
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sparkpet.agent import Agent                     # noqa: E402
from sparkpet.learning import MindBank               # noqa: E402
from sparkpet.monologue import Monologue             # noqa: E402
from sparkpet.proprio import Proprioception          # noqa: E402
from sparkpet.reflex import ReflexLayer              # noqa: E402
from sparkpet.senses import Senses                   # noqa: E402
from sparkpet.server import serve                    # noqa: E402
from sparkpet.state import SharedState               # noqa: E402
from sparkpet.world import TICK, World               # noqa: E402

HOST = os.environ.get("SPARKPET_HOST", "127.0.0.1")
PORT = int(os.environ.get("SPARKPET_PORT", "8080"))
LOG_EVERY = 120


def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"), exist_ok=True)
    st = SharedState()
    st.load()
    minds = MindBank()
    world = World(minds)
    senses = Senses(st, world, minds)
    proprio = Proprioception(st)
    reflex = ReflexLayer(st)
    mono = Monologue(st, dmn=os.environ.get("SPARKPET_DMN", "1") == "1")
    agent = Agent(st, world, minds, reflex, mono, senses)
    httpd = serve(st, world, minds, senses, proprio, host=HOST, port=PORT)

    stop = {"flag": False}

    def _sig(signum, frame):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    print(f"[sparky] v{__import__('sparkpet').__version__} alive  "
          f"http://{HOST}:{PORT}  mode={senses.status()['mode']}", flush=True)

    last_proprio = 0.0
    last_save = 0.0
    last_log = 0.0
    recent_failures = deque(maxlen=100)
    next_t = time.time()
    while not stop["flag"]:
        next_t += TICK
        now = time.time()
        if now < next_t:
            time.sleep(next_t - now)
        try:
            world.step(TICK)
            agent.tick(TICK)
            if now - last_proprio > 1.0:
                proprio.sample()
                last_proprio = now
            if now - last_save > 30.0:
                st.save()
                agent.cortex.save()
                last_save = now
            if now - last_log > LOG_EVERY:
                with st.lock:
                    print(f"[heartbeat] {time.strftime('%H:%M:%S')} state={st.brain_state} "
                          f"drives={ {k: round(v,2) for k,v in st.drives.items()} } "
                          f"pos=({st.pet['x']:.2f},{st.pet['y']:.2f})", flush=True)
                last_log = now
            recent_failures.append(0)
            st.stats["ticks_ok"] = st.stats.get("ticks_ok", 0) + 1
            st.stats["last_success"] = time.time()
        except Exception as e:
            recent_failures.append(1)
            errors = st.stats.get("tick_errors", 0) + 1
            st.stats["tick_errors"] = errors
            if errors == 1 or errors % 100 == 0:
                print(f"[tick-error] {errors}: {e!r}", flush=True)
                traceback.print_exc()
        # Alternating success and failure must also trip the existing guardian.
        if sum(recent_failures) < 10:
            st.stats["heartbeat_ts"] = st.stats.get("last_success", 0)

    st.save()
    agent.cortex.save()
    httpd.shutdown()
    print("[sparky] went to sleep cleanly", flush=True)


if __name__ == "__main__":
    main()
