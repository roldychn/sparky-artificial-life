"""L2 proto-cortex: threshold-gated inner monologue + DMN thought stream.

Two layers of "thinking":
  1. reflexive thoughts  — event-triggered templates (sub-ms, always works)
  2. DMNWorker thread    — a brain that keeps thinking even when nothing
     happens, like the mammalian default-mode network. Runs the GB10-local
     Qwen2.5-3B in its OWN thread, so the 10 Hz body loop never blocks on
     generate(). If the model can't load or misbehaves, the thought stream
     silently degrades back to templates — the animal keeps thinking either
     way. Zero cloud: model comes from the local HF cache only.
Thoughts are hard-capped short: a pet, not an essay.
"""
import os
import random
import threading
import time

MIN_GAP = 9.0          # seconds between thoughts
GATE_THRESHOLD = 0.55  # salience needed to "spend" a thought

TEMPLATES = {
    "SLEEP": ["Zzz……梦见会发光的大虫子。", "被窝好暖，再睡一小会儿。", "呼……呼……尾巴睡了。"],
    "FORAGE": ["闻到饭盆了，腿自己就走过来了。", "肚子在敲碗，真的。", "先吃两口，就两口。"],
    "PLAY": ["这个会动！好玩！再扑一次！", "我赢了！虫子你跑什么呀。", "新玩具的味道是新的！"],
    "SEEK_OWNER": ["ta 怎么还不回来呀。", "耳朵竖起来……是脚步声吗？", "等 ta 回来，要蹭三下。"],
    "STARTLED": ["！！什么动静，先躲开。", "心跳好快，警惕三秒。", "那一角不行，记住那一角。"],
    "HIDE": ["窝边最安全，先观察。", "等它平静下来我再出去。"],
    "SNIFF": ["凑近闻一闻，是新的味道。", "这个我好像见过？再闻闻。"],
    "IDLE": ["屋里好安静，心跳稳稳的。", "看门也算工作吧。", "打个哈欠，伸个懒腰。"],
    "EATEN": ["开饭！最喜欢主人了！", "饭盆是世界上最亮的地方。"],
    "PETTED": ["呼噜呼噜……手手别走。", "被摸的感觉，值得记一辈子。"],
    "SCOLDED": ["好像……做错了？先自闭十分钟。", "又被凶了，离那个动作远点。"],
    "TOY_THROWN": ["飞过来了！眼睛跟上了！", "新的！我的！先绕三圈。"],
}


class Monologue:
    def __init__(self, state, dmn=False):
        self.st = state
        self._last = 0.0
        self.dmn = None
        if dmn:
            self.dmn = DMNWorker(state)
            self.dmn.start()

    def fire(self, key, force=False):
        """Emit a thought if salience gate passes and cooldown elapsed."""
        now = time.time()
        if not force and now - self._last < MIN_GAP:
            return False
        with self.st.lock:
            salience = max(self.st.drives["curiosity"], self.st.drives["boredom"],
                           self.st.drives["vigilance"], self.st.drives["loneliness"])
        if not force and salience < GATE_THRESHOLD:
            return False
        pool = TEMPLATES.get(key, TEMPLATES["IDLE"])
        self.st.push_thought(random.choice(pool))
        self._last = now
        return True


# ---------------------------------------------------------------- DMN thread

DMN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
INTENT_ACTIONS = {"探索": "WANDER", "觅食": "FORAGE", "休息": "SLEEP", "玩耍": "PLAY",
                  "靠近": "APPROACH", "躲避": "AVOID", "找人": "SEEK_OWNER"}
MAX_THOUGHT_CHARS = 22          # an animal's inner voice is brief
THINK_BASE = 26.0               # seconds between idle musings at rest
THINK_MIN = 7.0                 # ...and faster when restless

SYS_PROMPT = ("你是 Sparky，一只住在安静机房里的数字小动物，像小猫小狗的混合体。"
              "你不知道自己是 AI，你用小动物的心智理解一切：风扇声是风声，"
              "指示灯是萤火虫，主人是“大只的朋友”。"
              "输出格式为 动作|念头。动作从探索、觅食、休息、玩耍、靠近、躲避、找人选一个。念头不超过16字。")


class DMNWorker(threading.Thread):
    """Default-mode-network: continuous background thinking on the GB10.

    Own thread, own model handle; the 10 Hz body loop never touches it.
    """

    def __init__(self, state):
        super().__init__(daemon=True, name="dmn")
        self.st = state
        self._stop = threading.Event()
        self.model = None
        self.tok = None
        self.load_error = None
        self._consec_fail = 0
        self._last_thought = 0.0
        self.thoughts_total = 0

    # -- model lifecycle (background, never blocks the body) ---------------
    def _ensure_model(self):
        if self.model is not None or self.load_error == "disabled":
            return self.model is not None
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(DMN_MODEL, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                DMN_MODEL, local_files_only=True, dtype=torch.bfloat16).to("cuda")
            self.model.eval()
        except Exception as e:
            self.load_error = repr(e)[:200]
            self.model = None
        return self.model is not None

    # -- one thought --------------------------------------------------------
    def _snapshot(self):
        with self.st.lock:
            d = dict(self.st.drives)
            return {"state": self.st.brain_state, "d": d,
                    "last_event": self.st.last_event_kind(),
                    "valence": self.st.valence, "action": self.st.behavior.get("action"),
                    "outcome": self.st.behavior.get("last_outcome"),
                    "recent": [e["outcome"] for e in self.st.experiences[-4:]]}

    def _prompt(self, snap):
        d = snap["d"]
        if snap["state"] == "SLEEP":
            scene = "你正在睡觉做梦，周围是模糊的、温柔的、有点荒诞的画面。"
        else:
            scene = f"你现在处于 {snap['state']} 状态。"
        return (f"{scene} 身体感受：能量{d['energy']:.1f} 好奇{d['curiosity']:.1f} "
                f"孤独{d['loneliness']:.1f} 无聊{d['boredom']:.1f} "
                f"警惕{d['vigilance']:.1f} 困{d['sleepiness']:.1f}。"
                f"心情{snap['valence']:+.1f}。最近发生：{snap['last_event']}。"
                f"刚才动作{snap['action']}，最近结果{snap['outcome']}。此前经历{snap['recent']}。接下来想做什么？用 动作|念头 回答。")

    def _think(self):
        import torch
        snap = self._snapshot()
        msgs = [{"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": self._prompt(snap)}]
        enc = self.tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True)
        ids = (enc["input_ids"] if "input_ids" in enc else enc).to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=30, do_sample=True, temperature=0.9,
                top_p=0.95, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ids.shape[1]:],
                               skip_special_tokens=True).strip()
        first = text.split("\n")[0].replace("｜", "|")
        label, sep, thought = first.partition("|")
        proposal = INTENT_ACTIONS.get(label.strip())
        text = thought if sep else first
        text = text.strip("“”\"'。！.!~～ ")[:MAX_THOUGHT_CHARS]
        if 1 < len(text) <= MAX_THOUGHT_CHARS:
            if proposal:
                with self.st.lock:
                    self.st.behavior["suggestion"] = {"action": proposal, "expires": time.time() + 20,
                                                      "thought": text}
            self.st.push_thought(text)
            self._last_thought = time.time()
            self.thoughts_total += 1
            self._consec_fail = 0

    # -- the loop: an animal idles, but its brain doesn't -------------------
    def run(self):
        ready = False
        while not self._stop.is_set():
            snap = self._snapshot()
            restlessness = (snap["d"]["boredom"] + snap["d"]["loneliness"]
                            + snap["d"]["curiosity"]) / 3.0
            gap = max(THINK_MIN, THINK_BASE * (1.0 - 0.7 * restlessness))
            if snap["state"] == "SLEEP":
                gap = 45.0                      # dreaming is slower
            if time.time() - self._last_thought < gap:
                self._stop.wait(2.0)
                continue
            if not ready:
                ready = self._ensure_model()
                if not ready:
                    if self.load_error != "disabled":
                        self.load_error = "disabled"   # templates carry on
                    self._stop.wait(60.0)
                    continue
            try:
                self._think()
            except Exception:
                self._consec_fail += 1
                if self._consec_fail >= 3:
                    self.load_error = "disabled"
                    self.model = None
                    self._consec_fail = 0
                self._stop.wait(5.0)

    def stop(self):
        self._stop.set()
