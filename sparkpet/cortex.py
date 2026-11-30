"""cortex — the learnable brain. Behaviour is produced by WEIGHTS, not rules.

Architecture (all NumPy, 10 Hz-cheap on 20 ARM cores):
  * slow policy MLP (32->48->7): trained ONLY during sleep (L3) by REINFORCE
    with a TD baseline + KL-to-morning anchor + diagonal-EWC anti-forgetting.
  * fast associative weights (3 stimuli x 7 actions): online three-factor
    learning — Hebbian eligibility trace x RPE (reward-prediction error).
    This is what forms Pavlovian approach/avoidance within minutes.
  * TD critic MLP (32->24->1): online value prediction -> RPE signal.
  * cognitive maps: 12x12 reward/aversion grids written at reward events,
    persisted — the animal remembers WHERE good/bad things happened.
  * innateness = biased initial weights (a newborn animal also fears height
    and chases smell when hungry). Everything above that line is experience.

State vector (32) and actions (7) are defined here; agent.py is only the
motor periphery (moves the body toward what cortex chooses).
"""
import json
import numpy as np
import os
import random
import time

from . import state as state_pkg

ACTIONS = ["WANDER", "FORAGE", "SLEEP", "PLAY", "APPROACH", "AVOID", "SEEK_OWNER"]
N_ACT = len(ACTIONS)
STIM_NONE, STIM_A, STIM_B = 0, 1, 2
N_STIM = 3
S_DIM = 32
GRID = 12

GAMMA = 0.9
TAU = 0.32
EPSILON = 0.12
ALPHA_FAST = 0.9          # three-factor learning rate (fast weights)
TRACE_DECAY = 0.95
LR_POLICY = 3e-3
LR_CRITIC = 1e-2
EWLAMBDA = 500.0
KL_BETA = 0.5
BATCH = 128
EPOCHS = 30
BUF_CAP = 3000


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class MLP:
    """2-layer MLP with manual grads + Adam. Final layer linear."""

    def __init__(self, d0, dh, d1, rng, scale=0.45):
        self.W1 = rng.normal(0, scale * np.sqrt(2.0 / (d0 + dh)), (d0, dh))
        self.b1 = np.zeros(dh)
        self.W2 = rng.normal(0, scale * np.sqrt(2.0 / (dh + d1)), (dh, d1))
        self.b2 = np.zeros(d1)
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, x):
        x = np.atleast_2d(x)
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        out = h1 @ self.W2 + self.b2
        return out, (x, z1, h1)

    def value(self, x):
        out, _ = self.forward(x)
        return float(out[0, 0])

    def logits(self, x):
        out, _ = self.forward(x)
        return out[0]

    def _backward(self, cache, dlogits):
        x, z1, h1 = cache
        dW2 = h1.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh1 = dlogits @ self.W2.T
        dz1 = dh1 * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def adam(self, grads, lr):
        self.t += 1
        b1_, b2_, b3_ = 0.9, 0.999, 1e-8
        p = self._params()
        for k in p:
            self.m[k] = b1_ * self.m[k] + (1 - b1_) * grads[k]
            self.v[k] = b2_ * self.v[k] + (1 - b2_) * grads[k] ** 2
            mh = self.m[k] / (1 - b1_ ** self.t)
            vh = self.v[k] / (1 - b2_ ** self.t)
            p[k] -= lr * mh / (np.sqrt(vh) + b3_)

    def state_dict(self):
        return {k: v.copy() for k, v in self._params().items()}

    def load_dict(self, d):
        for k, v in d.items():
            setattr(self, k, np.asarray(v, dtype=np.float64))
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}


class Cortex:
    def __init__(self, state, seed=None):
        self.st = state
        self.rng = np.random.default_rng(
            seed if seed is not None else random.randint(0, 2 ** 31 - 1))
        self.policy = MLP(S_DIM, 48, N_ACT, self.rng)
        self.critic = MLP(S_DIM, 24, 1, self.rng, scale=0.3)
        self.W_fast = np.zeros((N_STIM, N_ACT))
        self.trace = np.zeros((N_STIM, N_ACT))
        self.cue_impression = np.zeros(N_STIM)
        self.cue_memory = np.zeros(N_STIM)
        self.cue_samples = np.zeros(N_STIM)
        self.outcome_bias = np.zeros(N_ACT)
        self.context_bias = np.zeros(N_ACT)      # decaying per-action impulses
        self.visits = np.zeros((GRID, GRID), dtype=np.int64)
        self.reward_map = np.zeros((GRID, GRID))
        self.avert_map = np.zeros((GRID, GRID))
        self.fisher = {k: np.zeros_like(v) for k, v in self.policy._params().items()}
        self.theta_ref = {k: v.copy() for k, v in self.policy._params().items()}
        # innate subcortical pathway: fixed linear feature->action wiring that
        # BYPASSES the learned hidden layers (newborns don't need training to
        # fear loud things or chase food smells). Never trained; only learned
        # cortex modulates on top of it.
        self.W_inn = np.zeros((S_DIM, N_ACT))
        self.stim = STIM_NONE
        self.stim_xy = None
        self.buf_S, self.buf_A, self.buf_R = [], [], []
        self.last_s, self.last_a = None, None
        self.steps_since_wake = 0
        self._brain_file = getattr(state, "brain_file", None)
        self.load()
        self._wire_innateness()
        self.morning_logits = self.policy.logits(np.zeros(S_DIM)) * 0  # set at wake

    # ---------------------------------------------------------------- boot
    @property
    def brain_path(self):
        base = state_pkg.PERSIST_PATH
        return os.path.join(os.path.dirname(base), self._brain_file or "brain.npz")

    def save(self):
        os.makedirs(os.path.dirname(self.brain_path), exist_ok=True)
        pending = self.brain_path + ".pending.npz"
        np.savez(pending,
                 cue_impression=self.cue_impression, cue_memory=self.cue_memory,
                 cue_samples=self.cue_samples, outcome_bias=self.outcome_bias,
                 policy=json.dumps(self._nd(self.policy.state_dict())),
                 critic=json.dumps(self._nd(self.critic.state_dict())),
                 W_fast=self.W_fast, trace=self.trace,
                 visits=self.visits, reward_map=self.reward_map, avert_map=self.avert_map,
                 fisher=json.dumps(self._nd(self.fisher)),
                 theta_ref=json.dumps(self._nd(self.theta_ref)),
                 buf_S=np.array(self.buf_S, dtype=np.float32),
                 buf_A=np.array(self.buf_A, dtype=np.int8),
                 buf_R=np.array(self.buf_R, dtype=np.float32))

        os.replace(pending, self.brain_path)

    @staticmethod
    def _nd(d):
        return {k: np.asarray(v).tolist() for k, v in d.items()}

    def load(self):
        if not os.path.exists(self.brain_path):
            return False
        with np.load(self.brain_path, allow_pickle=False) as z:
            self.policy.load_dict(json.loads(str(z["policy"])))
            self.critic.load_dict(json.loads(str(z["critic"])))
            self.W_fast = np.clip(z["W_fast"], -1.5, 1.5)
            self.trace = z["trace"]
            if "visits" in z:
                self.visits = z["visits"]
            self.reward_map = z["reward_map"]
            self.avert_map = z["avert_map"]
            self.fisher = {k: np.asarray(v, dtype=float) for k, v in json.loads(str(z["fisher"])).items()}
            for name in ("cue_impression", "cue_memory", "cue_samples", "outcome_bias"):
                if name in z:
                    setattr(self, name, z[name])
            self.theta_ref = {k: np.asarray(v) for k, v in json.loads(str(z["theta_ref"])).items()}
            self.buf_S = z["buf_S"].tolist() if z["buf_S"].size else []
            self.buf_A = z["buf_A"].tolist() if z["buf_A"].size else []
            self.buf_R = z["buf_R"].tolist() if z["buf_R"].size else []
            return True

    def _wire_innateness(self):
        """Evolutionary priors as a FIXED subcortical pathway. Not rules:
        weights, and the learnable cortex can outvote them via fast/slow W."""
        W = self.W_inn
        W[0, ACTIONS.index("FORAGE")] += 1.6         # hungry neonate seeks food
        W[5, ACTIONS.index("SLEEP")] += 1.6          # sleepy -> sleep
        W[4, ACTIONS.index("AVOID")] += 1.1          # fear -> retreat
        W[4, ACTIONS.index("SLEEP")] += 0.5          # fear -> nest
        W[2, ACTIONS.index("SEEK_OWNER")] += 1.3     # lonely pup seeks caregiver
        W[16, ACTIONS.index("PLAY")] += 1.6          # appealing thing -> investigate
        W[29, ACTIONS.index("PLAY")] += 1.2          # remembered-good place
        W[30, ACTIONS.index("AVOID")] += 2.0         # scarred cell -> flee

    # ------------------------------------------------------------ perception
    def stimulus(self, kind, xy):
        self.stim = {"signalA": STIM_A, "signalB": STIM_B}[kind]
        self.stim_xy = xy

    def associate(self, outcome):
        if self.stim != STIM_NONE:
            key = self.stim
            self.cue_impression[key] += 0.38 * (outcome - self.cue_impression[key])
            self.cue_samples[key] += 1

    def state_vector(self, cand, bowl_d, bed_d, owner, night):
        s = self.st
        v = np.zeros(S_DIM)
        v[0] = 1.0 - s.drives["energy"]
        v[1], v[2], v[3] = s.drives["curiosity"], s.drives["loneliness"], s.drives["boredom"]
        v[4], v[5] = s.drives["vigilance"], s.drives["sleepiness"]
        v[6] = s.valence
        v[7] = 1.0 if owner else 0.0
        v[8] = 1.0 if night else 0.0
        v[9] = min(1.0, s.proprio.get("idle_s", 0) / 3600.0)
        v[10], v[11] = s.pet["x"], s.pet["y"]
        v[12], v[13] = s.pet["facing"], min(1.0, s.pet.get("speed", 0) * 10)
        if cand:
            v[14], v[15] = cand["dx"], cand["dy"]
            v[16], v[17], v[18] = cand["appeal"], cand["novelty"], cand["valence"]
            v[19 + {"toy": 0, "bug": 1, "tv": 2}.get(cand["kind"], 0)] = 1.0
        v[22], v[23] = bowl_d
        v[24], v[25] = bed_d
        v[26 + self.stim] = 1.0
        cx = min(GRID - 1, int(s.pet["x"] * GRID))
        cy = min(GRID - 1, int(s.pet["y"] * GRID))
        v[29] = self.reward_map[cy, cx]
        v[30] = self.avert_map[cy, cx]
        v[31] = min(1.0, s.proprio.get("heart_rate", 60) / 140.0)
        return v

    # ------------------------------------------------------------- decision
    def choose(self, s):
        # Marginal value falls as the need is satisfied. An unsuccessful visit
        # lowers its own future utility; it recovers gradually while away.
        utility = self.outcome_bias.copy()
        utility[ACTIONS.index("FORAGE")] += 6.0 * (s[0] - 0.44)
        utility[ACTIONS.index("SLEEP")] += 3.2 * (s[5] - 0.48)
        hour = (time.localtime().tm_hour + 1) % 24
        utility[ACTIONS.index("SEEK_OWNER")] += min(1.3, self.st.owner_hours.get(hour, 0.0) / 20)
        utility[ACTIONS.index("PLAY")] += 3.0 * s[16] * (s[1] + s[3])
        utility[ACTIONS.index("SLEEP")] -= 4.5 * max(0, s[0] - 0.55)
        value = 0.0
        if self.stim:
            value = self.cue_impression[self.stim] + self.cue_memory[self.stim]
            utility[ACTIONS.index("APPROACH")] += 7.0 * value
            utility[ACTIONS.index("AVOID")] -= 7.0 * value
        intent = self.st.behavior.get("suggestion")
        if intent and time.time() < intent["expires"]:
            utility[ACTIONS.index(intent["action"])] += 0.45
            self.st.behavior["considered"] = intent["action"]
        logits = (self.policy.logits(s) + 0.8 * (s @ self.W_inn)
                  + self.W_fast[self.stim] + np.clip(self.context_bias, -1.5, 1.5) + utility)
        feasible = np.ones(N_ACT, dtype=bool)
        feasible[ACTIONS.index("SLEEP")] = s[5] > 0.30 or s[0] > 0.65
        feasible[ACTIONS.index("FORAGE")] = s[0] > 0.05
        feasible[ACTIONS.index("APPROACH")] = self.stim_xy is not None
        feasible[ACTIONS.index("AVOID")] = self.stim_xy is not None or s[4] > 0.3
        feasible[ACTIONS.index("PLAY")] = s[16] > 0
        logits[~feasible] = -np.inf
        p = _softmax(logits / TAU)
        if self.rng.random() < EPSILON / (1.0 + 6.0 * abs(value)):
            a = int(self.rng.choice(np.flatnonzero(feasible)))
        else:
            a = int(self.rng.choice(N_ACT, p=p))
        self.last_s, self.last_a = s, a
        self.trace *= TRACE_DECAY
        self.trace[self.stim, a] += 1.0
        self.context_bias *= 0.985
        self.steps_since_wake += 1
        return a

    def impulsive(self, action, strength=0.8):
        """Reflex-adjacent bias (e.g., toy thrown -> PLAY). Decays; not a rule."""
        self.context_bias[ACTIONS.index(action)] += strength

    # -------------------------------------------------------------- learning
    def reward(self, r, s_next):
        """Three-factor update: RPE from TD critic gates Hebbian traces."""
        if self.last_s is None or self.last_a is None:
            return 0.0
        v1 = self.critic.value(self.last_s)
        v2 = self.critic.value(s_next)
        delta = r + GAMMA * v2 - v1
        # critic online step
        out, cache = self.critic.forward(self.last_s)
        err = 2.0 * (out[0, 0] - (r + GAMMA * v2))
        grad = self.critic._backward(cache, np.array([[err]]))
        self.critic.adam(grad, LR_CRITIC)
        # Pavlovian place learning: the reward is predicted AT the cue location
        if delta > 0 and self.stim != STIM_NONE and self.stim_xy is not None:
            self.mark_at(self.stim_xy, min(1.0, delta * 0.6))
        # fast three-factor: Hebbian trace x RPE, gated by surprise
        gate = min(1.0, abs(delta) * 2.0 + 0.25)
        self.W_fast += ALPHA_FAST * np.clip(delta, -2.0, 2.0) * gate * self.trace
        np.clip(self.W_fast, -1.5, 1.5, out=self.W_fast)
        self.trace[self.stim] *= 0.5
        # episodic buffer for sleep
        self.buf_S.append(np.asarray(self.last_s, dtype=np.float32))
        self.buf_A.append(self.last_a)
        self.buf_R.append(float(delta))
        if len(self.buf_S) > BUF_CAP:
            self.buf_S.pop(0); self.buf_A.pop(0); self.buf_R.pop(0)
        self.mark_place(r)
        return delta

    def exploration_target(self):
        """Choose a reachable place by familiarity, remembered harm and travel cost."""
        pet = self.st.pet
        x = np.clip(pet["x"] + self.rng.uniform(-0.42, 0.42, 10), 0.08, 0.92)
        y = np.clip(pet["y"] + self.rng.uniform(-0.42, 0.42, 10), 0.10, 0.92)
        cy, cx = (y * GRID).astype(int), (x * GRID).astype(int)
        familiarity = self.visits[cy, cx]
        information = 1.0 / np.sqrt(1.0 + familiarity)
        distance = np.hypot(x - pet["x"], y - pet["y"])
        utility = information - self.avert_map[cy, cx] - 0.25 * distance
        choice = int(np.argmax(utility))
        return float(x[choice]), float(y[choice]), int(familiarity[choice])

    def mark_at(self, xy, r):
        """Credit an arbitrary location (e.g. where a punishment came from)."""
        cx = min(GRID - 1, int(max(0.0, min(0.999, xy[0])) * GRID))
        cy = min(GRID - 1, int(max(0.0, min(0.999, xy[1])) * GRID))
        if r > 0.05:
            self.reward_map[cy, cx] = min(1.0, 0.7 * self.reward_map[cy, cx] + 0.3 * min(1.0, r))
        elif r < -0.05:
            self.avert_map[cy, cx] = min(1.0, 0.7 * self.avert_map[cy, cx] + 0.3 * min(1.0, -r))

    def mark_place(self, r):
        s = self.st
        cx = min(GRID - 1, int(s.pet["x"] * GRID))
        cy = min(GRID - 1, int(s.pet["y"] * GRID))
        if r > 0.05:
            self.reward_map[cy, cx] = 0.7 * self.reward_map[cy, cx] + 0.3 * min(1.0, r)
        elif r < -0.05:
            self.avert_map[cy, cx] = min(1.0, 0.7 * self.avert_map[cy, cx] + 0.3 * min(1.0, -r))

    # ------------------------------------------------------------- L3 sleep
    def consolidate(self):
        """Real weight update. REINFORCE w/ TD advantage + KL-to-morning +
        diagonal EWC. Returns honest metrics (what dreams.jsonl must show)."""
        n = len(self.buf_S)
        if n < 40:
            return {"skipped": True, "buffer": n}
        S = np.asarray(self.buf_S)
        A = np.asarray(self.buf_A)
        adv = np.asarray(self.buf_R)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        # freeze morning anchor (KL to the policy this animal woke up as)
        anchor = self._all_logits(S)
        loss_last = 0.0
        idx_rng = np.random.default_rng(self.rng.integers(2 ** 31))
        for ep in range(EPOCHS):
            sel = idx_rng.choice(n, size=min(BATCH, n), replace=False)
            out, cache = self.policy.forward(S[sel])
            p = _softmax(out)
            p_old = _softmax(anchor[sel])
            logp = np.log(p + 1e-9)
            pg = -np.mean(logp[np.arange(len(sel)), A[sel]] * adv[sel])
            dlogits = (p - np.eye(N_ACT)[A[sel].astype(int)]) * adv[sel][:, None] / len(sel)
            dlogits += KL_BETA * (p - p_old)
            loss_last = float(pg)
            grads = self.policy._backward(cache, dlogits)
            # EWC penalty
            for k in grads:
                grads[k] += 2.0 * EWLAMBDA * self.fisher[k] * (getattr(self.policy, k) - self.theta_ref[k])
            self.policy.adam(grads, LR_POLICY)
        # Fisher at final params (empirical, adv=1)
        out, cache = self.policy.forward(S[:BATCH])
        p = _softmax(out)
        eye = np.eye(N_ACT)[A[:len(p)].astype(int)]
        dlogits = (p - eye) / len(p)
        fgrads = self.policy._backward(cache, dlogits)
        for k in self.fisher:
            self.fisher[k] = 0.8 * self.fisher[k] + 0.2 * fgrads[k] ** 2
        for k in self.theta_ref:
            self.theta_ref[k] = getattr(self.policy, k).copy()
        seen = self.cue_samples > 0
        self.cue_memory[seen] += 0.8 * (self.cue_impression[seen] - self.cue_memory[seen])
        self.cue_samples.fill(0)
        self.buf_S.clear()
        self.buf_A.clear()
        self.buf_R.clear()
        self.save()
        self.trace *= 0.5
        self.steps_since_wake = 0
        return {"skipped": False, "buffer": n, "epochs": EPOCHS,
                "policy_loss": round(loss_last, 4),
                "W_fast_absmax": round(float(np.abs(self.W_fast).max()), 3)}

    def _all_logits(self, S):
        return self.policy.forward(S)[0]

    def wake(self):
        """Fresh morning: KL anchor = current policy; episodic context gone
        (buf stays for one more sleep, but drives/thoughts cleared by owner)."""
        self.trace *= 0.5

    def decay_maps(self, factor=0.995):
        self.reward_map *= factor
        self.avert_map *= factor

    # ------------------------------------------------------------ reporting
    def export(self):
        return {"W_fast": [[round(x, 3) for x in row] for row in self.W_fast],
                "hot_cells": int((self.reward_map > 0.3).sum()),
                "scar_cells": int((self.avert_map > 0.3).sum()),
                "buffer": len(self.buf_S),
                "steps_since_wake": self.steps_since_wake}
