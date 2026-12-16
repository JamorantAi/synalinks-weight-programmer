"""Weight-space programming prototype for SynaLinks hackathon.

A trainable variable holding numbers + network structure, and an optimizer
that *programs* it: an agent reads current weights, proposes bounded edits,
evaluates under a strict budget, and restores the best weights seen.
No gradient training anywhere. Pure stdlib.
"""
import copy, json, math, random

UNSAFE_KEYS = {"__class__", "__dict__", "eval", "exec", "import", "os", "sys"}

def _check_name(name):
    if not isinstance(name, str) or not name or name in UNSAFE_KEYS or name.startswith("_"):
        raise ValueError(f"unsafe weight name: {name!r}")

def _flatten(weights, prefix=""):
    out = {}
    for k, v in weights.items():
        _check_name(k)
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, path))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise ValueError(f"non-finite/non-numeric at {path}[{i}]")
                out[f"{path}[{i}]"] = float(x)
        elif isinstance(v, (int, float)) and math.isfinite(v):
            out[path] = float(v)
        else:
            raise ValueError(f"unsupported weight at {path}: {type(v)}")
    return out

class WeightVariable:
    """Trainable variable: nested numbers + structure, with safety caps."""
    def __init__(self, weights, max_params=10_000, bound=10.0):
        if not isinstance(weights, dict) or not weights:
            raise ValueError("weights must be a non-empty dict")
        if max_params <= 0 or bound <= 0:
            raise ValueError("max_params and bound must be positive")
        flat = _flatten(weights)
        if len(flat) > max_params:
            raise ValueError(f"{len(flat)} params exceeds max_params={max_params}")
        if any(abs(x) > bound for x in flat.values()):
            raise ValueError("weight exceeds bound")
        self.weights = copy.deepcopy(weights)
        self.max_params, self.bound = max_params, bound

    def paths(self):
        return sorted(_flatten(self.weights))

    def flat(self):
        return _flatten(self.weights)

    def get_config(self):
        return {"weights": copy.deepcopy(self.weights),
                "max_params": self.max_params, "bound": self.bound}

    @classmethod
    def from_config(cls, cfg):
        if not isinstance(cfg, dict) or set(cfg) - {"weights", "max_params", "bound"}:
            raise ValueError("unsafe/unknown config keys")
        return cls(cfg["weights"], cfg.get("max_params", 10_000), cfg.get("bound", 10.0))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.get_config(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_config(json.load(f))

    def apply_edits(self, edits):
        """Apply bounded edits {path: new_value}; reject unknown paths/shapes."""
        flat = self.flat()
        for path, val in edits.items():
            if path not in flat:
                raise ValueError(f"unknown weight path: {path}")
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"bad value for {path}")
            if abs(val) > self.bound:
                raise ValueError(f"value for {path} exceeds bound")
        new = copy.deepcopy(self.weights)
        for path, val in edits.items():
            node, parts = new, path.replace("]", "").split(".")
            for p in parts[:-1]:
                node = node[p.split("[")[0]] if "[" in p else node[p]
                if "[" in p:
                    node = node[int(p.split("[")[1])]
            last = parts[-1]
            if "[" in last:
                node[last.split("[")[0]][int(last.split("[")[1])] = float(val)
            else:
                node[last] = float(val)
        return WeightVariable(new, self.max_params, self.bound)

class WeightProgrammer:
    """Optimizer: agent-style propose -> evaluate -> keep best, budget-capped.

    proposer(flat_weights, history, rng) -> edits dict. The default proposer
    is a deterministic stand-in for an LLM agent: it reads the weights and
    the evaluation history and rewrites one coordinate at a time with a
    shrinking step (no gradients). Swap in a real LLM call later; the
    budget/safety/restore machinery stays identical.
    """
    def __init__(self, max_evaluations=200, proposer=None, seed=0):
        if max_evaluations < 0:
            raise ValueError("max_evaluations must be >= 0")
        self.max_evaluations, self.proposer, self.seed = max_evaluations, proposer, seed

    def _default_propose(self, flat, history, rng):
        paths = sorted(flat)
        path = paths[len(history) % len(paths)]
        step = 0.5 * (0.97 ** (len(history) // max(1, len(paths))))
        direction = 1.0 if (len(history) // max(1, len(paths))) % 2 == 0 else -1.0
        return {path: flat[path] + direction * step}

    def optimize(self, var, evaluate):
        """evaluate(WeightVariable) -> float (higher better). Train split only:
        callers must not pass validation data here (no leakage)."""
        rng = random.Random(self.seed)
        best, best_score, history = var, None, []
        if self.max_evaluations == 0:  # zero-shot setting
            return var, evaluate(var), history
        score = evaluate(var); history.append(score)
        best_score = score
        while len(history) < self.max_evaluations:
            propose = self.proposer or self._default_propose
            try:
                cand = best.apply_edits(propose(best.flat(), history, rng))
            except ValueError:
                break  # unsafe proposal: stop, keep best (restoration)
            s = evaluate(cand); history.append(s)
            if s > best_score:
                best, best_score = cand, s
        return best, best_score, history

# ---- reproducible experiment: classifier from scratch, zero-shot vs budget
def make_data(n=200, seed=1):
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        x1, x2 = rng.uniform(-2, 2), rng.uniform(-2, 2)
        y = 1 if x1 + 0.5 * x2 > 0 else 0
        data.append(((x1, x2), y))
    return data

def accuracy(var, data):
    w = var.flat()
    ok = sum(1 for (x1, x2), y in data
             if (1 if w["w[0]"] * x1 + w["w[1]"] * x2 + w["b"] > 0 else 0) == y)
    return ok / len(data)

def experiment():
    train, valid = make_data(200, 1), make_data(200, 2)  # disjoint seeds
    init = WeightVariable({"w": [0.0, 0.0], "b": 0.0})
    zero_var, _, _ = WeightProgrammer(max_evaluations=0).optimize(
        init, lambda v: accuracy(v, train))
    best, train_acc, hist = WeightProgrammer(max_evaluations=300).optimize(
        init, lambda v: accuracy(v, train))
    return {"zero_shot_valid": accuracy(zero_var, valid),
            "programmed_train": train_acc,
            "programmed_valid": accuracy(best, valid),
            "evaluations": len(hist), "weights": best.flat()}

if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
