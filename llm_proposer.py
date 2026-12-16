"""Real LLM proposer for WeightProgrammer (OpenAI-compatible endpoint).

Works with OpenRouter free models (default) or any compatible gateway.
Key comes ONLY from env OPENROUTER_API_KEY / LLM_API_KEY; never hardcode.
The LLM sees current flat weights + score history (train split only) and
must reply with a JSON object {path: new_value}. Output is parsed strictly;
unknown paths / non-finite / out-of-bound values are rejected downstream by
WeightVariable.apply_edits, and WeightProgrammer restores the best weights.
Consumption (calls + tokens from usage field) is tracked for the README.
"""
import json, math, os, re, urllib.request

DEFAULT_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

def parse_edits(text, allowed_paths):
    """Strictly parse LLM reply -> {path: float}. Raises ValueError."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in LLM reply")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict) or not obj:
        raise ValueError("edits must be a non-empty object")
    edits = {}
    for k, v in obj.items():
        if k not in allowed_paths:
            raise ValueError(f"unknown weight path: {k}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"bad value for {k}")
        edits[k] = float(v)
    return edits

class LLMProposer:
    def __init__(self, model=None, base_url=None, api_key=None, transport=None, timeout=60):
        self.model = model or DEFAULT_MODEL
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE)).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY")
        self.transport = transport  # injectable for tests: fn(payload)->response dict
        self.timeout = timeout
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _call(self, payload):
        if self.transport is not None:
            return self.transport(payload)
        if not self.api_key:
            raise RuntimeError("set OPENROUTER_API_KEY (free tier) in env; no key in code")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def __call__(self, flat, history, rng):
        prompt = (
            "You program neural-network weights directly (no gradients). "
            f"Current weights: {json.dumps(flat)}. "
            f"Train accuracy history (oldest first): {[round(h,3) for h in history[-10:]]}. "
            "Reply ONLY a JSON object mapping weight paths to new numeric values, "
            f"keys subset of {sorted(flat)}, values within [-10,10]. "
            "Make a small, reasoned edit to improve accuracy.")
        resp = self._call({"model": self.model, "temperature": 0.2,
                           "messages": [{"role": "user", "content": prompt}]})
        self.calls += 1
        usage = resp.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0) or 0
        self.completion_tokens += usage.get("completion_tokens", 0) or 0
        text = resp["choices"][0]["message"]["content"]
        return parse_edits(text, set(flat))

    def consumption(self):
        return {"model": self.model, "llm_calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
