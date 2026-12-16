"""Paper-style experiment: zero-shot vs deterministic vs real-LLM proposer.

Same classifier-from-scratch task, disjoint train/valid seeds; optimizer
sees train only. LLM arm needs OPENROUTER_API_KEY in env (free :free model,
50 calls/day). Budget default 20 evaluations = at most 19 LLM calls.
Writes results_llm.json with accuracy + language-model consumption.
"""
import json, os, sys
from weight_space import WeightVariable, WeightProgrammer, make_data, accuracy
from llm_proposer import LLMProposer

def run(budget=20):
    train, valid = make_data(200, 1), make_data(200, 2)
    init = WeightVariable({"w": [0.0, 0.0], "b": 0.0})
    ev = lambda v: accuracy(v, train)
    zero, _, _ = WeightProgrammer(max_evaluations=0).optimize(init, ev)
    det, det_train, det_hist = WeightProgrammer(max_evaluations=300).optimize(init, ev)
    out = {"zero_shot_valid": accuracy(zero, valid),
           "deterministic": {"train": det_train, "valid": accuracy(det, valid),
                             "evaluations": len(det_hist), "llm_calls": 0}}
    proposer = LLMProposer()
    try:
        best, llm_train, hist = WeightProgrammer(
            max_evaluations=budget, proposer=proposer).optimize(init, ev)
        out["llm"] = {"train": llm_train, "valid": accuracy(best, valid),
                      "evaluations": len(hist), "weights": best.flat(),
                      **proposer.consumption()}
    except Exception as e:  # honest failure record, never fabricated numbers
        out["llm"] = {"error": f"{type(e).__name__}: {e}", **proposer.consumption()}
    return out

if __name__ == "__main__":
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    result = run(budget)
    print(json.dumps(result, indent=2))
    with open(os.path.join(os.path.dirname(__file__), "results_llm.json"), "w") as f:
        json.dump(result, f, indent=2)
