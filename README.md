# Weight-Space Programming for SynaLinks

First trainable variable holding numbers + network structure, and an
optimizer that *programs* it: an agent reads current weights, proposes
bounded edits, evaluates under a strict budget, and restores the best
weights seen. No gradient training anywhere. Pure Python stdlib.

Built during the SynaLinks hackathon (registration by 2026-12-19 06:59
Beijing; submission by 2027-01-16 06:59 Beijing). No prior OSS reused.

## Approach
- `weight_space.py` — `WeightVariable` (nested weights, paths,
  `max_params`, bound, unsafe-name/config rejection, JSON save/load
  round trip, immutable bounded edits) + `WeightProgrammer`
  (propose→evaluate→keep-best, hard evaluation budget, restore-best on
  unsafe proposal, zero-shot mode `max_evaluations=0`).
- `llm_proposer.py` — real LLM proposer over any OpenAI-compatible
  endpoint (default: OpenRouter free `:free` model). Key only from env
  `OPENROUTER_API_KEY`; strict JSON edit parsing; unknown paths /
  non-finite / out-of-bound edits rejected by the variable; calls and
  tokens tracked for consumption reporting.
- Safety: optimizer sees the train split only (disjoint valid seed, no
  validation leakage); unsafe proposals stop the run and keep best.

## Experiment (reproducible, classifier from scratch)
Synthetic separable task `y = 1[x1 + 0.5*x2 > 0]`, train/valid 200 each,
disjoint seeds. Honest note: toy data — proves machinery, not a benchmark.

| arm | evaluations | valid accuracy | LM consumption |
|---|---|---|---|
| zero-shot | 0 | 0.455 | 0 |
| deterministic proposer | 300 | 1.000 | 0 |
| real LLM proposer | ≤20 (19 calls) | see `results_llm.json` | calls+tokens in `results_llm.json` |

## Run
```bash
python3 test_weight_space.py    # SELFTEST OK
python3 test_llm_proposer.py    # offline fake-transport tests
python3 weight_space.py         # deterministic experiment JSON
OPENROUTER_API_KEY=... python3 experiment_llm.py 20   # real LLM arm
```

## License
Apache-2.0 (see LICENSE; select Apache License 2.0 template when
creating the public GitHub repo so the full text is attached).
