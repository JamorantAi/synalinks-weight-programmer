"""Offline tests for LLM proposer parsing/safety/consumption (fake transport)."""
import json
from llm_proposer import LLMProposer, parse_edits
from weight_space import WeightVariable, WeightProgrammer, make_data, accuracy

def expect_fail(fn, label):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError(f"should have rejected: {label}")

def main():
    paths = {"w[0]", "w[1]", "b"}
    assert parse_edits('{"w[0]": 1.5}', paths) == {"w[0]": 1.5}
    assert parse_edits('edit: {"b": -0.5} done', paths) == {"b": -0.5}
    expect_fail(lambda: parse_edits('{"evil": 1}', paths), "unknown path")
    expect_fail(lambda: parse_edits('no json', paths), "no json")
    expect_fail(lambda: parse_edits('{"b": "x"}', paths), "non-numeric")
    # fake LLM that proposes sensible weights; verify loop + consumption
    replies = iter(['{"w[0]": 1.0, "w[1]": 0.5, "b": 0.0}'] * 5)
    def fake(payload):
        assert payload["messages"][0]["content"]
        return {"choices": [{"message": {"content": next(replies)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    p = LLMProposer(transport=fake)
    train, valid = make_data(200, 1), make_data(200, 2)
    best, score, hist = WeightProgrammer(max_evaluations=6, proposer=p).optimize(
        WeightVariable({"w": [0.0, 0.0], "b": 0.0}), lambda v: accuracy(v, train))
    assert len(hist) == 6 and p.calls == 5
    assert p.prompt_tokens == 500 and p.completion_tokens == 50
    assert accuracy(best, valid) >= 0.95, accuracy(best, valid)
    print(json.dumps({"valid": accuracy(best, valid), **p.consumption()}, indent=2))
    print("LLM PROPOSER SELFTEST OK")

if __name__ == "__main__":
    main()
