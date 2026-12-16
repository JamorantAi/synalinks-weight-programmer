import json, os, tempfile
from weight_space import WeightVariable, WeightProgrammer, experiment, accuracy, make_data

def expect_fail(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"should have rejected: {label}")

def main():
    v = WeightVariable({"w": [0.1, -0.2], "b": 0.0, "head": {"scale": 1.0}})
    assert v.paths() == ["b", "head.scale", "w[0]", "w[1]"]
    # get_config / save / load round trip
    assert WeightVariable.from_config(v.get_config()).flat() == v.flat()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "w.json"); v.save(p)
        assert WeightVariable.load(p).flat() == v.flat()
    # unsafe configs rejected
    expect_fail(lambda: WeightVariable({"__class__": 1.0}), "unsafe name")
    expect_fail(lambda: WeightVariable({"w": [float("nan")]}), "nan")
    expect_fail(lambda: WeightVariable({"w": [0.0] * 5}, max_params=3), "max_params")
    expect_fail(lambda: WeightVariable.from_config({"weights": {"w": [0.0]}, "eval": "x"}), "config key")
    expect_fail(lambda: v.apply_edits({"nope": 1.0}), "unknown path")
    expect_fail(lambda: v.apply_edits({"b": 999.0}), "bound")
    # edits are immutable + shape preserving
    v2 = v.apply_edits({"w[0]": 0.5, "head.scale": 2.0})
    assert v.flat()["w[0]"] == 0.1 and v2.flat()["w[0]"] == 0.5
    # budget enforced + best restored on unsafe proposer
    calls = {"n": 0}
    def ev(var):
        calls["n"] += 1
        return -abs(var.flat()["b"] - 1.0)
    best, score, hist = WeightProgrammer(max_evaluations=10).optimize(
        WeightVariable({"b": 0.0}), ev)
    assert len(hist) == 10 and calls["n"] == 10 and score == max(hist)
    bad = WeightProgrammer(max_evaluations=50, proposer=lambda f, h, r: {"evil": 1.0})
    best2, _, hist2 = bad.optimize(WeightVariable({"b": 0.0}), ev)
    assert best2.flat()["b"] == 0.0 and len(hist2) == 1  # restored, stopped
    # experiment: programming beats zero-shot on held-out data
    r = experiment()
    print(json.dumps(r, indent=2))
    assert r["evaluations"] == 300
    assert r["programmed_valid"] > r["zero_shot_valid"] + 0.2
    assert r["programmed_valid"] >= 0.9
    print("SELFTEST OK")

if __name__ == "__main__":
    main()
