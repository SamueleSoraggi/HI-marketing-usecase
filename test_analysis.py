"""Sanity checks on results/whatif.json. Run after analysis.py."""
import json
from pathlib import Path

R = json.loads((Path(__file__).parent / "results" / "whatif.json").read_text())


def ordered(c):
    return c["lo90"] <= c["median"] <= c["hi90"]


d = R["diagnostics"]
assert d["max_rhat"] < 1.01 and d["min_ess"] > 400 and d["divergences"] == 0, d

# Held-out calibration: average prediction close to the observed rate.
cal = R["calibration"]
pred, obs = sum(cal["pred"]) / len(cal["pred"]), sum(cal["obs"]) / len(cal["obs"])
assert abs(pred - obs) < 0.01, (pred, obs)

# The model should reproduce the totals it can be checked against.
q3 = R["q3_cap_at_3_calls"]
assert q3["expected_sales_lost"]["lo90"] * 0.8 <= q3["observed_sales_after_call_3"] <= q3["expected_sales_lost"]["hi90"] * 1.2, q3
q2 = R["q2_targeting"]
assert q2["extra_sales"]["lo90"] > 0, q2

for s in R["q1_segments"]:
    assert ordered(s["model"]), s
for k, v in R["q4_interest_rate"].items():
    if k.startswith("euribor"):
        assert ordered(v), (k, v)

print("all checks passed")

# The interactive page's data must exist and cover every section.
W = json.loads((Path(__file__).parent / "results" / "web.json").read_text())
assert {"effects", "pool_prior", "segments", "targeting", "cap", "euribor", "channel", "previous"} <= W.keys()
assert all(len(s["draws"]) == len(W["noise"]) for s in W["segments"])
print("web.json checks passed")
