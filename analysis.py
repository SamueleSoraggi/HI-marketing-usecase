"""Bayesian analysis of the UCI Bank Marketing campaign, with concrete "what if" scenarios.

Run:  python analysis.py          (fits the model once, then caches it in results/trace.nc)
Out:  results/whatif.json, results/*.png
"""
import json
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

ROOT = Path(__file__).parent
OUT = ROOT / "results"
SEED = 2026

# --- Business assumptions (the "human knowledge"). Change these and re-run. ---
COST_PER_CALL = 5.0       # EUR, agent time + overhead per contact
VALUE_PER_SALE = 60.0     # EUR, net value of one term-deposit subscription
PRIOR_RATE = 0.10         # marketers' expectation of a typical conversion rate
BREAK_EVEN = COST_PER_CALL / VALUE_PER_SALE  # conversion rate where a call pays for itself


def load():
    d = pd.read_csv(ROOT / "data" / "bank-additional-full.csv", sep=";")
    # 'duration' is only known after the call ends, so it can't be used to decide whom to call.
    d = d.drop(columns="duration")
    d["y"] = d.y.eq("yes").astype(int)
    return d


def design(d, jobs, edus):
    return dict(
        job=pd.Categorical(d.job, categories=jobs).codes,
        edu=pd.Categorical(d.education, categories=edus).codes,
        cell=d.contact.eq("cellular").to_numpy(float),
        p_fail=d.poutcome.eq("failure").to_numpy(float),
        p_succ=d.poutcome.eq("success").to_numpy(float),
        log_calls=np.log(d.campaign.to_numpy(float)),
        eur=d.euribor3m.to_numpy(float) - 3.0,
    )


def build(d, jobs, edus):
    X = design(d, jobs, edus)
    with pm.Model() as m:
        a = pm.Normal("a", np.log(PRIOR_RATE / (1 - PRIOR_RATE)), 1.0)
        # Partial pooling: small segments borrow strength from the rest.
        s_job = pm.HalfNormal("s_job", 0.5)
        z_job = pm.Normal("z_job", 0, 1, shape=len(jobs))
        s_edu = pm.HalfNormal("s_edu", 0.5)
        z_edu = pm.Normal("z_edu", 0, 1, shape=len(edus))
        b = pm.Normal("b", 0, 1, shape=5)  # cellular, prev. failure, prev. success, log(calls), euribor
        pm.Deterministic("job_eff", s_job * z_job)
        pm.Deterministic("edu_eff", s_edu * z_edu)
        eta = (a + s_job * z_job[X["job"]] + s_edu * z_edu[X["edu"]]
               + b[0] * X["cell"] + b[1] * X["p_fail"] + b[2] * X["p_succ"]
               + b[3] * X["log_calls"] + b[4] * X["eur"])
        pm.Bernoulli("y", logit_p=eta, observed=d.y.to_numpy())
    return m


def prob(post, X):
    """Posterior draws (S x N) of each client's conversion probability."""
    p = post
    eta = (p.a[:, None] + p.job_eff[:, X["job"]] + p.edu_eff[:, X["edu"]]
           + p.b[:, 0, None] * X["cell"] + p.b[:, 1, None] * X["p_fail"]
           + p.b[:, 2, None] * X["p_succ"] + p.b[:, 3, None] * X["log_calls"]
           + p.b[:, 4, None] * X["eur"])
    return 1 / (1 + np.exp(-eta))


class Post:
    """Posterior draws (sample axis first) loaded from results/posterior.npz."""
    def __init__(self, f):
        for k in f.files:
            v = f[k]
            setattr(self, k, v)


def ci(x, digits=3):
    lo, mid, hi = np.percentile(x, [5, 50, 95])
    return {"median": round(float(mid), digits), "lo90": round(float(lo), digits), "hi90": round(float(hi), digits)}


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    jobs, edus = sorted(d.job.unique()), sorted(d.education.unique())
    rng = np.random.default_rng(SEED)
    test = rng.random(len(d)) < 0.2  # held-out clients: never seen by the model
    train, hold = d[~test], d[test]

    tr = OUT / "posterior.npz"
    if not tr.exists():  # delete results/posterior.npz to refit (~10 min on a laptop)
        with build(train, jobs, edus):
            idata = pm.sample(1000, tune=2000, chains=4, cores=4, target_accept=0.95,
                              random_seed=SEED, progressbar=False)
        keep = np.random.default_rng(SEED).choice(4000, 1000, replace=False)
        draws = {k: idata.posterior[k].to_numpy().reshape(4000, -1)[keep].squeeze()
                 for k in ["a", "b", "job_eff", "edu_eff"]}
        np.savez(tr, **draws,
                 max_rhat=float(az.summary(idata).r_hat.max()),
                 min_ess=float(az.summary(idata).ess_bulk.min()),
                 divergences=int(idata.sample_stats.diverging.sum()))
    P = Post(np.load(tr))
    R = {"assumptions": dict(cost_per_call=COST_PER_CALL, value_per_sale=VALUE_PER_SALE,
                             prior_rate=PRIOR_RATE, break_even_rate=round(BREAK_EVEN, 4)),
         "data": dict(contacts=len(d), train=int((~test).sum()), holdout=int(test.sum()),
                      overall_rate=round(d.y.mean(), 4)),
         "diagnostics": dict(max_rhat=round(float(P.max_rhat), 3), min_ess=int(P.min_ess),
                             divergences=int(P.divergences))}

    # --- Model check on held-out clients: predicted vs observed, by decile ---
    Xh = design(hold, jobs, edus)
    ph = prob(P, Xh)
    pm_h = ph.mean(0)
    dec = pd.qcut(pm_h, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": pm_h, "obs": hold.y.to_numpy(), "dec": dec}).groupby("dec").mean()
    R["calibration"] = cal.round(3).to_dict("list")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, .7], [0, .7], color="#bbb", lw=1)
    ax.plot(cal.pred, cal.obs, "o-", color="#1f4e79")
    ax.set(xlabel="Predicted conversion rate", ylabel="Observed conversion rate",
           title="Held-out clients, by predicted decile")
    fig.tight_layout(); fig.savefig(OUT / "calibration.png", dpi=150); plt.close(fig)

    # --- Q1: Is a small segment's high rate real? Raw vs model, per job ---
    seg = []
    for j, name in enumerate(jobs):
        mask = d.job.eq(name)
        Xj = design(d[mask], jobs, edus)
        pj = prob(P, Xj).mean(1)  # segment average conversion, per posterior draw
        seg.append(dict(job=name, contacts=int(mask.sum()), raw_rate=round(d.y[mask].mean(), 3),
                        model=ci(pj), p_above_break_even=round(float((pj > BREAK_EVEN).mean()), 3)))
    R["q1_segments"] = sorted(seg, key=lambda s: -s["model"]["median"])
    edu_eff = P.edu_eff[:, edus.index("illiterate")]
    R["q1_illiterate"] = dict(contacts=int(d.education.eq("illiterate").sum()),
                              raw_rate=round(d.y[d.education.eq("illiterate")].mean(), 3),
                              odds_multiplier=ci(np.exp(edu_eff), 2),
                              p_better_than_average=round(float((edu_eff > 0).mean()), 3))

    # --- Q2: Budget for 2,000 calls: model-targeted vs random, among held-out clients ---
    n_calls = 2000
    top = np.argsort(-pm_h)[:n_calls]
    rnd = rng.choice(len(hold), n_calls, replace=False)
    exp_top, exp_rnd = ph[:, top].sum(1), ph[:, rnd].sum(1)
    R["q2_targeting"] = dict(
        calls=n_calls, expected_sales_targeted=ci(exp_top, 0), expected_sales_random=ci(exp_rnd, 0),
        extra_sales=ci(exp_top - exp_rnd, 0),
        # Predictive range: adds call-by-call luck on top of model uncertainty.
        predicted_sales_targeted=ci((rng.random(ph[:, top].shape) < ph[:, top]).sum(1), 0),
        predicted_sales_random=ci((rng.random(ph[:, rnd].shape) < ph[:, rnd]).sum(1), 0),
        observed_sales_targeted=int(hold.y.iloc[top].sum()), observed_sales_random=int(hold.y.iloc[rnd].sum()),
        profit_targeted_eur=ci(exp_top * VALUE_PER_SALE - n_calls * COST_PER_CALL, 0),
        profit_random_eur=ci(exp_rnd * VALUE_PER_SALE - n_calls * COST_PER_CALL, 0))

    # --- Q3: What if we stop after 3 calls per client? ---
    # Every sale among these clients happened on call 4 or later, so a cap loses them all.
    many = d[d.campaign >= 4]
    calls_saved = int((many.campaign - 3).sum())
    Xm = design(many, jobs, edus)
    lost = prob(P, Xm).sum(1)
    R["q3_cap_at_3_calls"] = dict(
        clients_affected=len(many), calls_saved=calls_saved,
        observed_sales_after_call_3=int(many.y.sum()), expected_sales_lost=ci(lost, 0),
        money_saved_eur=calls_saved * COST_PER_CALL, value_lost_eur=ci(lost * VALUE_PER_SALE, 0),
        p_cap_is_profitable=round(float((calls_saved * COST_PER_CALL > lost * VALUE_PER_SALE).mean()), 3))

    # --- Q4: What if interest rates rise? Typical client, Euribor 1% -> 4% ---
    grid = np.round(np.arange(0.5, 5.01, 0.25), 2)
    curve = []
    base = d.sample(3000, random_state=SEED)
    for e in grid:
        curve.append(prob(P, design(base.assign(euribor3m=e), jobs, edus)).mean(1))
    curve = np.array(curve)
    R["q4_interest_rate"] = {f"euribor_{e}": ci(curve[list(grid).index(e)]) for e in (1.0, 2.0, 3.0, 4.0, 5.0)}
    R["q4_interest_rate"]["p_below_break_even_at_4pct"] = round(float((curve[list(grid).index(4.0)] < BREAK_EVEN).mean()), 3)
    lo, mid, hi = np.percentile(curve, [5, 50, 95], axis=1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.fill_between(grid, lo, hi, color="#1f4e79", alpha=.2, label="90% credible band")
    ax.plot(grid, mid, color="#1f4e79", label="Expected conversion")
    ax.axhline(BREAK_EVEN, color="#c0392b", ls="--", lw=1, label=f"Break-even ({BREAK_EVEN:.1%})")
    ax.set(xlabel="3-month Euribor (%)", ylabel="Conversion rate per client",
           title="What if interest rates change?")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "whatif_interest_rate.png", dpi=150); plt.close(fig)

    # --- Q5: What if we move landline contacts to mobile? ---
    tel = d[d.contact.eq("telephone")]
    p_tel = prob(P, design(tel, jobs, edus)).mean(1)
    p_cell = prob(P, design(tel.assign(contact="cellular"), jobs, edus)).mean(1)
    R["q5_landline_to_mobile"] = dict(clients=len(tel), rate_as_landline=ci(p_tel), rate_as_mobile=ci(p_cell),
                                     extra_sales=ci((p_cell - p_tel) * len(tel), 0),
                                     p_improves=round(float((p_cell > p_tel).mean()), 3))

    # --- Q6: Re-contact only previous-campaign successes ---
    succ = d[d.poutcome.eq("success")]
    ps = prob(P, design(succ, jobs, edus)).mean(1)
    R["q6_previous_successes"] = dict(clients=len(succ), raw_rate=round(succ.y.mean(), 3), model=ci(ps),
                                     p_above_50pct=round(float((ps > .5).mean()), 3))

    # Segment figure: raw rate vs model estimate with uncertainty
    s = pd.DataFrame(R["q1_segments"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    y = np.arange(len(s))
    med = s.model.map(lambda m: m["median"]); lo_ = s.model.map(lambda m: m["lo90"]); hi_ = s.model.map(lambda m: m["hi90"])
    ax.errorbar(med, y, xerr=[med - lo_, hi_ - med], fmt="o", color="#1f4e79", label="Model (90% credible)")
    ax.scatter(s.raw_rate, y, marker="x", color="#888", label="Raw rate")
    ax.axvline(BREAK_EVEN, color="#c0392b", ls="--", lw=1, label="Break-even")
    ax.set_yticks(y, [f"{j} (n={n:,})" for j, n in zip(s.job, s.contacts)])
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.set(xlabel="Conversion rate", title="Which segments are worth calling?")
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
    fig.savefig(OUT / "segments.png", dpi=150); plt.close(fig)

    (OUT / "whatif.json").write_text(json.dumps(R, indent=2))
    export_web(P, d, hold, ph, pm_h, jobs, edus, base, grid)
    print(json.dumps(R, indent=2))


def export_web(P, d, hold, ph, pm_h, jobs, edus, base, grid, S=200):
    """Posterior draws the interactive page (report.qmd) needs, so sliders compute in the browser."""
    r = lambda x, k=4: np.round(np.asarray(x, float), k).tolist()
    Q = Post.__new__(Post)  # first S draws keep the file small
    for k in ["a", "b", "job_eff", "edu_eff"]:
        setattr(Q, k, getattr(P, k)[:S])
    rate = lambda df: prob(Q, design(df, jobs, edus)).mean(1)  # noqa: E731
    W = {"overall_rate": round(d.y.mean(), 4), "noise": r(np.random.default_rng(SEED).standard_normal(S), 3)}

    # Effects as odds multipliers (how much each factor multiplies the odds of a sale)
    b = P.b
    eff = [("Mobile instead of landline", b[:, 0]), ("Previous campaign: no sale", b[:, 1]),
           ("Previous campaign: sale", b[:, 2]), ("Twice as many calls", b[:, 3] * np.log(2)),
           ("Euribor +1 point", b[:, 4])]
    eff += [(f"Job: {j}", P.job_eff[:, i]) for i, j in enumerate(jobs)]
    eff += [(f"Education: {e}", P.edu_eff[:, i]) for i, e in enumerate(edus)]
    W["effects"] = [dict(name=n, **{k: round(float(v), 3) for k, v in zip(["lo", "mid", "hi"], np.exp(np.percentile(x, [5, 50, 95])))})
                    for n, x in eff]

    # Pooling demo: prior for a brand-new segment implied by the fitted spread between job groups
    s_job = P.job_eff.std(1)
    lg = np.log(W["overall_rate"] / (1 - W["overall_rate"]))
    new = 1 / (1 + np.exp(-(lg + s_job * np.random.default_rng(SEED).standard_normal(len(s_job)))))
    m, v = new.mean(), new.var()
    k = m * (1 - m) / v - 1
    W["pool_prior"] = dict(alpha=round(m * k, 2), beta=round((1 - m) * k, 2))

    W["segments"] = [dict(job=j, n=int(d.job.eq(j).sum()), raw=round(d.y[d.job.eq(j)].mean(), 4),
                          draws=r(rate(d[d.job.eq(j)]))) for j in jobs]

    # Targeting: cumulative expected sales when calling held-out clients best-first
    order = np.argsort(-pm_h)
    Ns = np.arange(100, len(hold) + 1, 100)
    cum = np.cumsum(ph[:S, order], axis=1)[:, Ns - 1]
    W["targeting"] = dict(N=Ns.tolist(), targeted=[r(c, 1) for c in cum.T], pool=len(hold),
                          random_rate=r(ph[:S].mean(1)),
                          observed=np.cumsum(hold.y.to_numpy()[order])[Ns - 1].tolist(),
                          observed_rate=round(hold.y.mean(), 4))

    # Call cap: for a cap of k calls, the calls saved and the sales that happened after call k
    W["cap"] = []
    for cap in range(1, 11):
        over = d[d.campaign > cap]
        W["cap"].append(dict(cap=cap, clients=len(over), calls_saved=int((over.campaign - cap).sum()),
                             observed_lost=int(over.y.sum()), lost=r(prob(Q, design(over, jobs, edus)).sum(1), 1)))

    # Interest rate curves: all clients and each job
    curves = {"All clients": [r(rate(base.assign(euribor3m=e))) for e in grid]}
    for j in jobs:
        bj = d[d.job.eq(j)].sample(min(1500, d.job.eq(j).sum()), random_state=SEED)
        curves[j] = [r(rate(bj.assign(euribor3m=e))) for e in grid]
    W["euribor"] = dict(grid=grid.tolist(), curves=curves)

    tel = d[d.contact.eq("telephone")]
    W["channel"] = dict(n=len(tel), landline=r(rate(tel)), mobile=r(rate(tel.assign(contact="cellular"))))
    succ = d[d.poutcome.eq("success")]
    W["previous"] = dict(n=len(succ), raw=round(succ.y.mean(), 4), draws=r(rate(succ)))
    (OUT / "web.json").write_text(json.dumps(W, separators=(",", ":")))


if __name__ == "__main__":
    main()
