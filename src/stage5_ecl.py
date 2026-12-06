"""Stage 5: scenario-weighted expected credit loss at 30 September 2018 (rules: ASSUMPTIONS.md, Stage 5).

Needs the Stage 4 outputs (loan sample and model A parameters in the cache). Run: python -m src.stage5_ecl"""
import numpy as np
import pandas as pd

from src.db import FIGS, TABLES, connect
from src.ecl import ecl, scenario_hazard, schedule_balance, weighted
from src.hazard import age_band, design, expand_loan_months, month_index, predict
from src.stage4_hazard import CACHE, LOANS, window_end
from src.style import ACCENT, GREY, plt, save

ADVERSE, SEVERE, SEVERE_ALT = 1.47, 1.69, 1.55
WEIGHTS = {"baseline": 0.6, "adverse": 0.3, "severe": 0.1}
WEIGHT_SETS = {"100/0/0": (1.0, 0.0, 0.0), "80/15/5": (0.8, 0.15, 0.05), "60/30/10 (main)": (0.6, 0.3, 0.1),
               "40/40/20": (0.4, 0.4, 0.2)}
SICR_MULTIPLE = 2.0
H = 60                                                   # longest remaining life in months
CHUNK = 40_000


def load_inputs():
    loans = pd.read_parquet(LOANS)
    con = connect(read_only=True)
    extra = con.execute("""
        SELECT o.loan_id, o.funded_amnt, o.int_rate, f.grade
        FROM loan_outcomes o JOIN loan_features f USING (loan_id) WHERE o.loan_id % 5 = 0""").df()
    lgd_raw = con.execute("""
        SELECT f.grade, o.funded_amnt - o.total_rec_prncp AS balance_at_default,
               o.recoveries - o.collection_recovery_fee AS net_recovery
        FROM loan_outcomes o JOIN loan_features f USING (loan_id)
        WHERE o.status_group = 'default' AND f.issue_year <= 2014""").df()
    con.close()
    return loans.merge(extra, on="loan_id", how="left"), lgd_raw


def lgd_by_grade(lgd_raw):
    d = lgd_raw[lgd_raw.balance_at_default > 0]
    g = d.groupby("grade").agg(defaults=("grade", "size"), balance=("balance_at_default", "sum"),
                               recovered=("net_recovery", "sum")).reset_index()
    g["lgd"] = (1 - g.recovered / g.balance).clip(0, 1)
    allg = pd.DataFrame([dict(grade="all", defaults=len(d), balance=d.balance_at_default.sum(),
                              recovered=d.net_recovery.sum())])
    allg["lgd"] = 1 - allg.recovered / allg.balance
    return pd.concat([g, allg], ignore_index=True)


def history(loans, end, params):
    """Loan-months up to the reporting date: point-in-time multiplier and prepayment rates."""
    rows = expand_loan_months(loans, end)
    Xl = loans[[c for c in loans.columns if c.startswith("woe_")]].to_numpy()
    X, _ = design(rows, Xl, (loans.term_months == 60).to_numpy())
    rows["h"] = predict(X, params)
    del X
    endm = int(month_index([end])[0])
    issue = month_index(loans.issue_month)
    last_obs = endm - issue
    pos = rows.pos.to_numpy()
    term = loans.term_months.to_numpy()[pos]
    exit_age = loans.exit_age.to_numpy()[pos]
    rows["payoff"] = ((~loans.is_default.to_numpy()[pos]) & (rows.t.to_numpy() == exit_age)
                      & (exit_age <= last_obs[pos]) & (rows.t.to_numpy() < term)).astype(np.int8)
    rows["term"] = term
    recent12 = rows.midx > endm - 12
    mult = rows.event[recent12].sum() / rows.h[recent12].sum()
    recent24 = rows.midx > endm - 24
    r = rows[recent24].assign(band=lambda d: age_band(d.t.to_numpy()))
    prep = r.groupby(["term", "band"]).agg(loan_months=("payoff", "size"), payoffs=("payoff", "sum")).reset_index()
    prep["monthly_prepay_rate"] = prep.payoffs / prep.loan_months
    alive_at_end = loans.index[(loans.exit_age.to_numpy() > last_obs) & (last_obs < loans.term_months.to_numpy())
                               & (last_obs >= 0)]
    return mult, int(rows.event[recent12].sum()), float(rows.h[recent12].sum()), prep, alive_at_end, last_obs


def future_hazard(port, Xl, params, start_age, months):
    """Model A hazard for months start_age+1 .. start_age+months (rectangular, loans x months)."""
    n = len(port)
    t = start_age[:, None] + np.arange(1, months + 1)[None, :]
    mask = t <= port.term_months.to_numpy()[:, None]
    rows = pd.DataFrame({"pos": np.repeat(np.arange(n), months), "t": t.ravel()})
    rows = rows[mask.ravel()]
    X, _ = design(rows, Xl, (port.term_months == 60).to_numpy())
    h = np.zeros(n * months)
    h[np.flatnonzero(mask.ravel())] = predict(X, params)
    return h.reshape(n, months), mask, t


def prepay_matrix(port, t, prep):
    lut = {(int(r.term), int(r.band)): r.monthly_prepay_rate for r in prep.itertuples()}
    term = np.broadcast_to(port.term_months.to_numpy()[:, None], t.shape)
    band = age_band(np.clip(t, 1, 60).ravel()).reshape(t.shape)
    q = np.zeros(t.shape)
    for (tm, b), v in lut.items():
        q[(term == tm) & (band == b)] = v
    return q


def main():
    loans, lgd_raw = load_inputs()
    end = window_end()
    params = np.load(CACHE / "s4_params_A.npy")
    lgd = lgd_by_grade(lgd_raw)
    lgd.round(4).to_csv(TABLES / "s5_lgd_by_grade.csv", index=False)
    lgd_map = dict(zip(lgd.grade, lgd.lgd))

    m_base, act12, exp12, prep, alive, last_obs = history(loans, end, params)
    prep.round(6).to_csv(TABLES / "s5_prepayment_rates.csv", index=False)
    if m_base >= ADVERSE:
        raise SystemExit(f"Baseline multiplier {m_base:.3f} is at or above the adverse one; re-specify the scenarios first.")
    scen = {"baseline": m_base, "adverse": ADVERSE, "severe": SEVERE}

    port = loans.loc[alive].reset_index(drop=True)
    age = last_obs[alive].astype(int)
    port["age_at_reporting"] = age
    port["ead_now"] = schedule_balance(port.funded_amnt, port.int_rate, port.term_months, age)
    port["lgd"] = port.grade.map(lgd_map).fillna(lgd_map["all"])
    Xl_all = port[[c for c in port.columns if c.startswith("woe_")]].to_numpy()

    res = {k: [] for k in ("baseline", "adverse", "severe", "severe_alt", "base_as_trained", "base_no_prepay",
                           "adverse_no_prepay", "severe_no_prepay", "orig")}
    for i in range(0, len(port), CHUNK):
        P = port.iloc[i:i + CHUNK]
        Xl = Xl_all[i:i + CHUNK]
        a = P.age_at_reporting.to_numpy()
        h, mask, t = future_hazard(P, Xl, params, a, H)
        q = prepay_matrix(P, t, prep)
        ead = schedule_balance(P.funded_amnt.to_numpy()[:, None], P.int_rate.to_numpy()[:, None],
                               P.term_months.to_numpy()[:, None], t - 1)
        r_m = P.int_rate.to_numpy() / 1200
        lg = P.lgd.to_numpy()
        for name, m in (("baseline", m_base), ("adverse", ADVERSE), ("severe", SEVERE), ("severe_alt", SEVERE_ALT),
                        ("base_as_trained", 1.0)):
            res[name].append(pd.DataFrame(ecl(scenario_hazard(h, m), q, mask, lg, ead, r_m)))
        for name, m in (("base_no_prepay", m_base), ("adverse_no_prepay", ADVERSE), ("severe_no_prepay", SEVERE)):
            res[name].append(pd.DataFrame(ecl(scenario_hazard(h, m), np.zeros_like(q), mask, lg, ead, r_m)))
        # origination 12-month PD (months 1-12, baseline multiplier, same prepayment), for the staging test
        h0, m0, t0 = future_hazard(P, Xl, params, np.zeros(len(P), int), 12)
        q0 = prepay_matrix(P, t0, prep)
        e0 = ecl(scenario_hazard(h0, m_base), q0, m0, lg, np.ones_like(h0), np.zeros(len(P)))
        res["orig"].append(pd.DataFrame({"pd_12m_orig": e0["pd_12m"]}))
    R = {k: pd.concat(v, ignore_index=True) for k, v in res.items()}

    risky_grade = port.grade.isin(list("CDEFG")).to_numpy()
    pd_ratio = R["baseline"].pd_12m.to_numpy() / R["orig"].pd_12m_orig.to_numpy()
    sicr = pd_ratio >= SICR_MULTIPLE
    port["stage"] = np.where(risky_grade | sicr, 2, 1)
    port["stage_reason"] = np.select([risky_grade & sicr, risky_grade, sicr], ["grade and PD rise", "grade C-G", "PD rise"], "")

    def staged(r, stage=None):
        s = port.stage.to_numpy() if stage is None else np.full(len(port), stage)
        return np.where(s == 2, r.ecl_life.to_numpy(), r.ecl_12m.to_numpy())

    for k in ("baseline", "adverse", "severe"):
        port[f"ecl_{k}"] = staged(R[k])
    port["ecl_weighted"] = weighted({k: port[f"ecl_{k}"] for k in WEIGHTS}, WEIGHTS)
    ead_total = port.ead_now.sum()

    # portfolio and scenario tables
    pf = port.groupby("stage").agg(loans=("loan_id", "size"), ead=("ead_now", "sum")).reset_index()
    pf["share_of_ead"] = pf.ead / ead_total
    reasons = port[port.stage == 2].stage_reason.value_counts().rename_axis("stage2_reason").reset_index(name="loans")
    pf.round(4).to_csv(TABLES / "s5_portfolio_by_stage.csv", index=False)
    reasons.to_csv(TABLES / "s5_stage2_reasons.csv", index=False)

    rows = []
    for k, m in scen.items():
        e = port[f"ecl_{k}"]
        rows.append(dict(scenario=k, multiplier=m, weight=WEIGHTS[k], ecl=e.sum(), ecl_pct_of_ead=100 * e.sum() / ead_total,
                         ecl_stage1=e[port.stage == 1].sum(), ecl_stage2=e[port.stage == 2].sum(),
                         pd_12m_mean=R[k].pd_12m.mean(), pd_life_mean=R[k].pd_life.mean()))
    rows.append(dict(scenario="weighted 60/30/10", multiplier=np.nan, weight=1.0, ecl=port.ecl_weighted.sum(),
                     ecl_pct_of_ead=100 * port.ecl_weighted.sum() / ead_total,
                     ecl_stage1=port.ecl_weighted[port.stage == 1].sum(), ecl_stage2=port.ecl_weighted[port.stage == 2].sum()))
    sc = pd.DataFrame(rows)
    sc.round(4).to_csv(TABLES / "s5_ecl_by_scenario.csv", index=False)

    ws = []
    for name, (wb, wa, wsv) in WEIGHT_SETS.items():
        e = wb * port.ecl_baseline + wa * port.ecl_adverse + wsv * port.ecl_severe
        ws.append(dict(weights_baseline_adverse_severe=name, ecl=e.sum(), ecl_pct_of_ead=100 * e.sum() / ead_total))
    ws = pd.DataFrame(ws)
    ws["change_vs_main_pct"] = 100 * (ws.ecl / ws.loc[ws.weights_baseline_adverse_severe == "60/30/10 (main)", "ecl"].iloc[0] - 1)
    ws.round(4).to_csv(TABLES / "s5_weight_sensitivity.csv", index=False)

    main_w = port.ecl_weighted.sum()

    def wsum(b, a, s):
        return (0.6 * b + 0.3 * a + 0.1 * s).sum()
    lg = port.lgd.to_numpy()
    sens = [dict(change="main: 60/30/10, prepayment on, LGD by grade, staging rule", ecl=main_w),
            dict(change="severe multiplier 1.55 instead of 1.69",
                 ecl=wsum(port.ecl_baseline, port.ecl_adverse, staged(R["severe_alt"]))),
            dict(change="baseline multiplier 1.0 (model as trained)",
                 ecl=wsum(staged(R["base_as_trained"]), port.ecl_adverse, port.ecl_severe)),
            dict(change="no prepayment", ecl=wsum(staged(R["base_no_prepay"]), staged(R["adverse_no_prepay"]),
                                                   staged(R["severe_no_prepay"]))),
            dict(change="LGD +10 points", ecl=main_w * 1.0 + (port.ecl_weighted * (np.minimum(lg + 0.1, 1) / lg - 1)).sum()),
            dict(change="LGD -10 points", ecl=main_w + (port.ecl_weighted * (np.maximum(lg - 0.1, 0) / lg - 1)).sum()),
            dict(change="every loan in stage 1 (12-month ECL only)",
                 ecl=wsum(*(staged(R[k], 1) for k in ("baseline", "adverse", "severe")))),
            dict(change="every loan in stage 2 (lifetime ECL)",
                 ecl=wsum(*(staged(R[k], 2) for k in ("baseline", "adverse", "severe"))))]
    sens = pd.DataFrame(sens)
    sens["ecl_pct_of_ead"] = 100 * sens.ecl / ead_total
    sens["change_vs_main_pct"] = 100 * (sens.ecl / main_w - 1)
    sens.round(4).to_csv(TABLES / "s5_sensitivity.csv", index=False)

    gs = port.groupby(["grade", "stage"]).agg(loans=("loan_id", "size"), ead=("ead_now", "sum"),
                                               ecl_baseline=("ecl_baseline", "sum"), ecl_weighted=("ecl_weighted", "sum")).reset_index()
    gs["coverage_baseline_pct"] = 100 * gs.ecl_baseline / gs.ead
    gs["coverage_weighted_pct"] = 100 * gs.ecl_weighted / gs.ead
    gs.round(4).to_csv(TABLES / "s5_ecl_by_grade_stage.csv", index=False)
    g = port.groupby("grade").agg(ead=("ead_now", "sum"), ecl_baseline=("ecl_baseline", "sum"),
                                   ecl_adverse=("ecl_adverse", "sum"), ecl_weighted=("ecl_weighted", "sum")).reset_index()
    g["extra_ecl_weighted_vs_baseline"] = g.ecl_weighted - g.ecl_baseline
    g["share_of_extra"] = g.extra_ecl_weighted_vs_baseline / g.extra_ecl_weighted_vs_baseline.sum()
    g.round(4).to_csv(TABLES / "s5_ecl_by_grade.csv", index=False)

    meta = pd.DataFrame([dict(item="reporting date (end of this month)", value=end),
                         dict(item="baseline multiplier (observed / predicted, 12 months to reporting date)", value=round(m_base, 4)),
                         dict(item="defaults observed in those 12 months (sample)", value=act12),
                         dict(item="defaults predicted by model A in those 12 months", value=round(exp12, 1)),
                         dict(item="portfolio loans (20% sample)", value=len(port)),
                         dict(item="portfolio exposure (20% sample)", value=round(ead_total, 0))])
    meta.to_csv(TABLES / "s5_meta.csv", index=False)
    chart(g, gs)
    print(meta.to_string(index=False)); print(pf.round(3).to_string(index=False)); print(reasons.to_string(index=False))
    print(sc.round(3).to_string(index=False)); print(ws.round(3).to_string(index=False)); print(sens.round(3).to_string(index=False))
    print(g.round(3).to_string(index=False)); print(lgd.round(3).to_string(index=False))


def chart(g, gs):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(g))
    cb = 100 * g.ecl_baseline / g.ead
    cw = 100 * g.ecl_weighted / g.ead
    ax.bar(x - 0.2, cb, 0.38, color=GREY, label="Baseline scenario")
    ax.bar(x + 0.2, cw, 0.38, color=ACCENT, label="Scenario-weighted (60/30/10)")
    for xi, v in zip(x, cw):
        ax.text(xi + 0.2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9, color=ACCENT)
    ax.set_xticks(x, [f"Grade {s}" for s in g.grade])
    ax.set_ylabel("ECL as % of exposure")
    ax.set_title("Expected credit loss by grade at 30 Sep 2018 (illustrative, not a real provision)")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    save(fig, FIGS / "s5_ecl_by_grade.png")


if __name__ == "__main__":
    main()
