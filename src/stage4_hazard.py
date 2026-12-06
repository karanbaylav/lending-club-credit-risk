"""Stage 4: discrete-time hazard models for monthly default, with and without macro series.

Usage:  python -m src.stage4_hazard prepare   (loan sample, WoE features, cached)
        python -m src.stage4_hazard fit       (models A and B, evaluation tables, chart)
`make stage4` runs both."""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.db import FIGS, ROOT, TABLES, connect
from src.features import load_hazard_sample, load_model_frame
from src.hazard import MACRO, design, expand_loan_months, fit_logit, load_macro, predict
from src.stage3_scorecard import fit_binners, woe_frame
from src.style import ACCENT, GREY, INK, WARN, plt, save

CACHE = pathlib.Path(os.environ.get("LC_CACHE", ROOT / "data" / "clean" / "gbm_cache"))
LOANS = CACHE / "stage4_loans.parquet"


def window_end():
    con = connect(read_only=True)
    snap = con.execute("SELECT snapshot_month FROM snapshot").fetchone()[0]
    con.close()
    return (pd.Timestamp(snap) - pd.DateOffset(months=6)).strftime("%Y-%m-01")


def prepare():
    """Refit the v1 binners on the v1 training loans, then WoE-encode the 20% hazard sample."""
    cols = json.loads((TABLES / "s3_model_meta.json").read_text())["final_features"]
    tr = load_model_frame()
    tr = tr[tr.split == "train"]
    binners, _ = fit_binners(tr)
    s = load_hazard_sample()
    W = woe_frame(s, binners, cols)
    out = s[["loan_id", "issue_month", "issue_year", "bad", "obs_12m", "exit_age", "is_default", "term_months", "split"]].copy()
    out[[f"woe_{c}" for c in cols]] = W.to_numpy()
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(LOANS, index=False)
    print(f"prepared {len(out):,} sampled loans, features: {cols}")


def build(loans, end, macro, use_macro):
    rows = expand_loan_months(loans, end)
    Xl = loans[[c for c in loans.columns if c.startswith("woe_")]].to_numpy()
    X, names = design(rows, Xl, (loans.term_months == 60).to_numpy(), macro, use_macro)
    if use_macro:
        names = names + [c for c in loans.columns if c.startswith("woe_")] + MACRO
    else:
        names = names + [c for c in loans.columns if c.startswith("woe_")]
    return rows, X, names


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_model(X, y, names):
    beta, se, ll = fit_logit(X, y)
    z = beta / se
    coef = pd.DataFrame({"term": names, "coef": beta, "se": se, "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se,
                         "p_value": 2 * stats.norm.sf(np.abs(z))})
    return dict(params=beta, llf=ll, k=len(beta), aic=2 * len(beta) - 2 * ll), coef


def fit():
    loans = pd.read_parquet(LOANS)
    end = window_end()
    macro = load_macro()
    out = {}
    tr = loans[loans.split == "train"].reset_index(drop=True)
    for tag, use in (("A", False), ("B", True)):
        rows, X, names = build(tr, end, macro, use)
        m, coef = fit_model(X, rows.event.to_numpy(), names)
        del X
        coef.round(5).to_csv(TABLES / f"s4_coefficients_{tag}.csv", index=False)
        out[tag] = dict(m, names=names)
        np.save(CACHE / f"s4_params_{tag}.npy", m["params"])
    lr = 2 * (out["B"]["llf"] - out["A"]["llf"])
    df_ = out["B"]["k"] - out["A"]["k"]

    # score every split; expected (sum of hazards) vs actual defaults
    rows_all = []
    fit_rows = []
    for split in ("train", "validation", "test"):
        L = loans[loans.split == split].reset_index(drop=True)
        rA, XA, _ = build(L, end, macro, False)
        hA = predict(XA, out["A"]["params"])
        del XA
        _, XB, _ = build(L, end, macro, True)
        hB = predict(XB, out["B"]["params"])
        y = rA.event.to_numpy()
        fit_rows.append(dict(split=split, loans=len(L), loan_months=len(rA), defaults=int(y.sum()),
                             logloss_A=logloss(y, hA), logloss_B=logloss(y, hB)))
        r = rA.assign(hA=hA, hB=hB, issue_year=L.issue_year.to_numpy()[rA.pos], obs_12m=L.obs_12m.to_numpy()[rA.pos],
                      cal_year=(rA.midx // 12 + 2000), split=split)
        rows_all.append(r[["pos", "t", "event", "hA", "hB", "issue_year", "obs_12m", "cal_year", "split"]])
        del XB
    R = pd.concat(rows_all, ignore_index=True)

    sample = pd.DataFrame(fit_rows)
    sample.round(6).to_csv(TABLES / "s4_fit_by_split.csv", index=False)
    summary = pd.DataFrame([
        dict(item="observation window ends", value=end),
        dict(item="likelihood-ratio statistic, B vs A (train)", value=round(lr, 2)),
        dict(item="degrees of freedom", value=df_),
        dict(item="p-value", value=float(stats.chi2.sf(lr, df_))),
        dict(item="AIC model A", value=round(out["A"]["aic"], 1)),
        dict(item="AIC model B", value=round(out["B"]["aic"], 1)),
    ])
    summary.to_csv(TABLES / "s4_lr_test.csv", index=False)

    # (1) first 12 months of each loan, by issue year, loans with a known 12-month outcome
    f12 = R[(R.t <= 12) & R.obs_12m]
    n_loans = loans[loans.obs_12m].groupby("issue_year").size()
    iy = f12.groupby(["issue_year", "split"]).agg(actual=("event", "sum"), expected_A=("hA", "sum"),
                                                  expected_B=("hB", "sum")).reset_index()
    iy["loans"] = iy.issue_year.map(n_loans)
    for c in ("actual", "expected_A", "expected_B"):
        iy[c.replace("actual", "observed").replace("expected", "predicted") + "_12m_rate"] = iy[c] / iy.loans
    iy["obs_over_pred_A"] = iy.actual / iy.expected_A
    iy["obs_over_pred_B"] = iy.actual / iy.expected_B
    sc = pd.read_csv(TABLES / "s3_calibration_by_year.csv")[["issue_year", "observed", "predicted_scorecard"]]
    sc["obs_over_pred_scorecard_v1"] = sc.observed / sc.predicted_scorecard
    iy = iy.merge(sc[["issue_year", "obs_over_pred_scorecard_v1"]], on="issue_year", how="left")
    iy.round(5).to_csv(TABLES / "s4_by_issue_year.csv", index=False)

    # (2) calendar year of the row, all loan-months in the sample
    cy = R.groupby("cal_year").agg(loan_months=("event", "size"), actual=("event", "sum"),
                                   expected_A=("hA", "sum"), expected_B=("hB", "sum")).reset_index()
    cy["obs_over_pred_A"] = cy.actual / cy.expected_A
    cy["obs_over_pred_B"] = cy.actual / cy.expected_B
    cy["share_rows_from_train_vintages"] = R.assign(tr_=R.split == "train").groupby("cal_year").tr_.mean().to_numpy()
    m_ = load_macro().reset_index()
    m_["cal_year"] = m_.midx // 12 + 2000
    cy = cy.merge(m_.groupby("cal_year")[MACRO].mean().round(2).reset_index(), on="cal_year", how="left")
    cy.round(5).to_csv(TABLES / "s4_by_calendar_year.csv", index=False)

    chart(iy, cy)
    print(sample.round(5).to_string(index=False))
    print(summary.to_string(index=False))
    print(iy[["issue_year", "split", "loans", "obs_over_pred_scorecard_v1", "obs_over_pred_A", "obs_over_pred_B"]].round(3).to_string(index=False))
    print(cy.round(3).to_string(index=False))


def chart(iy, cy):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.plot(iy.issue_year, iy.obs_over_pred_scorecard_v1, marker="o", color=GREY, label="v1 scorecard")
    ax.plot(iy.issue_year, iy.obs_over_pred_A, marker="o", color=ACCENT, label="Hazard model A (no macro)")
    ax.plot(iy.issue_year, iy.obs_over_pred_B, marker="s", color=WARN, label="Hazard model B (+ unemployment, T-bill)")
    for s, c in (("validation", "#EEF3FA"), ("test", "#FBEFE8")):
        yrs = iy.issue_year[iy.split == s]
        if len(yrs):
            ax.axvspan(yrs.min() - 0.5, yrs.max() + 0.5, color=c, lw=0, zorder=0)
    ax.set_xticks(iy.issue_year)
    ax.set_ylabel("Observed ÷ predicted defaults")
    ax.set_title("First 12 months of each loan, by issue year")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    small = iy[iy.loans < 1000]
    if len(small):
        ax.text(small.issue_year.max() + 0.2, ax.get_ylim()[1] * 0.98, "fewer than 1,000\nsampled loans:\nnoisy", fontsize=8.5,
                color=GREY, va="top")
    ax = axes[1]
    cy = cy[cy.loan_months >= 1000]
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.plot(cy.cal_year, cy.obs_over_pred_A, marker="o", color=ACCENT, label="Model A (no macro)")
    ax.plot(cy.cal_year, cy.obs_over_pred_B, marker="s", color=WARN, label="Model B (+ macro)")
    ax2 = ax.twinx()
    ax2.plot(cy.cal_year, cy.unrate, color=INK, lw=1, ls=":", label="Unemployment rate (right)")
    ax2.set_ylabel("Unemployment rate, %", color=INK)
    ax2.grid(False)
    ax.set_xticks(cy.cal_year)
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("All loan-months, by calendar year (years with 1,000+)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, FIGS / "s4_obs_vs_pred_by_year.png")


def stability():
    """Refit model B without the crisis rows (calendar 2008-2010) and dropping one calendar year
    of training rows at a time. Also one diagnostic: model B plus a linear issue-year trend, to see
    whether the macro coefficients survive a control for vintage drift (not a forecasting model)."""
    loans = pd.read_parquet(LOANS)
    end = window_end()
    macro = load_macro()
    tr = loans[loans.split == "train"].reset_index(drop=True)
    te = loans[(loans.split == "test")].reset_index(drop=True)
    rows, X, names = build(tr, end, macro, True)
    y = rows.event.to_numpy()
    cal = rows.midx.to_numpy() // 12 + 2000
    rt, Xt, _ = build(te, end, macro, True)
    yt = rt.event.to_numpy()
    first12 = (rt.t.to_numpy() <= 12) & te.obs_12m.to_numpy()[rt.pos]
    iu, ib = names.index("unrate"), names.index("tb3ms")

    def record(label, keep, extra=None):
        Xk = X[keep] if extra is None else np.column_stack([X[keep], extra[keep]]).astype(np.float32)
        beta, se, _ = fit_logit(Xk, y[keep])
        r = dict(variant=label, train_rows=int(keep.sum()), train_defaults=int(y[keep].sum()))
        for nm, j in (("unrate", iu), ("tb3ms", ib)):
            r.update({f"{nm}_coef": beta[j], f"{nm}_ci_low": beta[j] - 1.96 * se[j], f"{nm}_ci_high": beta[j] + 1.96 * se[j]})
        if extra is None:
            h = predict(Xt, beta)
            r.update(test_logloss=logloss(yt, h), test_first12_obs_over_pred=yt[first12].sum() / h[first12].sum())
        return r

    out = [record("main model B (all training rows)", np.ones(len(y), bool)),
           record("without crisis rows (calendar 2008-2010)", ~np.isin(cal, [2008, 2009, 2010]))]
    for yr in sorted(np.unique(cal)):
        out.append(record(f"drop calendar {yr}", cal != yr))
    trend = (tr.issue_year.to_numpy()[rows.pos] - 2014).astype(np.float32)[:, None]
    out.append(record("diagnostic: + linear issue-year trend", np.ones(len(y), bool), extra=trend))
    s = pd.DataFrame(out)
    s.round(5).to_csv(TABLES / "s4_stability.csv", index=False)

    # term check: the term WoE takes only two values, so with age x 60-month terms in the model its
    # coefficient is the 60-month effect in months 1-3 only; the total 60-month effect by age band adds the interaction
    rA, XA, nA = build(tr, end, macro, False)
    yA = rA.event.to_numpy()
    it = nA.index("woe_term_months")
    inter = [i for i, n in enumerate(nA) if n.endswith("_x_60m")]
    bA, seA, _ = fit_logit(XA, yA)
    keep = [i for i in range(len(nA)) if i not in inter]
    bN, seN, _ = fit_logit(XA[:, keep], yA)
    w = np.sort(tr.woe_term_months.unique())                     # [36-month WoE, 60-month WoE]
    gap = float(w[-1] - w[0])
    tc = [dict(model="model A without age x term terms", band="all ages", term_woe_coef=bN[keep.index(it)],
               term_woe_se=seN[keep.index(it)], effect_60m_vs_36m_logodds=bN[keep.index(it)] * gap)]
    tc.append(dict(model="model A (main)", band="age 1-3", term_woe_coef=bA[it], term_woe_se=seA[it],
                   effect_60m_vs_36m_logodds=bA[it] * gap))
    for i in inter:
        tc.append(dict(model="model A (main)", band=nA[i].replace("_x_60m", "").replace("age_", "age ").replace("_", "-"),
                       term_woe_coef=bA[it], term_woe_se=seA[it], effect_60m_vs_36m_logodds=bA[it] * gap + bA[i]))
    pd.DataFrame(tc).round(4).to_csv(TABLES / "s4_term_check.csv", index=False)
    del XA

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    yy = np.arange(len(s))[::-1]
    for ax, nm, title in ((axes[0], "unrate", "Unemployment rate"), (axes[1], "tb3ms", "3-month T-bill rate")):
        ax.axvline(0, color=INK, lw=0.8)
        ax.errorbar(s[f"{nm}_coef"], yy, xerr=[s[f"{nm}_coef"] - s[f"{nm}_ci_low"], s[f"{nm}_ci_high"] - s[f"{nm}_coef"]],
                    fmt="o", color=ACCENT, ecolor=GREY, capsize=3)
        ax.set_title(f"{title}: coefficient, 95% CI")
        ax.set_xlabel("Change in log-odds of monthly default per percentage point")
    axes[0].set_yticks(yy, s.variant)
    save(fig, FIGS / "s4_macro_stability.png")
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    {"prepare": prepare, "fit": fit, "stability": stability}[sys.argv[1]]()
