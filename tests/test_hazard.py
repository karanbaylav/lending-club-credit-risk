"""Loan-month reshaping: censoring at payoff and at the window end, event in the default month."""
import pandas as pd

from src.hazard import age_band, expand_loan_months


def loans():
    return pd.DataFrame({
        "loan_id": [1, 2, 3, 4],
        "issue_month": pd.to_datetime(["2016-01-01", "2016-01-01", "2018-06-01", "2018-06-01"]),
        "exit_age": [5, 10, 9, 2],          # default m5; paid m10; open (age 9 at a Mar-2019 snapshot); default m2
        "is_default": [True, False, False, True],
    })


def test_rows_and_events():
    r = expand_loan_months(loans(), "2018-09-01")
    n = r.groupby("pos").size().to_dict()
    assert n == {0: 5, 1: 10, 2: 3, 3: 2}      # loan 3: window ends Sep 2018 = age 3
    ev = r[r.event == 1]
    assert list(zip(ev.pos, ev.t)) == [(0, 5), (3, 2)]
    assert r[r.pos == 1].event.sum() == 0        # payoff month is censored, not a default


def test_default_after_window_is_censored():
    l = pd.DataFrame({"loan_id": [9], "issue_month": pd.to_datetime(["2018-06-01"]), "exit_age": [5], "is_default": [True]})
    r = expand_loan_months(l, "2018-09-01")
    assert len(r) == 3 and r.event.sum() == 0


def test_calendar_month_of_row():
    r = expand_loan_months(loans().iloc[:1], "2018-09-01")
    assert r.midx.iloc[0] == (2016 - 2000) * 12 + 1   # Feb 2016: first payment month


def test_age_bands():
    assert list(age_band([1, 3, 4, 12, 13, 60])) == [0, 0, 1, 3, 4, 8]


def test_chunked_logit_matches_statsmodels():
    import numpy as np
    import statsmodels.api as sm

    from src.hazard import fit_logit
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(5000), rng.normal(size=(5000, 2))]).astype(np.float32)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(-2 + 0.8 * X[:, 1] - 0.5 * X[:, 2])))).astype(float)
    b, se, ll = fit_logit(X, y, chunk=700)
    m = sm.Logit(y, X.astype(float)).fit(disp=0)
    assert np.allclose(b, m.params, atol=1e-6) and np.allclose(se, m.bse, rtol=1e-4) and abs(ll - m.llf) < 1e-4
