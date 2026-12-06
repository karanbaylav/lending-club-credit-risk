"""Stage 4 building blocks: loan-month expansion, macro alignment, design matrix.

Rules (ASSUMPTIONS.md, Stage 4): one row per loan per month at risk; event in the default
month; payoff and the end of the observation window censor; macro series matched to the
calendar month of each row."""
import numpy as np
import pandas as pd

from src.db import RAW

AGE_BANDS = [(1, 3), (4, 6), (7, 9), (10, 12), (13, 18), (19, 24), (25, 36), (37, 48), (49, 60)]
MACRO = ["unrate", "tb3ms"]


def month_index(dates):
    """Months since January 2000 (integer), for any datetime-like input."""
    d = pd.to_datetime(pd.Series(dates))
    return (d.dt.year * 12 + d.dt.month - 1 - 2000 * 12).to_numpy()


def load_macro():
    """Monthly UNRATE and TB3MS as a frame indexed by month_index."""
    u = pd.read_csv(RAW / "UNRATE.csv")
    b = pd.read_csv(RAW / "TB3MS.csv")
    m = u.merge(b, on="observation_date", how="inner")
    m.columns = ["date", "unrate", "tb3ms"]
    m["midx"] = month_index(m.date)
    return m.set_index("midx")[MACRO]


def expand_loan_months(loans, window_end):
    """loans: DataFrame with loan_id, issue_month, exit_age, is_default.
    Returns one row per loan-month at risk: loan position `pos`, age `t` (1..T),
    calendar month index `midx`, and `event`."""
    issue = month_index(loans.issue_month)
    end = int(month_index([window_end])[0])
    last_obs = end - issue                                   # last age whose calendar month is inside the window
    exit_age = loans.exit_age.to_numpy().astype(int)
    T = np.clip(np.minimum(exit_age, last_obs), 0, None)
    pos = np.repeat(np.arange(len(loans)), T)
    starts = np.repeat(np.cumsum(T) - T, T)
    t = np.arange(T.sum()) - starts + 1
    midx = issue[pos] + t
    is_def = loans.is_default.to_numpy().astype(bool)
    event = (is_def[pos]) & (t == exit_age[pos]) & (exit_age[pos] <= last_obs[pos])
    return pd.DataFrame({"pos": pos, "t": t.astype(np.int16), "midx": midx, "event": event.astype(np.int8)})


def age_band(t):
    t = np.asarray(t)
    out = np.zeros(len(t), dtype=np.int8)
    for i, (lo, hi) in enumerate(AGE_BANDS):
        out[(t >= lo) & (t <= hi)] = i
    return out


def design(rows, loan_X, term60, macro=None, use_macro=False):
    """Design matrix (float32, preallocated to keep memory low) for the hazard logit.
    loan_X: per-loan WoE features (loans x k)."""
    band = age_band(rows.t.to_numpy())
    pos = rows.pos.to_numpy()
    nb = len(AGE_BANDS) - 1
    inter = [i for i in range(1, len(AGE_BANDS)) if AGE_BANDS[i][1] <= 36]   # bands past 36 months exist only for 60-month loans
    k = 1 + nb + len(inter) + loan_X.shape[1] + (len(MACRO) if use_macro else 0)
    X = np.empty((len(rows), k), dtype=np.float32)
    X[:, 0] = 1.0
    names = ["const"]
    t60 = term60[pos]
    for i in range(1, len(AGE_BANDS)):
        X[:, i] = band == i
    for j, i in enumerate(inter):
        X[:, 1 + nb + j] = (band == i) & t60
    names += [f"age_{lo}_{hi}" for lo, hi in AGE_BANDS[1:]]
    names += [f"age_{AGE_BANDS[i][0]}_{AGE_BANDS[i][1]}_x_60m" for i in inter]
    c0 = 1 + nb + len(inter)
    X[:, c0:c0 + loan_X.shape[1]] = loan_X[pos]
    if use_macro:
        X[:, c0 + loan_X.shape[1]:] = macro.reindex(rows.midx.to_numpy()).to_numpy()
    return X, names


def fit_logit(X, y, maxiter=30, tol=1e-8, chunk=400_000):
    """Newton-Raphson logistic regression accumulated in chunks (memory-light).
    Returns params, standard errors and log-likelihood."""
    y = np.asarray(y, dtype=np.float64)
    k = X.shape[1]
    beta = np.zeros(k)
    beta[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(maxiter):
        g, H, ll = np.zeros(k), np.zeros((k, k)), 0.0
        for i in range(0, len(y), chunk):
            Xc = X[i:i + chunk].astype(np.float64)
            yc = y[i:i + chunk]
            p = 1 / (1 + np.exp(-(Xc @ beta)))
            g += Xc.T @ (yc - p)
            H += (Xc * (p * (1 - p))[:, None]).T @ Xc
            ll += np.sum(yc * np.log(p + 1e-300) + (1 - yc) * np.log(1 - p + 1e-300))
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    cov = np.linalg.inv(H)
    return beta, np.sqrt(np.diag(cov)), ll


def predict(X, beta, chunk=1_000_000):
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = 1 / (1 + np.exp(-(X[i:i + chunk].astype(np.float64) @ beta)))
    return out
