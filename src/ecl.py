"""Stage 5 ECL engine: amortisation, survival with prepayment, marginal PD, discounted ECL.

ECL = sum_t  marginal PD_t x LGD x EAD_t x DF_t   (ASSUMPTIONS.md, Stage 5)
  marginal PD_t = h_t x S_(t-1),  S_t = prod_(s<=t) (1 - h_s - q_s)
where h is the monthly default hazard (after the scenario multiplier) and q the monthly
prepayment rate. Inputs are rectangular arrays (loans x months ahead) with a mask for the
months that exist before maturity."""
import numpy as np


def schedule_balance(principal, annual_rate_pct, term, k):
    """Scheduled outstanding principal after k level payments (k = 0 gives the principal)."""
    p = np.asarray(principal, float)
    r = np.asarray(annual_rate_pct, float) / 1200.0
    n = np.asarray(term, float)
    k = np.clip(np.asarray(k, float), 0, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1 + r) ** n
        bal = p * (g - (1 + r) ** k) / (g - 1)
    flat = p * (1 - k / n)                                   # zero-rate limit
    return np.where(r > 1e-12, bal, flat)


def scenario_hazard(h, multiplier):
    """Scenario hazard: the model hazard times a multiplier, capped at 1."""
    return np.minimum(1.0, np.asarray(h, float) * multiplier)


def ecl(h, q, mask, lgd, ead, monthly_rate):
    """Discounted expected credit loss per loan.

    h, q, ead : (loans x months) default hazard, prepayment rate, exposure at the start of the month
    mask      : (loans x months) True for months before maturity
    lgd       : (loans,) loss given default
    monthly_rate : (loans,) discount rate per month (the loan's own rate / 12)
    Returns dict of per-loan arrays: ecl_12m, ecl_life, pd_12m, pd_life."""
    h = np.where(mask, h, 0.0)
    q = np.where(mask, q, 0.0)
    step = np.clip(1.0 - h - q, 0.0, 1.0)
    S_prev = np.cumprod(np.hstack([np.ones((len(h), 1)), step[:, :-1]]), axis=1)
    mpd = h * S_prev
    t = np.arange(1, h.shape[1] + 1)
    df = (1.0 + np.asarray(monthly_rate, float)[:, None]) ** (-t[None, :])
    loss = mpd * np.asarray(lgd, float)[:, None] * np.where(mask, ead, 0.0) * df
    first12 = t <= 12
    return {"ecl_12m": loss[:, first12].sum(1), "ecl_life": loss.sum(1),
            "pd_12m": mpd[:, first12].sum(1), "pd_life": mpd.sum(1)}


def weighted(values_by_scenario, weights):
    """Probability-weighted ECL: compute ECL per scenario first, then weight (never average PDs first)."""
    w = np.asarray(list(weights.values()), float)
    w = w / w.sum()
    return sum(wi * np.asarray(values_by_scenario[k]) for wi, k in zip(w, weights))
