"""ECL engine: amortisation, survival, discounting, scenario weighting."""
import numpy as np

from src.ecl import ecl, scenario_hazard, schedule_balance, weighted


def test_schedule_balance_ends():
    assert np.isclose(schedule_balance(10_000, 12, 36, 0), 10_000)
    assert np.isclose(schedule_balance(10_000, 12, 36, 36), 0, atol=1e-6)
    assert np.isclose(schedule_balance(1200, 0, 12, 6), 600)          # zero-rate limit


def test_schedule_balance_matches_amortisation():
    p, r, n = 10_000, 12.0, 36
    inst = p * (r / 1200) / (1 - (1 + r / 1200) ** -n)
    bal = p
    for _ in range(10):
        bal = bal * (1 + r / 1200) - inst
    assert np.isclose(schedule_balance(p, r, n, 10), bal)


def test_constant_hazard_closed_form():
    h, T, lgd, ead = 0.01, 24, 0.8, 1000.0
    out = ecl(np.full((1, T), h), np.zeros((1, T)), np.ones((1, T), bool), [lgd], np.full((1, T), ead), [0.0])
    assert np.isclose(out["pd_life"][0], 1 - (1 - h) ** T)
    assert np.isclose(out["ecl_life"][0], lgd * ead * (1 - (1 - h) ** T))
    assert np.isclose(out["pd_12m"][0], 1 - (1 - h) ** 12)


def test_prepayment_and_discounting_lower_ecl():
    T = 24
    base = ecl(np.full((1, T), 0.01), np.zeros((1, T)), np.ones((1, T), bool), [0.8], np.full((1, T), 1000.0), [0.0])
    prep = ecl(np.full((1, T), 0.01), np.full((1, T), 0.02), np.ones((1, T), bool), [0.8], np.full((1, T), 1000.0), [0.0])
    disc = ecl(np.full((1, T), 0.01), np.zeros((1, T)), np.ones((1, T), bool), [0.8], np.full((1, T), 1000.0), [0.01])
    assert prep["ecl_life"][0] < base["ecl_life"][0] and disc["ecl_life"][0] < base["ecl_life"][0]


def test_mask_stops_at_maturity():
    mask = np.array([[True] * 6 + [False] * 6])
    out = ecl(np.full((1, 12), 0.05), np.zeros((1, 12)), mask, [1.0], np.full((1, 12), 100.0), [0.0])
    assert np.isclose(out["pd_life"][0], 1 - 0.95 ** 6)


def test_multiplier_capped():
    assert scenario_hazard([0.5, 0.9], 2.0).max() == 1.0


def test_weight_ecl_not_pds():
    """Weighting scenario ECLs differs from running ECL on the weighted hazard (non-linear)."""
    T, q = 36, np.full((1, 36), 0.03)
    h0 = np.full((1, 36), 0.01)
    args = dict(q=q, mask=np.ones((1, T), bool), lgd=[0.8], ead=np.full((1, T), 1000.0), monthly_rate=[0.01])
    e = {s: ecl(scenario_hazard(h0, m), **args)["ecl_life"] for s, m in (("b", 1.0), ("s", 3.0))}
    w = weighted(e, {"b": 0.5, "s": 0.5})[0]
    avg_pd = ecl(scenario_hazard(h0, 2.0), **args)["ecl_life"][0]
    assert not np.isclose(w, avg_pd)
