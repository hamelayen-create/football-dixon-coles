import numpy as np
import pytest
from scipy.optimize import approx_fprime

from dc.backtest import (choose_bets, devig, flat_roi, kelly_fraction, log_loss, overround, pool, rps,
                         simulate_bankroll)
from dc.data import outcome
from dc.model import Params, fit, neg_loglik, outcome_probs, score_matrix, simulate, tau


def league(n=16, seasons=8, seed=0):
    rng = np.random.default_rng(seed)
    p = Params(rng.normal(0, 0.3, n), rng.normal(0, 0.3, n), 0.25, -0.12)
    p.attack -= p.attack.mean()
    p.defense -= p.defense.mean()
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j] * seasons
    h, a = map(np.array, zip(*pairs))
    hg, ag = simulate(p, h, a, rng)
    return p, h, a, hg, ag


def test_score_matrix_sums_to_one_for_any_rho():
    for rho in (-0.2, 0.0, 0.15):
        assert score_matrix(1.6, 0.9, rho, max_goals=25).sum() == pytest.approx(1.0, abs=1e-12)


def test_tau_only_touches_low_scores():
    assert tau(2, 0, 1.3, 1.1, -0.1) == 1.0
    assert tau(0, 0, 1.3, 1.1, -0.1) == pytest.approx(1 + 1.3 * 1.1 * 0.1)
    assert tau(1, 1, 1.3, 1.1, -0.1) == pytest.approx(1.1)


def test_negative_rho_adds_draws():
    assert outcome_probs(1.3, 1.1, -0.1)[0, 1] > outcome_probs(1.3, 1.1, 0.0)[0, 1]


def test_gradient_matches_finite_differences():
    p, h, a, hg, ag = league(n=8, seasons=2)
    rng = np.random.default_rng(1)
    w = rng.uniform(0.2, 1.0, len(h))
    prior_a = rng.normal(0, 0.1, 8)
    v = p.to_vector() + rng.normal(0, 0.05, 18)
    args = (8, h, a, hg.astype(float), ag.astype(float), w, 2.0, prior_a, 0.1)
    num = approx_fprime(v, lambda x: neg_loglik(x, *args)[0], 1e-7)
    ana = neg_loglik(v, *args)[1]
    assert np.max(np.abs(num - ana)) < 1e-3 * max(1.0, np.max(np.abs(ana)))


def test_fit_recovers_simulated_parameters():
    p, h, a, hg, ag = league()
    est = fit(16, h, a, hg, ag, ridge=0.0)
    ca, cd = est.attack.mean(), est.defense.mean()  # sans ridge, seul l'écart compte
    assert np.corrcoef(est.attack - ca, p.attack)[0, 1] > 0.95
    assert np.corrcoef(est.defense - cd, p.defense)[0, 1] > 0.95
    assert est.home + ca + cd == pytest.approx(0.25, abs=0.05)
    assert est.rho == pytest.approx(-0.12, abs=0.08)


def test_fixed_rho_is_poisson():
    p, h, a, hg, ag = league(n=8, seasons=3)
    assert fit(8, h, a, hg, ag, rho_free=False).rho == 0.0


def test_devig_and_overround():
    odds = np.array([[2.0, 3.4, 4.0]])
    q = devig(odds)
    assert q.sum() == pytest.approx(1.0)
    assert overround(odds)[0] == pytest.approx(1 / 2 + 1 / 3.4 + 1 / 4 - 1)
    assert q[0, 0] / q[0, 2] == pytest.approx(2.0)


def test_scores_reward_the_truth():
    y = np.array([0, 1, 2])
    perfect = np.eye(3)[y] * 0.98 + 0.01 / 1
    perfect /= perfect.sum(1, keepdims=True)
    flat = np.full((3, 3), 1 / 3)
    assert log_loss(perfect, y).mean() < log_loss(flat, y).mean()
    assert rps(np.eye(3)[y], y).sum() == 0
    # le RPS pénalise moins une erreur « voisine » (nul au lieu de domicile)
    assert rps(np.array([[0, 1.0, 0]]), np.array([0]))[0] < rps(np.array([[0, 0, 1.0]]), np.array([0]))[0]


def test_pool_endpoints():
    q = devig(np.array([[2.0, 3.4, 4.0]]))
    p = np.array([[0.4, 0.3, 0.3]])
    assert np.allclose(pool(q, p, 0.0), q)
    assert np.allclose(pool(q, p, 1.0), p)


def test_kelly_fraction_maximises_log_growth():
    p, o = 0.55, 2.1
    f = np.linspace(0, 0.5, 5001)
    g = p * np.log1p(f * (o - 1)) + (1 - p) * np.log1p(-f)
    assert kelly_fraction(p, o) == pytest.approx(f[np.argmax(g)], abs=1e-4)
    assert kelly_fraction(0.3, 2.0) == 0.0


def test_bets_only_with_positive_edge_and_fair_odds_give_zero_roi():
    rng = np.random.default_rng(4)
    n = 40_000
    p = rng.dirichlet([3, 2, 2], n)
    y = np.array([rng.choice(3, p=pp) for pp in p])
    fair = 1 / p
    pick, edge = choose_bets(p, fair * 0.95, 0.0)
    assert np.all(pick == -1)  # marge de 5 % : aucun pari rentable
    # cotes justes, probabilités vraies : rendement nul en moyenne
    res = flat_roi(p, fair * 1.0001, y)
    assert res["ci95"][0] < 0 < res["ci95"][1]
    path = simulate_bankroll(np.arange(n) // 10, p, fair * 1.05, y, 0.5)
    assert path[-1] > 1  # vrai avantage de 5 % : la bankroll croît


def test_outcome_codes():
    assert outcome(np.array([2, 1, 0]), np.array([1, 1, 3])).tolist() == [0, 1, 2]
