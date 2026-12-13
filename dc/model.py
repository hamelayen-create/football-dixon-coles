"""Modèle de Dixon et Coles (1997) pour les scores de football.

Buts du domicile X ~ Poisson(λ), de l'extérieur Y ~ Poisson(μ), avec

    log λ = γ + attaque[dom] + defense[ext]
    log μ =     attaque[ext] + defense[dom]

(γ : avantage du terrain ; une défense positive concède plus que la moyenne).
Dixon et Coles corrigent l'indépendance pour les petits scores :

    P(X=x, Y=y) = τ(x, y) · Pois(x; λ) · Pois(y; μ)

    τ(0,0) = 1 − λμρ    τ(0,1) = 1 + λρ    τ(1,0) = 1 + μρ    τ(1,1) = 1 − ρ

et τ = 1 ailleurs. La somme reste égale à 1 pour tout ρ (les corrections se
compensent). Avec ρ < 0, les nuls 0-0 et 1-1 deviennent plus fréquents.

Les matchs anciens comptent moins : poids exp(−ξ · âge en jours).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOALS = 10
RHO_BOUND = 0.25


@dataclass
class Params:
    attack: np.ndarray
    defense: np.ndarray
    home: float
    rho: float

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.attack, self.defense, [self.home, self.rho]])

    @classmethod
    def from_vector(cls, v: np.ndarray, n: int) -> "Params":
        return cls(v[:n].copy(), v[n:2 * n].copy(), float(v[2 * n]), float(v[2 * n + 1]))


def rates(p: Params, home: np.ndarray, away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lam = np.exp(p.home + p.attack[home] + p.defense[away])
    mu = np.exp(p.attack[away] + p.defense[home])
    return lam, mu


def tau(x, y, lam, mu, rho):
    """Facteur de correction de Dixon-Coles (vectorisé)."""
    x, y = np.asarray(x), np.asarray(y)
    t = np.ones(np.broadcast(x, y, lam, mu).shape)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def neg_loglik(v: np.ndarray, n: int, home, away, hg, ag, w, ridge: float,
               prior_a=0.0, prior_d=0.0) -> tuple[float, np.ndarray]:
    """− log-vraisemblance pondérée (+ pénalité ridge vers l'a priori) et son gradient exact."""
    p = Params.from_vector(v, n)
    lam, mu = rates(p, home, away)
    rho = p.rho

    # facteur τ et ses dérivées par rapport à log λ, log μ et ρ
    t = np.ones_like(lam)
    t_l = np.zeros_like(lam)
    t_m = np.zeros_like(lam)
    t_r = np.zeros_like(lam)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)
    lm = lam * mu
    t[m00] = 1 - lm[m00] * rho
    t_l[m00] = t_m[m00] = -lm[m00] * rho
    t_r[m00] = -lm[m00]
    t[m01] = 1 + lam[m01] * rho
    t_l[m01] = lam[m01] * rho
    t_r[m01] = lam[m01]
    t[m10] = 1 + mu[m10] * rho
    t_m[m10] = mu[m10] * rho
    t_r[m10] = mu[m10]
    t[m11] = 1 - rho
    t_r[m11] = -1.0
    t = np.maximum(t, 1e-12)

    ll = (hg * np.log(lam) - lam - gammaln(hg + 1)
          + ag * np.log(mu) - mu - gammaln(ag + 1)
          + np.log(t))
    da, dd = p.attack - prior_a, p.defense - prior_d
    nll = -np.sum(w * ll) + 0.5 * ridge * (np.sum(da ** 2) + np.sum(dd ** 2))

    g_lam = w * (hg - lam + t_l / t)  # d ll / d log λ
    g_mu = w * (ag - mu + t_m / t)
    grad = np.zeros_like(v)
    ga = grad[:n]
    gd = grad[n:2 * n]
    np.add.at(ga, home, g_lam)
    np.add.at(gd, away, g_lam)
    np.add.at(ga, away, g_mu)
    np.add.at(gd, home, g_mu)
    grad[2 * n] = g_lam.sum()
    grad[2 * n + 1] = np.sum(w * t_r / t)
    grad = -grad
    grad[:n] += ridge * da
    grad[n:2 * n] += ridge * dd
    return nll, grad


def fit(n_teams: int, home, away, hg, ag, w=None, ridge: float = 1.0, x0: Params | None = None,
        rho_free: bool = True, prior_a=0.0, prior_d=0.0) -> Params:
    """Maximum de vraisemblance (pénalisée) par L-BFGS-B.

    La pénalité ridge (un a priori gaussien, centré par défaut sur l'équipe
    moyenne, ou sur `prior_a`, `prior_d` équipe par équipe) rend le modèle
    identifiable et stabilise les équipes qui ont peu joué.
    `rho_free=False` impose ρ = 0 : modèle de Poisson indépendant (Maher, 1982).
    """
    home, away = np.asarray(home), np.asarray(away)
    hg, ag = np.asarray(hg, float), np.asarray(ag, float)
    w = np.ones(len(hg)) if w is None else np.asarray(w, float)
    if x0 is None:
        x0 = Params(np.zeros(n_teams), np.zeros(n_teams), 0.25, -0.05)
    rb = (-RHO_BOUND, RHO_BOUND) if rho_free else (0.0, 0.0)
    if not rho_free:
        x0 = Params(x0.attack, x0.defense, x0.home, 0.0)
    bounds = [(None, None)] * (2 * n_teams) + [(None, None), rb]
    res = minimize(neg_loglik, x0.to_vector(), args=(n_teams, home, away, hg, ag, w, ridge, prior_a, prior_d),
                   jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
    return Params.from_vector(res.x, n_teams)


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """P(X = i, Y = j) pour 0 ≤ i, j ≤ max_goals."""
    k = np.arange(max_goals + 1)
    px = np.exp(k * np.log(lam) - lam - gammaln(k + 1))
    py = np.exp(k * np.log(mu) - mu - gammaln(k + 1))
    m = np.outer(px, py)
    m[:2, :2] *= tau(k[:2, None], k[None, :2], lam, mu, rho)
    return m


def outcome_probs(lam, mu, rho) -> np.ndarray:
    """Probabilités (victoire domicile, nul, victoire extérieur), shape (n, 3)."""
    lam, mu = np.atleast_1d(lam), np.atleast_1d(mu)
    out = np.empty((len(lam), 3))
    for i, (l, m) in enumerate(zip(lam, mu)):
        s = score_matrix(l, m, rho)
        out[i] = np.tril(s, -1).sum(), np.trace(s), np.triu(s, 1).sum()
    return out / out.sum(axis=1, keepdims=True)


def simulate(p: Params, home, away, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Tire des scores selon le modèle complet (correction τ comprise)."""
    lam, mu = rates(p, np.asarray(home), np.asarray(away))
    hg = np.empty(len(lam), int)
    ag = np.empty(len(lam), int)
    for i, (l, m) in enumerate(zip(lam, mu)):
        s = score_matrix(l, m, p.rho).ravel()
        k = rng.choice(s.size, p=s / s.sum())
        hg[i], ag[i] = divmod(k, MAX_GOALS + 1)
    return hg, ag
