"""Prévision hors échantillon, comparaison aux cotes et paris de Kelly."""

from __future__ import annotations

import numpy as np

from .data import League, outcome
from .model import Params, fit, outcome_probs, rates

WINDOW_DAYS = 4 * 365
# Force typique d'une équipe promue (écart à la moyenne de sa ligue), estimée sur
# les saisons 2016-2019, avant la période de test : attaque −0,25, défense +0,13.
PROMOTED = (-0.25, 0.13)
NEWCOMER_DAYS = 400


def rolling_predict(lg: League, xi: float, mask: np.ndarray, ridge: float = 5.0,
                    window_days: int = WINDOW_DAYS, rho_free: bool = True) -> tuple[np.ndarray, list[tuple[int, Params]]]:
    """Prédit les matchs de `mask` semaine par semaine.

    Chaque lundi, le modèle est réajusté sur les matchs déjà joués (au plus
    `window_days` jours avant), pondérés par exp(−ξ · âge). Aucun match de la
    semaine prédite n'entre dans l'ajustement : la prévision est honnête.
    Une équipe qui n'a pas joué dans la ligue depuis `NEWCOMER_DAYS` jours (un
    promu) est tirée vers la force typique d'un promu plutôt que vers la moyenne.
    Renvoie les probabilités 1N2 (NaN hors masque) et les paramètres successifs.
    """
    n = len(lg.teams)
    probs = np.full((len(lg), 3), np.nan)
    week = (lg.day + 3) // 7  # semaines commençant le lundi (le 1er janvier 1970 était un jeudi)
    params = None
    history = []
    for wk in np.unique(week[mask]):
        t0 = wk * 7 - 3
        train = (lg.day < t0) & (lg.day >= t0 - window_days)
        w = np.exp(-xi * (t0 - lg.day[train]))
        recent = (lg.day < t0) & (lg.day >= t0 - NEWCOMER_DAYS)
        newcomer = ~np.isin(np.arange(n), np.r_[lg.home[recent], lg.away[recent]])
        prior_a = np.where(newcomer, PROMOTED[0], 0.0)
        prior_d = np.where(newcomer, PROMOTED[1], 0.0)
        params = fit(n, lg.home[train], lg.away[train], lg.hg[train], lg.ag[train], w, ridge, params, rho_free,
                     prior_a, prior_d)
        history.append((int(t0), params))
        target = mask & (week == wk)
        lam, mu = rates(params, lg.home[target], lg.away[target])
        probs[target] = outcome_probs(lam, mu, params.rho)
    return probs, history


def devig(odds: np.ndarray) -> np.ndarray:
    """Probabilités implicites, marge du bookmaker retirée proportionnellement."""
    inv = 1.0 / odds
    return inv / inv.sum(axis=-1, keepdims=True)


def overround(odds: np.ndarray) -> np.ndarray:
    return (1.0 / odds).sum(axis=-1) - 1.0


def pool(q: np.ndarray, p: np.ndarray, w: float) -> np.ndarray:
    """Mélange géométrique q^(1−w) · p^w, renormalisé (w = poids du modèle)."""
    r = np.exp((1 - w) * np.log(q) + w * np.log(p))
    return r / r.sum(axis=1, keepdims=True)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(p[np.arange(len(y)), y])


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score : tient compte de l'ordre domicile < nul < extérieur."""
    obs = np.zeros_like(p)
    obs[np.arange(len(y)), y] = 1.0
    c = np.cumsum(p, axis=1)[:, :2] - np.cumsum(obs, axis=1)[:, :2]
    return 0.5 * np.sum(c ** 2, axis=1)


def kelly_fraction(p: float, o: float) -> float:
    """Fraction de bankroll qui maximise E[log richesse] pour un pari à cote décimale o."""
    return max(0.0, (p * o - 1.0) / (o - 1.0))


def choose_bets(p: np.ndarray, odds: np.ndarray, min_edge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pour chaque match, l'issue d'espérance p·o − 1 maximale si elle dépasse min_edge.

    Renvoie (issue choisie ou −1, avantage estimé)."""
    ev = p * odds - 1.0
    ev = np.where(np.isfinite(ev), ev, -np.inf)
    k = np.argmax(ev, axis=1)
    e = ev[np.arange(len(k)), k]
    return np.where(e > min_edge, k, -1), e


def simulate_bankroll(day: np.ndarray, p: np.ndarray, odds: np.ndarray, y: np.ndarray,
                      fraction: float, min_edge: float = 0.0, flat: bool = False) -> np.ndarray:
    """Évolution de la bankroll (départ 1), pari par pari, dans l'ordre chronologique.

    Kelly fractionnaire : mise = fraction × f*, calculée sur la bankroll du début
    de journée (les matchs d'une même journée sont simultanés). Mise totale d'une
    journée plafonnée à 50 %. `flat` : mise fixe de `fraction` de la bankroll initiale.
    """
    pick, _ = choose_bets(p, odds, min_edge)
    bank = 1.0
    path = [bank]
    for d in np.unique(day):
        idx = np.where((day == d) & (pick >= 0))[0]
        if len(idx) == 0:
            continue
        k = pick[idx]
        o = odds[idx, k]
        if flat:
            stakes = np.full(len(idx), fraction)
        else:
            f = np.array([kelly_fraction(p[i, j], oo) for i, j, oo in zip(idx, k, o)])
            stakes = fraction * f * bank
            tot = stakes.sum()
            if tot > 0.5 * bank:
                stakes *= 0.5 * bank / tot
        for s, oo, win in zip(stakes, o, y[idx] == k):
            bank += s * (oo - 1.0) if win else -s
            path.append(bank)
        if bank <= 1e-9:
            break
    return np.array(path)


def flat_roi(p: np.ndarray, odds: np.ndarray, y: np.ndarray, min_edge: float = 0.0,
             n_boot: int = 2000, seed: int = 0) -> dict:
    """Rendement moyen d'une mise de 1 sur chaque pari choisi, avec intervalle bootstrap à 95 %."""
    pick, _ = choose_bets(p, odds, min_edge)
    idx = np.where(pick >= 0)[0]
    if len(idx) == 0:
        return {"n_bets": 0, "roi": float("nan"), "ci95": [float("nan")] * 2}
    k = pick[idx]
    ret = np.where(y[idx] == k, odds[idx, k] - 1.0, -1.0)
    rng = np.random.default_rng(seed)
    boot = rng.choice(ret, (n_boot, len(ret))).mean(axis=1)
    return {"n_bets": int(len(ret)), "roi": float(ret.mean()),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def results_of(lg: League) -> np.ndarray:
    return outcome(lg.hg, lg.ag)
