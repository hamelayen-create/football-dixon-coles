"""Toutes les expériences : python run_all.py  ->  figures/ et results.json.

Découpage temporel :
  2015-2017  apprentissage seulement (historique des premières prévisions)
  2017-2019  validation : choix de la décroissance temporelle ξ et du poids du mélange
  2019-2027  test : prévisions et paris, jamais regardés pendant les réglages
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dc.backtest import (devig, flat_roi, log_loss, overround, pool, rolling_predict, rps,
                         results_of, simulate_bankroll, choose_bets)
from dc.data import load
from dc.model import fit, neg_loglik, score_matrix, rates

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})

VALIDATION = ("2017-2018", "2018-2019")
TEST = tuple(f"{y}-{y + 1}" for y in range(2019, 2027))
RIDGE = 5.0
XI_GRID = (0.0, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.006)
LEAGUE_COLORS = {"Ligue 1": "#2b6cb0", "Premier League": "#c53030"}
OUTCOMES = ("domicile", "nul", "extérieur")


def home_advantage(leagues) -> dict:
    """γ saison par saison (ajustement sans décroissance), écart-type par la hessienne."""
    out = {}
    for name, lg in leagues.items():
        n = len(lg.teams)
        rows = []
        for s in np.unique(lg.season):
            m = lg.season == s
            if m.sum() < 250:
                continue  # saison en cours, trop courte
            args = (n, lg.home[m], lg.away[m], lg.hg[m].astype(float), lg.ag[m].astype(float),
                    np.ones(m.sum()), 0.5)
            p = fit(n, *args[1:5], w=args[5], ridge=0.5)
            v = p.to_vector()
            eps = 1e-5
            hess = np.array([(neg_loglik(v + eps * e, *args)[1] - neg_loglik(v - eps * e, *args)[1]) / (2 * eps)
                             for e in np.eye(len(v))])
            se = np.sqrt(np.diag(np.linalg.pinv(hess)))
            rows.append({"saison": s, "gamma": p.home, "se": float(se[2 * n]), "rho": p.rho,
                         "rho_se": float(se[-1]), "buts_par_match": float((lg.hg[m] + lg.ag[m]).mean())})
        out[name] = rows

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (name, rows) in enumerate(out.items()):
        x = np.arange(len(rows)) + (k - 0.5) * 0.18
        g = np.array([r["gamma"] for r in rows])
        se = np.array([r["se"] for r in rows])
        ax.errorbar(x, np.exp(g), yerr=[np.exp(g) - np.exp(g - 1.96 * se), np.exp(g + 1.96 * se) - np.exp(g)],
                    fmt="o", color=LEAGUE_COLORS[name], capsize=3, label=name)
    labels = [r["saison"][2:4] + "-" + r["saison"][7:] for r in out["Ligue 1"]]
    ax.set_xticks(range(len(labels)), labels)
    i20 = labels.index("20-21")
    ax.axvspan(i20 - 0.4, i20 + 0.4, color="#a0aec0", alpha=0.25, lw=0)
    ax.text(i20, 1.68, "huis clos\n(Covid)", ha="center", va="top", fontsize=8, color="#4a5568")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylabel("exp(γ) : buts marqués à domicile\n÷ buts marqués à l'extérieur")
    ax.set_xlabel("Saison")
    ax.set_ylim(0.8, 1.72)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Sans public, l'avantage du terrain disparaît", fontsize=11)
    fig.savefig(FIG / "01_avantage_terrain.png")
    plt.close(fig)
    return out


def validation(leagues) -> dict:
    """Log-loss de validation en fonction de ξ ; ξ retenu = le meilleur."""
    curve = []
    for xi in XI_GRID:
        ll = []
        for lg in leagues.values():
            m = np.isin(lg.season, VALIDATION)
            p, _ = rolling_predict(lg, xi, m, RIDGE)
            ll.append(log_loss(p[m], results_of(lg)[m]))
        curve.append(float(np.concatenate(ll).mean()))
    best = XI_GRID[int(np.argmin(curve))]

    # poids du modèle dans un mélange géométrique avec Pinnacle (clôture), réglé en validation
    P, Q, Y = [], [], []
    for lg in leagues.values():
        m = np.isin(lg.season, VALIDATION) & np.isfinite(lg.pin_close).all(1)
        p, _ = rolling_predict(lg, best, m, RIDGE)
        P.append(p[m]); Q.append(devig(lg.pin_close[m])); Y.append(results_of(lg)[m])
    P, Q, Y = map(np.concatenate, (P, Q, Y))
    ws = np.linspace(0, 0.5, 26)
    pool_curve = [float(log_loss(pool(Q, P, w), Y).mean()) for w in ws]
    w_best = float(ws[int(np.argmin(pool_curve))])
    return {"xi_grid": list(XI_GRID), "log_loss": curve, "xi": best, "half_life_days": float(np.log(2) / best),
            "pool_weights": ws.tolist(), "pool_log_loss": pool_curve, "pool_w": w_best}


def test_predictions(leagues, xi: float) -> dict:
    """Prévisions hors échantillon sur 2019-2027 pour le modèle et sa variante sans ρ."""
    cols = {k: [] for k in ("p", "p0", "y", "hg", "ag", "day", "pin_open", "pin_close", "avg_close",
                            "max_close", "league", "lam", "mu", "rho")}
    last_params = {}
    for name, lg in leagues.items():
        m = np.isin(lg.season, TEST)
        p, hist = rolling_predict(lg, xi, m, RIDGE)
        p0, _ = rolling_predict(lg, xi, m, RIDGE, rho_free=False)
        last_params[name] = hist[-1][1]
        # λ, μ, ρ des prévisions (pour les fréquences des petits scores)
        week = (lg.day + 3) // 7
        lam = np.full(len(lg), np.nan); mu = lam.copy(); rho = lam.copy()
        for t0, par in hist:
            tm = m & (week == (t0 + 3) // 7)
            lam[tm], mu[tm] = rates(par, lg.home[tm], lg.away[tm])
            rho[tm] = par.rho
        for k, v in (("p", p), ("p0", p0), ("y", results_of(lg)), ("hg", lg.hg), ("ag", lg.ag), ("day", lg.day),
                     ("pin_open", lg.pin_open), ("pin_close", lg.pin_close), ("avg_close", lg.avg_close),
                     ("max_close", lg.max_close), ("lam", lam), ("mu", mu), ("rho", rho)):
            cols[k].append(v[m])
        cols["league"].append(np.full(m.sum(), name))
    d = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(d["day"], kind="stable")
    d = {k: v[order] for k, v in d.items()}
    d["last_params"] = last_params
    return d


def accuracy(d: dict, w_pool: float) -> dict:
    ok = np.isfinite(d["pin_close"]).all(1) & np.isfinite(d["pin_open"]).all(1)
    y = d["y"][ok]
    base = np.bincount(d["y"], minlength=3) / len(d["y"])
    q_close = devig(d["pin_close"][ok])
    preds = {
        "Fréquences de base (sans info)": np.tile(base, (ok.sum(), 1)),
        "Poisson indépendant (ρ = 0)": d["p0"][ok],
        "Dixon-Coles": d["p"][ok],
        "Pinnacle, ouverture": devig(d["pin_open"][ok]),
        "Pinnacle, clôture": q_close,
        f"Mélange Pinnacle clôture + {w_pool:.0%} Dixon-Coles": pool(q_close, d["p"][ok], w_pool),
    }
    rows = {}
    ref = log_loss(q_close, y)
    rng = np.random.default_rng(1)
    for name, q in preds.items():
        ll = log_loss(q, y)
        diff = ll - ref
        boot = rng.choice(diff, (2000, len(diff))).mean(axis=1)
        rows[name] = {"log_loss": float(ll.mean()), "rps": float(rps(q, y).mean()),
                      "ecart_pinnacle_cloture": float(diff.mean()),
                      "ecart_ic95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
    out = {"n_matchs": int(ok.sum()), "n_matchs_total": int(len(d["y"])), "modeles": rows,
           "marge_moyenne": {"pinnacle_cloture": float(np.nanmean(overround(d["pin_close"]))),
                             "moyenne_marche_cloture": float(np.nanmean(overround(d["avg_close"]))),
                             "meilleure_cote_cloture": float(np.nanmean(overround(d["max_close"])))}}

    # petits scores : fréquences observées vs prédites avec et sans correction τ
    lam, mu, rho = d["lam"], d["mu"], d["rho"]
    pred_dc = np.zeros((2, 2)); pred_ind = np.zeros((2, 2))
    for l, m_, r in zip(lam, mu, rho):
        pred_dc += score_matrix(l, m_, r)[:2, :2]
        pred_ind += score_matrix(l, m_, 0.0)[:2, :2]
    obs = np.array([[np.sum((d["hg"] == i) & (d["ag"] == j)) for j in range(2)] for i in range(2)])
    n = len(lam)
    out["petits_scores"] = {f"{i}-{j}": {"observe": float(obs[i, j] / n), "dixon_coles": float(pred_dc[i, j] / n),
                                         "poisson_independant": float(pred_ind[i, j] / n)}
                            for i in range(2) for j in range(2)}
    out["nuls"] = {"observe": float(np.mean(d["y"] == 1)), "dixon_coles": float(d["p"][:, 1].mean()),
                   "poisson_independant": float(d["p0"][:, 1].mean())}
    out["rho_moyen"] = float(np.nanmean(rho))

    # calibration
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    bins = np.linspace(0, 1, 11)
    for k, ax in enumerate(axes):
        for name, q, c, mk in (("Dixon-Coles", d["p"][ok], "#dd6b20", "o"),
                               ("Pinnacle, clôture", q_close, "#2d3748", "s")):
            x = q[:, k]
            idx = np.digitize(x, bins) - 1
            px, py = [], []
            for b in range(10):
                sel = idx == b
                if sel.sum() >= 40:
                    px.append(x[sel].mean()); py.append(np.mean(y[sel] == k))
            ax.plot(px, py, mk + "-", color=c, ms=5, label=name)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        lim = 0.9 if k != 1 else 0.45
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(f"Victoire à l'extérieur" if k == 2 else ("Match nul" if k == 1 else "Victoire à domicile"),
                     fontsize=10)
        ax.set_xlabel("Probabilité annoncée")
    axes[0].set_ylabel("Fréquence observée")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Calibration hors échantillon, {ok.sum()} matchs (2019-2027) : "
                 "les deux sont bien calibrés, la différence est ailleurs", y=1.03, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "03_calibration.png")
    plt.close(fig)
    return out


def team_strengths(leagues, params) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, (name, lg) in zip(axes, leagues.items()):
        p = params[name]
        cur = np.isin(np.arange(len(lg.teams)), np.r_[lg.home[lg.season == TEST[-1]], lg.away[lg.season == TEST[-1]]])
        att, de = p.attack[cur], p.defense[cur]
        names = np.array(lg.teams)[cur]
        ax.scatter(np.exp(att), np.exp(-de), color=LEAGUE_COLORS[name], s=25)
        for a, b, t in zip(np.exp(att), np.exp(-de), names):
            ax.annotate(t, (a, b), textcoords="offset points", xytext=(4, 3), fontsize=7)
        ax.axhline(1, color="k", lw=0.6); ax.axvline(1, color="k", lw=0.6)
        ax.set_xlabel("Attaque : buts marqués ÷ moyenne")
        ax.set_title(f"{name}, décembre 2026", fontsize=10)
    axes[0].set_ylabel("Défense : 1 ÷ (buts encaissés ÷ moyenne)")
    fig.suptitle("Forces estimées par Dixon-Coles (en haut à droite : les meilleures équipes)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "02_forces_equipes.png")
    plt.close(fig)


def betting(d: dict) -> dict:
    ok = np.isfinite(d["pin_close"]).all(1) & np.isfinite(d["pin_open"]).all(1)
    y, day, p = d["y"][ok], d["day"][ok], d["p"][ok]
    out = {"dixon_coles": {}}
    for oname, key in (("Pinnacle ouverture", "pin_open"), ("Pinnacle clôture", "pin_close")):
        o = d[key][ok]
        out["dixon_coles"][oname] = {f"avantage > {e:.0%}": flat_roi(p, o, y, e) for e in (0.0, 0.05, 0.1, 0.2)}

    # avantage estimé vs rendement réalisé (cotes de clôture)
    o = d["pin_close"][ok]
    pick, edge = choose_bets(p, o, 0.0)
    sel = pick >= 0
    ret = np.where(y[sel] == pick[sel], o[sel, pick[sel]] - 1, -1.0)
    e = edge[sel]
    edges_bins = [0, 0.05, 0.1, 0.2, 0.4, np.inf]
    by_edge = []
    rng = np.random.default_rng(2)
    for lo, hi in zip(edges_bins[:-1], edges_bins[1:]):
        s = (e > lo) & (e <= hi)
        boot = rng.choice(ret[s], (2000, s.sum())).mean(axis=1)
        by_edge.append({"de": lo, "a": None if hi == np.inf else hi, "n": int(s.sum()),
                        "avantage_estime": float(e[s].mean()), "rendement": float(ret[s].mean()),
                        "ic95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]})
    out["par_avantage_estime"] = by_edge

    # stratégie « consensus contre meilleure cote » (Kaunitz et al., 2017)
    ok2 = np.isfinite(d["avg_close"]).all(1) & np.isfinite(d["max_close"]).all(1)
    cons = devig(d["avg_close"][ok2])
    out["consensus_vs_meilleure_cote"] = {f"avantage > {e_:.0%}": flat_roi(cons, d["max_close"][ok2], d["y"][ok2], e_)
                                          for e_ in (0.0, 0.05, 0.1)}

    # bankroll avec Kelly fractionnaire
    paths = {}
    for frac in (1.0, 0.5, 0.25, 0.1):
        paths[frac] = simulate_bankroll(day, p, o, y, frac)
    out["kelly_final"] = {f"{f:g}": float(v[-1]) for f, v in paths.items()}
    out["kelly_min"] = {f"{f:g}": float(v.min()) for f, v in paths.items()}

    # Kelly avec une probabilité estimée avec erreur : simulation
    theory = kelly_under_uncertainty()
    out["kelly_theorie"] = theory

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    ax = axes[0]
    x = np.array([b["avantage_estime"] for b in by_edge])
    r = np.array([b["rendement"] for b in by_edge])
    lo_ = np.array([b["ic95"][0] for b in by_edge]); hi_ = np.array([b["ic95"][1] for b in by_edge])
    ax.errorbar(x, r, yerr=[r - lo_, hi_ - r], fmt="o-", color="#dd6b20", capsize=3, label="rendement réalisé")
    ax.plot([0, x.max()], [0, x.max()], "k:", lw=1, label="si le modèle avait raison")
    ax.axhline(0, color="k", lw=0.8)
    for xx, rr, b in zip(x, r, by_edge):
        ax.annotate(f"{b['n']} paris", (xx, rr), textcoords="offset points", xytext=(4, -14), fontsize=7)
    ax.set_xlabel("Avantage estimé par le modèle (p·cote − 1)")
    ax.set_ylabel("Gain moyen par jeton misé")
    ax.set_title("Plus l'avantage annoncé est grand,\nplus c'est une erreur du modèle", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    for frac, c in zip(paths, ("#9b2c2c", "#dd6b20", "#d69e2e", "#2f855a")):
        ax.plot(paths[frac], color=c, lw=1.3, label=f"Kelly × {frac:g}")
    ax.set_yscale("log")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("Nombre de paris, dans l'ordre chronologique")
    ax.set_ylabel("Bankroll (départ = 1)")
    ax.set_title("Parier contre Pinnacle (cotes de clôture)\navec les probabilités du modèle", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax = axes[2]
    for sig, c in zip(theory["sigmas"], ("#2d3748", "#2b6cb0", "#dd6b20", "#9b2c2c")):
        g = np.array(theory["croissance"][f"{sig:g}"])
        ax.plot(theory["fractions"], 1000 * g, color=c, lw=1.8, label=f"erreur σ = {sig:.0%}")
        i = int(np.argmax(g))
        ax.plot(theory["fractions"][i], 1000 * g[i], "o", color=c, ms=5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-0.6, 0.95)
    ax.set_xlabel("Fraction du Kelly « plein » misée")
    ax.set_ylabel("Croissance log par pari (×10⁻³)")
    ax.set_title("Théorie : plus l'estimation est bruitée,\nplus il faut miser petit", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "04_paris_kelly.png")
    plt.close(fig)
    return out


def kelly_under_uncertainty(p_true: float = 0.52, odds: float = 2.0, n: int = 200_000, seed: int = 3) -> dict:
    """Croissance espérée E[log richesse] par pari quand on mise c × f*(p̂) avec p̂ = p + bruit.

    Avantage réel : p·o − 1 = 4 %. Le parieur ne voit que p̂ ~ N(p, σ²) et ne mise
    que si p̂·o > 1.
    """
    rng = np.random.default_rng(seed)
    fractions = np.linspace(0, 2.5, 51)
    sigmas = (0.0, 0.02, 0.04, 0.06)
    z = rng.standard_normal(n)
    out = {}
    for sig in sigmas:
        ph = np.clip(p_true + sig * z, 0.01, 0.99)
        fstar = np.clip((ph * odds - 1) / (odds - 1), 0, 0.99)
        g = []
        for c in fractions:
            f = np.minimum(c * fstar, 0.99)
            g.append(float(np.mean(p_true * np.log1p(f * (odds - 1)) + (1 - p_true) * np.log1p(-f))))
        out[f"{sig:g}"] = g
    return {"p": p_true, "cote": odds, "sigmas": list(sigmas), "fractions": fractions.tolist(), "croissance": out,
            "fraction_optimale": {f"{s:g}": float(fractions[int(np.argmax(out[f'{s:g}']))]) for s in sigmas}}


def low_scores_and_xi_figure(val: dict, acc: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    xi = np.array(val["xi_grid"])
    ax.plot(xi * 1000, val["log_loss"], "o-", color="#2b6cb0")
    i = int(np.argmin(val["log_loss"]))
    ax.plot(xi[i] * 1000, val["log_loss"][i], "o", color="#dd6b20", ms=9)
    ax.annotate(f"demi-vie ≈ {val['half_life_days']:.0f} jours", (xi[i] * 1000, val["log_loss"][i]),
                textcoords="offset points", xytext=(5, 12), fontsize=8)
    ax.set_xlabel("ξ, décroissance des poids (×10⁻³ par jour)")
    ax.set_ylabel("Log-loss de validation (2017-2019)")
    ax.set_title("Oublier le passé, mais pas trop vite", fontsize=10)

    ax = axes[1]
    keys = ["0-0", "1-0", "0-1", "1-1"]
    ps = acc["petits_scores"]
    x = np.arange(len(keys))
    for k, (lab, col, c) in enumerate((("observé", "observe", "#2d3748"),
                                       ("Dixon-Coles", "dixon_coles", "#dd6b20"),
                                       ("Poisson indépendant", "poisson_independant", "#a0aec0"))):
        ax.bar(x + (k - 1) * 0.26, [100 * ps[s][col] for s in keys], 0.26, color=c, label=lab)
    ax.set_xticks(x, keys)
    ax.set_ylabel("Fréquence (%)")
    ax.set_xlabel("Score final")
    ax.set_title("Les petits scores, hors échantillon", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "05_validation_petits_scores.png")
    plt.close(fig)


def main() -> None:
    t = time.time()
    leagues = load()
    res = {"n_matchs": {k: len(v) for k, v in leagues.items()}}
    res["avantage_terrain"] = home_advantage(leagues)
    print(f"avantage du terrain ({time.time() - t:.0f} s)")
    val = validation(leagues)
    res["validation"] = val
    print(f"validation : xi = {val['xi']}, poids du mélange = {val['pool_w']} ({time.time() - t:.0f} s)")
    d = test_predictions(leagues, val["xi"])
    team_strengths(leagues, d["last_params"])
    res["precision"] = acc = accuracy(d, val["pool_w"])
    low_scores_and_xi_figure(val, acc)
    print(f"précision ({time.time() - t:.0f} s)")
    res["paris"] = betting(d)
    with open(ROOT / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"terminé en {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
