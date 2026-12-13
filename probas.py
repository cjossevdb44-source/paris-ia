"""
Probabilités des prochains matchs : 1/N/2, nombre de buts, les deux marquent, scores exacts.

Méthode :
  1. Le modèle Dixon-Coles estime les buts attendus de chaque équipe (niveau + forme).
  2. On les ajuste sur les cotes du marché (sans la marge), qui sont plus précises :
     par défaut 80 % marché / 20 % modèle (--poids-marche).
  3. De ces buts attendus ajustés, on déduit tous les marchés de façon cohérente.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from data import (DATA_DIR, FIXTURES_URL, LEAGUES, _download, _normalize, add_form,
                  fair_probs, load_league, odds, ou_odds)
from model import DixonColes

JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def dc_matrix(lam, mu, rho, maxg=10):
    g = np.arange(maxg + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    return m / m.sum()


def markets(m):
    tot = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    flat = [((i, j), m[i, j]) for i in range(6) for j in range(6)]
    flat.sort(key=lambda x: -x[1])
    top = flat[:6]
    return {
        "p1": np.tril(m, -1).sum(), "pN": np.trace(m), "p2": np.triu(m, 1).sum(),
        "plus15": m[tot > 1.5].sum(), "plus25": m[tot > 2.5].sum(), "plus35": m[tot > 3.5].sum(),
        "btts": m[1:, 1:].sum(),
        "scores": top,
    }


def rescale(m, target_1n2, target_over=None, iters=50):
    """
    Recale la grille de scores pour coller exactement aux probas cibles
    (victoire / nul / défaite, et Plus de 2,5 buts si connu), en gardant sa forme.
    """
    m = m.copy()
    n = m.shape[0]
    tot = np.add.outer(np.arange(n), np.arange(n))
    parts = [(np.tril(np.ones((n, n)), -1) > 0, target_1n2[0]), (np.eye(n) > 0, target_1n2[1]),
             (np.triu(np.ones((n, n)), 1) > 0, target_1n2[2])]
    ou = [(tot > 2.5, target_over), (tot < 2.5, 1 - target_over)] if target_over is not None else []
    for _ in range(iters if ou else 1):
        for group in (parts, ou):
            for mask, t in group:
                m[mask] *= t / m[mask].sum()
            m /= m.sum()
    return m


def fit_to_target(lam0, mu0, rho, target_1n2, target_over):
    """Trouve les buts attendus (domicile, extérieur) qui reproduisent au mieux les probas cibles."""
    def f(x):
        mk = markets(dc_matrix(np.exp(x[0]), np.exp(x[1]), rho))
        err = (mk["p1"] - target_1n2[0]) ** 2 + (mk["pN"] - target_1n2[1]) ** 2 \
            + (mk["p2"] - target_1n2[2]) ** 2
        if target_over is not None:
            err += (mk["plus25"] - target_over) ** 2
        return err
    x = minimize(f, np.log([lam0, mu0]), method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-10}).x
    return np.exp(x)


def _first_available(rows_odds):
    """Première source de cotes disponible pour un match (Pinnacle, sinon moyenne, sinon Bet365)."""
    for o in rows_odds:
        if not np.isnan(o).any():
            return o
    return None


def _cotes_moy(c1n2, cou):
    """Cotes moyennes des bookmakers {"1","N","2","+2.5","-2.5"} (celles disponibles), ou None."""
    out = {}
    if c1n2 is not None:
        out.update(dict(zip(("1", "N", "2"), (round(float(v), 2) for v in c1n2[0]))))
    if cou is not None:
        out.update(dict(zip(("+2.5", "-2.5"), (round(float(v), 2) for v in cou[0]))))
    return out or None


def load_all_fixtures():
    path = os.path.join(DATA_DIR, "fixtures.csv")
    _download(FIXTURES_URL, path)
    fx = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    fx.columns = [c.replace("﻿", "").replace("ï»¿", "") for c in fx.columns]
    return _normalize(fx)


def prepare_league(league, seasons, args):
    """Charge l'historique d'un championnat et entraîne le modèle (niveau + forme)."""
    hist = load_league(league, seasons, refresh=True).dropna(subset=["FTHG", "FTAG"])
    if args.xg_weight > 0:
        from xg import add_xg
        hist = add_xg(hist, league, seasons, refresh=True)
    hist = add_form(hist, use_xg=args.xg_weight > 0)
    model = DixonColes(xg_weight=args.xg_weight).fit(hist, pd.Timestamp.today().normalize())
    return hist, model


def league_probas(league, seasons, fixtures, args, prepared=None):
    hist, model = prepared if prepared else prepare_league(league, seasons, args)
    use_xg = args.xg_weight > 0
    today = pd.Timestamp.today().normalize()
    avg_h, avg_a = hist.FTHG.mean(), hist.FTAG.mean()

    fx = fixtures[(fixtures.Div == league) & (fixtures.Date >= today)
                  & (fixtures.Date <= today + pd.Timedelta(days=args.jours))].copy()
    if fx.empty:
        return []
    fx["FTHG"], fx["FTAG"] = np.nan, np.nan
    allm = add_form(pd.concat([hist, fx], ignore_index=True), use_xg=use_xg)
    fx = allm[allm.FTHG.isna()].sort_values("Date").reset_index(drop=True)

    o1n2 = [odds(fx, s) for s in ("PS", "Avg", "B365")]
    oou = [ou_odds(fx, s) for s in ("PS", "Avg", "B365")]
    moy_1n2 = [odds(fx, s) for s in ("Avg", "B365")]     # cotes réellement jouables (avec marge)
    moy_ou = [ou_odds(fx, s) for s in ("Avg", "B365")]
    rows = []
    for k, m in fx.iterrows():
        p = model.predict(m.HomeTeam, m.AwayTeam, min_matches=8, form_h=m.FormH, form_a=m.FormA)
        mk_1n2 = _first_available([o[k:k + 1] for o in o1n2])
        mk_ou = _first_available([o[k:k + 1] for o in oou])
        mk_1n2 = fair_probs(mk_1n2)[0] if mk_1n2 is not None else None
        mk_over = fair_probs(mk_ou)[0, 0] if mk_ou is not None else None

        if p is None and mk_1n2 is None:
            continue
        lam0, mu0 = (p["xG_home"], p["xG_away"]) if p else (avg_h, avg_a)
        model_mk = markets(dc_matrix(lam0, mu0, model.rho))
        w = args.poids_marche if p else 1.0
        if mk_1n2 is not None:
            mod = np.array([model_mk["p1"], model_mk["pN"], model_mk["p2"]])
            t1n2 = w * mk_1n2 + (1 - w) * mod
            tov = (w * mk_over + (1 - w) * model_mk["plus25"]) if mk_over is not None else None
            lam, mu = fit_to_target(lam0, mu0, model.rho, t1n2, tov)
            grid = rescale(dc_matrix(lam, mu, model.rho), t1n2, tov)
            source = "marché + modèle" if p else "marché seul"
        else:
            lam, mu, source = lam0, mu0, "modèle seul"
            grid = dc_matrix(lam, mu, model.rho)
        mk = markets(grid)
        rows.append({"league": league, "date": m.Date, "heure": m.get("Time", ""),
                     "dom": m.HomeTeam, "ext": m.AwayTeam, "source": source,
                     "xg_dom": lam, "xg_ext": mu, **mk,
                     "grille": grid[:7, :7],
                     "cotes_moy": _cotes_moy(_first_available([o[k:k + 1] for o in moy_1n2]),
                                             _first_available([o[k:k + 1] for o in moy_ou])),
                     "modele_1n2": (model_mk["p1"], model_mk["pN"], model_mk["p2"]) if p else None,
                     "marche_1n2": tuple(mk_1n2) if mk_1n2 is not None else None})
    return rows


def show(rows):
    pct = lambda v: f"{v:.0%}"
    cur = None
    for r in rows:
        if r["league"] != cur:
            cur = r["league"]
            print(f"\n{'=' * 60}\n {LEAGUES.get(cur, cur)}\n{'=' * 60}")
        d = r["date"]
        h = f" {r['heure']}" if isinstance(r["heure"], str) and r["heure"] else ""
        print(f"\n{JOURS[d.weekday()]} {d:%d/%m}{h}   {r['dom']} - {r['ext']}")
        print(f"  1 / N / 2        : {pct(r['p1'])} | {pct(r['pN'])} | {pct(r['p2'])}")
        if r["modele_1n2"] and r["marche_1n2"]:
            mo, ma = r["modele_1n2"], r["marche_1n2"]
            print(f"     (marché {ma[0]:.0%}/{ma[1]:.0%}/{ma[2]:.0%} - modèle seul {mo[0]:.0%}/{mo[1]:.0%}/{mo[2]:.0%})")
        print(f"  Plus de 1,5 / 2,5 / 3,5 buts : {pct(r['plus15'])} | {pct(r['plus25'])} | {pct(r['plus35'])}")
        print(f"  Les deux marquent : {pct(r['btts'])}")
        sc = "  ·  ".join(f"{i}-{j} {pct(v)}" for (i, j), v in r["scores"][:3])
        print(f"  Scores probables  : {sc}")
        print(f"  Buts attendus     : {r['xg_dom']:.2f} - {r['xg_ext']:.2f}   ({r['source']})")


def to_csv(rows, path):
    out = pd.DataFrame([{
        "championnat": r["league"], "date": r["date"].date(), "heure": r["heure"],
        "domicile": r["dom"], "exterieur": r["ext"],
        "P1": r["p1"], "PN": r["pN"], "P2": r["p2"],
        "plus15": r["plus15"], "plus25": r["plus25"], "plus35": r["plus35"], "les2marquent": r["btts"],
        "score1": f"{r['scores'][0][0][0]}-{r['scores'][0][0][1]}", "p_score1": r["scores"][0][1],
        "score2": f"{r['scores'][1][0][0]}-{r['scores'][1][0][1]}", "p_score2": r["scores"][1][1],
        "score3": f"{r['scores'][2][0][0]}-{r['scores'][2][0][1]}", "p_score3": r["scores"][2][1],
        "buts_att_dom": r["xg_dom"], "buts_att_ext": r["xg_ext"], "source": r["source"],
    } for r in rows])
    out.to_csv(path, index=False, float_format="%.3f", sep=";", decimal=",", encoding="utf-8-sig")
    return out


def run(args, out_dir):
    fixtures = load_all_fixtures()
    rows = []
    for lg in args.leagues:
        try:
            rows += league_probas(lg, args.seasons, fixtures, args)
        except Exception as e:
            print(f"  {lg} : impossible ({e})")
    if not rows:
        print(f"Aucun match dans les {args.jours} prochains jours pour {', '.join(args.leagues)}.")
        today = pd.Timestamp.today().normalize()
        dispo = fixtures[fixtures.Date >= today].groupby("Div").size()
        if len(dispo):
            print("Le fichier de football-data ne couvre que les prochains jours. Championnats disponibles :")
            for lg, n in dispo.items():
                print(f"  {lg:<4} {LEAGUES.get(lg, ''):<30} {n} match(s)")
            print(f"Exemple : python main.py probas --leagues {' '.join(dispo.index[:3])}")
        return
    show(rows)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "probabilites.csv")
    to_csv(rows, path)
    print(f"\nTableau complet (ouvrable dans Excel) : {path}")
