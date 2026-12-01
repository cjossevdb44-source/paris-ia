"""
Backtest "walk-forward" : chaque semaine, on entraîne le modèle UNIQUEMENT
sur les matchs passés, on prédit les matchs de la semaine, puis on simule
les paris. Aucune triche avec le futur.
"""
import numpy as np
import pandas as pd

from data import add_form, fair_probs, odds, ou_odds
from model import DixonColes

OUTCOMES = np.array(["H", "D", "A"])


def walk_forward(df, start_date, train_days=730, xi=0.0019, ridge=0.5,
                 min_matches=8, form_weight="auto", form_n=5, xg_weight=0.0, verbose=True):
    """Prédit chaque match à partir de start_date avec un modèle ré-entraîné chaque semaine."""
    start_date = pd.Timestamp(start_date)
    df = add_form(df.dropna(subset=["FTHG", "FTAG"]), n=form_n, use_xg=xg_weight > 0)
    weeks = pd.date_range(start_date - pd.Timedelta(days=start_date.weekday()),
                          df.Date.max() + pd.Timedelta(days=7), freq="7D")
    rows, betas = [], []
    for k, w0 in enumerate(weeks[:-1]):
        w1 = weeks[k + 1]
        upcoming = df[(df.Date >= w0) & (df.Date < w1)]
        if upcoming.empty:
            continue
        train = df[(df.Date < w0) & (df.Date >= w0 - pd.Timedelta(days=train_days))]
        if len(train) < 100:
            continue
        model = DixonColes(xi=xi, ridge=ridge, form_weight=form_weight, xg_weight=xg_weight).fit(train, w0)
        betas.append(model.beta)
        for i, m in upcoming.iterrows():
            p = model.predict(m.HomeTeam, m.AwayTeam, min_matches=min_matches,
                              form_h=m.FormH, form_a=m.FormA)
            if p is not None:
                rows.append({"idx": i, **p})
        if verbose and k % 10 == 0:
            print(f"  semaine du {w0.date()} : {len(rows)} matchs prédits")
    preds = pd.DataFrame(rows).set_index("idx")
    out = df.loc[preds.index].join(preds)
    out["Result"] = np.select([out.FTHG > out.FTAG, out.FTHG == out.FTAG], ["H", "D"], "A")
    out.attrs["beta_moyen"] = float(np.mean(betas)) if betas else 0.0
    return out


def log_loss(p, result):
    k = pd.Series(result).map({"H": 0, "D": 1, "A": 2}).to_numpy()
    return -np.mean(np.log(np.clip(p[np.arange(len(k)), k], 1e-12, 1)))


def evaluate_probabilities(preds, close_source="PSC"):
    """Compare la précision du modèle à celle du marché (cotes de clôture)."""
    pm = preds[["pH", "pD", "pA"]].to_numpy()
    pc = fair_probs(odds(preds, close_source))
    ok = ~np.isnan(pc).any(axis=1)
    return {
        "matchs": int(ok.sum()),
        "logloss_modele": log_loss(pm[ok], preds.Result[ok]),
        "logloss_marche_cloture": log_loss(pc[ok], preds.Result[ok]),
    }


def simulate_bets(preds, bet_source="B365", close_source="PSC", min_edge=0.05,
                  max_odds=5.0, market_weight=0.0, staking="flat", kelly_frac=0.25,
                  bankroll=100.0):
    """
    Value betting : on parie si  proba_modele * cote - 1 > min_edge.
    market_weight : mélange optionnel avec la proba du marché (0 = modèle pur).
    staking : "flat" (1 unité par pari) ou "kelly" (fraction de Kelly sur bankroll).
    """
    o = odds(preds, bet_source)
    oc = odds(preds, close_source)
    pm = preds[["pH", "pD", "pA"]].to_numpy()
    if market_weight > 0:
        pm = (1 - market_weight) * pm + market_weight * fair_probs(o)
    edge = pm * o - 1
    edge[(o > max_odds) | np.isnan(o)] = -np.inf

    best = np.argmax(edge, axis=1)
    best_edge = edge[np.arange(len(edge)), best]
    sel = best_edge > min_edge

    bets = preds.loc[sel, ["Date", "HomeTeam", "AwayTeam", "Result"]].copy()
    r = np.arange(len(edge))[sel]
    b = best[sel]
    bets["Pari"] = OUTCOMES[b]
    bets["Proba_modele"] = pm[r, b]
    bets["Cote"] = o[r, b]
    bets["Edge"] = best_edge[sel]
    close_fair = 1 / fair_probs(oc)[r, b]
    bets["Cote_cloture_juste"] = close_fair
    bets["CLV"] = bets.Cote / close_fair - 1
    won = (bets.Pari == bets.Result).to_numpy()

    stakes, profits, bank = [], [], bankroll
    for won_i, odd, e in zip(won, bets.Cote, bets.Edge):
        if staking == "kelly":
            st = max(0.0, bank * kelly_frac * e / (odd - 1))
            st = min(st, bank * 0.05)  # jamais plus de 5 % de la bankroll
        else:
            st = 1.0
        pr = st * (odd - 1) if won_i else -st
        bank += pr
        stakes.append(st)
        profits.append(pr)
    bets["Mise"] = stakes
    bets["Gain"] = profits
    bets["Cumul"] = np.cumsum(profits)
    return bets


def simulate_ou(preds, bet_source="Max", close_source="PSC", min_edge=0.05, max_odds=5.0):
    """Value betting sur Plus / Moins de 2,5 buts."""
    o = ou_odds(preds, bet_source)
    oc = ou_odds(preds, close_source)
    p = np.c_[preds.pOver25.to_numpy(), 1 - preds.pOver25.to_numpy()]
    edge = p * o - 1
    edge[(o > max_odds) | np.isnan(o)] = -np.inf
    best = np.argmax(edge, axis=1)
    be = edge[np.arange(len(edge)), best]
    sel = be > min_edge
    bets = preds.loc[sel, ["Date", "HomeTeam", "AwayTeam"]].copy()
    r, k = np.arange(len(edge))[sel], best[sel]
    over = (preds.FTHG + preds.FTAG > 2.5).to_numpy()[sel]
    bets["Pari"] = np.array(["O", "U"])[k]
    bets["Result"] = np.where(over, "O", "U")
    bets["Cote"] = o[r, k]
    bets["Edge"] = be[sel]
    bets["CLV"] = bets.Cote * fair_probs(oc)[r, k] - 1
    won = (bets.Pari == bets.Result).to_numpy()
    bets["Mise"] = 1.0
    bets["Gain"] = np.where(won, bets.Cote - 1, -1.0)
    bets["Cumul"] = bets.Gain.cumsum()
    return bets


def random_clv(preds, kind, bet_source="Max", close_source="PSC"):
    """CLV moyenne si on pariait au hasard à ces cotes : la référence à battre."""
    if kind == "1x2":
        o, pc = odds(preds, bet_source), fair_probs(odds(preds, close_source))
    else:
        o, pc = ou_odds(preds, bet_source), fair_probs(ou_odds(preds, close_source))
    v = (o * pc - 1).ravel()
    return np.nanmean(v) if np.isfinite(v).any() else np.nan


def ou_logloss(preds, close_source="PSC"):
    pc = fair_probs(ou_odds(preds, close_source))[:, 0]
    y = (preds.FTHG + preds.FTAG > 2.5).to_numpy()
    pm = preds.pOver25.to_numpy()
    ok = ~np.isnan(pc)
    ll = lambda p: -np.mean(np.where(y[ok], np.log(p[ok]), np.log(1 - p[ok])))
    return ok.sum(), ll(np.clip(pm, 1e-9, 1 - 1e-9)), ll(np.clip(pc, 1e-9, 1 - 1e-9))


def summarize(bets):
    if bets.empty:
        return {"paris": 0}
    g = bets.Gain.to_numpy() / bets.Mise.replace(0, np.nan).to_numpy()
    g = g[~np.isnan(g)]
    cum = bets.Cumul.to_numpy()
    dd = (np.maximum.accumulate(np.concatenate([[0], cum]))[1:] - cum).max()
    clv = bets.CLV.dropna()
    return {
        "paris": len(bets),
        "taux_reussite": (bets.Pari == bets.Result).mean(),
        "cote_moyenne": bets.Cote.mean(),
        "mise_totale": bets.Mise.sum(),
        "gain_net": bets.Gain.sum(),
        "ROI": bets.Gain.sum() / bets.Mise.sum(),
        # t > 2 : résultat probablement pas dû à la chance
        "t_stat_ROI": g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else np.nan,
        "drawdown_max": dd,
        "CLV_moyenne": clv.mean() if len(clv) else np.nan,
        "pct_bat_cloture": (clv > 0).mean() if len(clv) else np.nan,
    }


def plot_equity(bets, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(bets.Date, bets.Cumul, lw=1.5)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(title or "Gain cumulé")
    ax.set_ylabel("Gain (unités)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
