"""
Tennis — modèle Elo (global + par surface) + backtest de value betting.
Données : tennis-data.co.uk (résultats ATP / WTA + cotes Bet365, Pinnacle, max, moyenne).

  python tennis.py demo
  python tennis.py backtest --circuit atp
  python tennis.py backtest --circuit wta --bet Max
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "resultats")
ODDS = {"B365": ("B365W", "B365L"), "PS": ("PSW", "PSL"),
        "Max": ("MaxW", "MaxL"), "Avg": ("AvgW", "AvgL")}


# ------------------------------------------------------------------ données
def load(circuit, years, refresh=False):
    """
    Lit les fichiers téléchargés à la main depuis tennis-data.co.uk :
    data\\atp\\2025.xlsx, data\\wta\\2025.xlsx, etc.
    (le site ne permet plus le téléchargement automatique : ses liens contiennent un code)
    """
    folder = os.path.join(DATA_DIR, circuit)
    frames, missing = [], []
    for y in years:
        path = next((os.path.join(folder, f"{y}{ext}") for ext in (".xlsx", ".xls")
                     if os.path.exists(os.path.join(folder, f"{y}{ext}"))), None)
        if path is None:
            missing.append(y)
            continue
        df = pd.read_excel(path)
        df["Year"] = y
        frames.append(df)
    if missing:
        print(f"  saisons absentes dans {folder} : {', '.join(map(str, missing))}")
    if not frames:
        raise SystemExit(f"\nAucun fichier trouvé. Télécharge les saisons sur http://www.tennis-data.co.uk/alldata.php\n"
                         f"et range-les dans {folder} (ex. 2025.xlsx).")
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Winner", "Loser"])
    for c in ["WRank", "LRank", "Best of"] + [c for pair in ODDS.values() for c in pair]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Comment"] = df.get("Comment", "Completed").fillna("Completed").astype(str)
    df["Surface"] = df["Surface"].fillna("Hard")
    df["Best of"] = df["Best of"].fillna(3)
    df["_ord"] = np.arange(len(df))
    return df.sort_values(["Date", "_ord"]).reset_index(drop=True)


# ---------------------------------------------------------------------- Elo
def elo_features(df):
    """Elo calculé match par match : chaque prédiction n'utilise que les matchs précédents."""
    elo, elo_s, n, n_s = {}, {}, {}, {}
    d_all, d_surf, nw, nl = [], [], [], []
    k = lambda m: 250 / (m + 5) ** 0.4
    for w, l, s, com in zip(df.Winner, df.Loser, df.Surface, df.Comment):
        ew, el = elo.get(w, 1500), elo.get(l, 1500)
        sw, sl = elo_s.get((w, s), 1500), elo_s.get((l, s), 1500)
        d_all.append(ew - el)
        d_surf.append(sw - sl)
        nw.append(n.get(w, 0))
        nl.append(n.get(l, 0))
        if com.startswith("Completed"):          # pas de mise à jour sur abandon / forfait
            p = 1 / (1 + 10 ** ((el - ew) / 400))
            elo[w] = ew + k(n.get(w, 0)) * (1 - p)
            elo[l] = el - k(n.get(l, 0)) * (1 - p)
            ps = 1 / (1 + 10 ** ((sl - sw) / 400))
            elo_s[(w, s)] = sw + k(n_s.get((w, s), 0)) * (1 - ps)
            elo_s[(l, s)] = sl - k(n_s.get((l, s), 0)) * (1 - ps)
            n[w], n[l] = n.get(w, 0) + 1, n.get(l, 0) + 1
            n_s[(w, s)], n_s[(l, s)] = n_s.get((w, s), 0) + 1, n_s.get((l, s), 0) + 1
    df = df.copy()
    c = np.log(10) / 400
    df["f_elo"] = np.array(d_all) * c
    df["f_elo_surf"] = np.array(d_surf) * c
    df["f_bo5"] = df.f_elo * (df["Best of"] == 5)      # en 3 sets gagnants, le favori gagne plus souvent
    df["f_rank"] = np.log(df.LRank.fillna(2000) / df.WRank.fillna(2000))
    df["n_min"] = np.minimum(nw, nl)
    return df


FEATS = ["f_elo", "f_elo_surf", "f_bo5", "f_rank"]


def fit_logit(X, l2=0.1):
    """Régression logistique symétrique (le joueur A gagne avec proba sigmoid(Xw))."""
    def f(w):
        z = X @ w
        ll = -np.logaddexp(0, -z)
        g = X.T @ (1 / (1 + np.exp(z)))
        return -ll.sum() + l2 * w @ w, -g + 2 * l2 * w
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def fair(df, src):
    w, l = ODDS[src]
    if w not in df:
        return np.full(len(df), np.nan)
    iw, il = 1 / df[w], 1 / df[l]
    return (iw / (iw + il)).to_numpy()


def walk_forward(df, first_year, min_matches=20, market_weight=0.0, close="PS"):
    df = elo_features(df)
    out = []
    for y in sorted(df.Year.unique()):
        if y < first_year:
            continue
        train = df[(df.Year < y) & (df.n_min >= min_matches) & df.Comment.str.startswith("Completed")]
        w = fit_logit(train[FEATS].to_numpy())
        test = df[(df.Year == y) & (df.n_min >= min_matches) & ~df.Comment.str.contains("Walkover")].copy()
        z = test[FEATS].to_numpy() @ w
        if market_weight > 0:
            pm = np.clip(fair(test, close), 1e-6, 1 - 1e-6)
            ok = ~np.isnan(pm)
            z[ok] = (1 - market_weight) * z[ok] + market_weight * np.log(pm[ok] / (1 - pm[ok]))
        test["p_w"] = 1 / (1 + np.exp(-z))
        out.append(test)
        print(f"  {y} : {len(test)} matchs prédits | poids {dict(zip(FEATS, [round(float(v), 2) for v in w]))}")
    return pd.concat(out)


# ------------------------------------------------------------------ backtest
def simulate(pred, bet="B365", close="PS", min_edge=0.05, max_odds=5.0):
    ow, ol = ODDS[bet]
    cw, cl = ODDS[close]
    pred = pred.dropna(subset=[ow, ol]).copy()
    e_w = pred.p_w * pred[ow] - 1
    e_l = (1 - pred.p_w) * pred[ol] - 1
    e_w[pred[ow] > max_odds] = -np.inf
    e_l[pred[ol] > max_odds] = -np.inf
    side_w = e_w >= e_l
    edge = np.where(side_w, e_w, e_l)
    sel = edge > min_edge
    b = pred[sel].copy()
    sw = side_w[sel].to_numpy()
    b["Pari_sur"] = np.where(sw, b.Winner, b.Loser)
    b["Gagne"] = sw
    b["Cote"] = np.where(sw, b[ow], b[ol])
    b["Edge"] = edge[sel]
    pc = fair(b, close)
    b["CLV"] = b.Cote / np.where(sw, 1 / pc, 1 / (1 - pc)) - 1
    b["Gain"] = np.where(sw, b.Cote - 1, -1.0)
    b["Cumul"] = b.Gain.cumsum()
    return b


def summarize(b):
    if b.empty:
        return "aucun pari"
    g = b.Gain.to_numpy()
    t = g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("nan")
    clv = b.CLV.dropna()
    return (f"{len(b):>5} paris | réussite {b.Gagne.mean():.1%} | cote moy. {b.Cote.mean():.2f} | "
            f"ROI {g.mean():+.1%} | t={t:.2f} | CLV {clv.mean():+.1%} ({(clv > 0).mean():.0%} > clôture)")


def report(pred, args, tag):
    pc = fair(pred, args.close)
    ok = ~np.isnan(pc)
    ll = lambda p: -np.mean(np.log(np.clip(p, 1e-12, 1)))
    print("\n=== Précision (plus bas = meilleur) ===")
    print(f"  matchs                 {ok.sum()}")
    print(f"  logloss modèle         {ll(pred.p_w.to_numpy()[ok]):.4f}")
    print(f"  logloss {args.close:<5} (marché)  {ll(pc[ok]):.4f}")

    print(f"\n=== Value betting (cotes {args.bet}, CLV mesurée contre {args.close}) ===")
    for e in (0.02, 0.05, 0.10, 0.15):
        print(f"  edge > {e:>3.0%} : {summarize(simulate(pred, args.bet, args.close, e, args.max_odds))}")

    b = simulate(pred, args.bet, args.close, args.min_edge, args.max_odds)
    os.makedirs(OUT_DIR, exist_ok=True)
    b[["Date", "Tournament", "Surface", "Winner", "Loser", "Pari_sur", "Cote", "Edge", "CLV", "Gain",
       "Cumul"]].to_csv(os.path.join(OUT_DIR, f"paris_{tag}.csv"), index=False, float_format="%.4f")
    print(f"\nFichiers écrits dans {OUT_DIR}")
    print("""
Comment lire :
  - logloss modèle > logloss marché : le marché est plus précis que le modèle.
  - CLV moyenne > 0 de façon régulière = vrai avantage. Sinon le ROI est surtout de la chance.""")


def demo_data(seed=0):
    rng = np.random.default_rng(seed)
    players = [f"Joueur {i}" for i in range(150)]
    skill = rng.normal(0, 1, 150)
    rows = []
    for y in range(2019, 2025):
        for k in range(2500):
            i, j = rng.choice(150, 2, replace=False)
            skill += rng.normal(0, 0.01, 150)
            p = 1 / (1 + np.exp(-(skill[i] - skill[j])))
            w, l = (i, j) if rng.random() < p else (j, i)
            pw = 1 / (1 + np.exp(-(skill[w] - skill[l]) - rng.normal(0, 0.15)))
            pb = 1 / (1 + np.exp(-np.log(pw / (1 - pw)) - rng.normal(0, 0.10)))   # Bet365 ~ Pinnacle + bruit
            rows.append({"Date": pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=k // 7), "Year": y,
                         "Tournament": "Demo", "Surface": rng.choice(["Hard", "Clay", "Grass"]),
                         "Best of": 3, "Winner": players[w], "Loser": players[l], "Comment": "Completed",
                         "WRank": max(1, int(np.exp(4.5 - 0.8 * skill[w] + rng.normal(0, 0.8)))),
                         "LRank": max(1, int(np.exp(4.5 - 0.8 * skill[l] + rng.normal(0, 0.8)))),
                         "PSW": round(1 / pw / 1.025, 2),
                         "PSL": round(1 / (1 - pw) / 1.025, 2),
                         "B365W": round(1 / pb / 1.05, 2), "B365L": round(1 / (1 - pb) / 1.05, 2)})
    df = pd.DataFrame(rows)
    df["_ord"] = np.arange(len(df))
    return df


def main():
    ap = argparse.ArgumentParser(description="Tennis : Elo + backtest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backtest", "demo"):
        p = sub.add_parser(name)
        p.add_argument("--circuit", choices=["atp", "wta"], default="atp")
        p.add_argument("--debut", type=int, default=2018, help="première saison utilisée")
        p.add_argument("--fin", type=int, default=2026)
        p.add_argument("--paris-des", type=int, default=2020, help="première saison des paris simulés")
        p.add_argument("--bet", default="B365", choices=list(ODDS))
        p.add_argument("--close", default="PS", choices=list(ODDS))
        p.add_argument("--min-edge", type=float, default=0.05)
        p.add_argument("--max-odds", type=float, default=5.0)
        p.add_argument("--market-weight", type=float, default=0.0)
    args = ap.parse_args()
    if args.cmd == "demo":
        df, first, tag = demo_data(), 2021, "demo"
    else:
        df = load(args.circuit, range(args.debut, args.fin + 1))
        print(f"{len(df)} matchs chargés ({df.Date.min().date()} -> {df.Date.max().date()})")
        first, tag = args.paris_des, args.circuit
    pred = walk_forward(df, first, market_weight=args.market_weight, close=args.close)
    report(pred, args, tag)


if __name__ == "__main__":
    main()
