"""
Paris IA — modèle de probabilités + backtest de value betting.

Exemples :
  python main.py demo
  python main.py backtest --league F1 --seasons 2122 2223 2324 2425 2526 --start 2023-08-01
  python main.py probas --leagues F1 E0      (probabilités des matchs des 7 prochains jours)
  python main.py backtest --league F1 --bet Max --xg-weight 0.5
  python main.py scan                       (tous les championnats, 1N2 + Plus/Moins 2,5)
"""
import argparse
import os

import numpy as np
import pandas as pd

from backtest import (evaluate_probabilities, ou_logloss, plot_equity, random_clv,
                      simulate_bets, simulate_ou, summarize, walk_forward)
from data import LEAGUES, OU_SOURCES, add_form, fair_probs, load_fixtures, load_league, odds
from model import DixonColes

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")


def fmt(d):
    lines = []
    for k, v in d.items():
        if isinstance(v, float):
            if k in ("ROI", "CLV_moyenne"):
                v = f"{v:+.2%}"
            elif k in ("taux_reussite", "pct_bat_cloture"):
                v = f"{v:.1%}"
            else:
                v = f"{v:.3f}"
        lines.append(f"  {k:<24} {v}")
    return "\n".join(lines)


def form_arg(v):
    return v if v == "auto" else float(0 if v == "off" else v)


def print_form(beta, n):
    print(f"\n=== Poids de la forme ({n} derniers matchs) ===")
    print(f"  coefficient forme        {beta:+.3f}")
    print(f"  -> une équipe avec +1 but de différence de buts par match sur ses {n} derniers")
    print(f"     voit ses buts attendus multipliés par {np.exp(beta):.2f}"
          f" (en plus de son niveau de fond)")
    print("     (0 = la forme récente n'apporte rien de plus que le niveau de fond)")


def report(preds, args, tag):
    os.makedirs(OUT_DIR, exist_ok=True)
    if form_arg(args.form) != 0:
        print_form(preds.attrs.get("beta_moyen", 0.0), args.form_n)
    print("\n=== Précision des probabilités (plus bas = meilleur) ===")
    print(fmt(evaluate_probabilities(preds, args.close)))

    bets = simulate_bets(preds, bet_source=args.bet, close_source=args.close,
                         min_edge=args.min_edge, max_odds=args.max_odds,
                         market_weight=args.market_weight, staking=args.staking)
    print(f"\n=== Value betting (edge > {args.min_edge:.0%}, cotes {args.bet}) ===")
    print(fmt(summarize(bets)))

    print("\n=== Sensibilité au seuil d'edge ===")
    for e in (0.02, 0.05, 0.10, 0.15):
        s = summarize(simulate_bets(preds, args.bet, args.close, e, args.max_odds,
                                    args.market_weight))
        if s["paris"]:
            print(f"  edge > {e:>4.0%} : {s['paris']:>4} paris | ROI {s['ROI']:+.1%} "
                  f"| CLV {s['CLV_moyenne']:+.1%} | t={s['t_stat_ROI']:.2f}")

    print(f"  (référence) CLV d'un pari au hasard aux cotes {args.bet} : "
          f"{random_clv(preds, '1x2', args.bet, args.close):+.2%}")

    ou_bet = args.bet if args.bet in OU_SOURCES and all(c in preds for c in OU_SOURCES[args.bet]) else "Max"
    n, llm, llc = ou_logloss(preds, args.close)
    if n:
        print(f"\n=== Plus / Moins de 2,5 buts (cotes {ou_bet}) ===")
        print(f"  précision modèle {llm:.4f} | marché clôture {llc:.4f}  ({n} matchs)")
        for e in (0.02, 0.05, 0.10):
            s_ = summarize(simulate_ou(preds, ou_bet, args.close, e, args.max_odds))
            if s_["paris"]:
                print(f"  edge > {e:>4.0%} : {s_['paris']:>4} paris | ROI {s_['ROI']:+.1%} "
                      f"| CLV {s_['CLV_moyenne']:+.1%} | t={s_['t_stat_ROI']:.2f}")
        rc = random_clv(preds, 'ou', ou_bet, args.close)
        if pd.notna(rc):
            print(f"  (référence) CLV d'un pari au hasard : {rc:+.2%}")

    bets.to_csv(os.path.join(OUT_DIR, f"paris_{tag}.csv"), index=False, float_format="%.4f")
    if len(bets):
        plot_equity(bets, os.path.join(OUT_DIR, f"courbe_{tag}.png"), f"Gain cumulé — {tag}")
    print(f"\nFichiers écrits dans {OUT_DIR}")
    print(VERDICT)


VERDICT = """
Comment lire ces résultats :
  - Si logloss_modele > logloss_marche_cloture : le marché est plus précis que le modèle.
  - CLV moyenne > 0 de façon régulière = vrai avantage. CLV <= 0 = le ROI est surtout de la chance.
  - t_stat_ROI < 2 : le résultat n'est pas statistiquement fiable (il faut plus de paris).
"""


def cmd_demo(args):
    from synthetic import make_league
    df = make_league()
    print(f"Championnat fictif : {len(df)} matchs")
    preds = walk_forward(df, start_date=df.Date.min() + pd.Timedelta(days=365),
                         form_weight=form_arg(args.form), form_n=args.form_n)
    report(preds, args, "demo")


def cmd_backtest(args):
    df = load_league(args.league, args.seasons, refresh=args.refresh)
    print(f"{len(df)} matchs chargés ({df.Date.min().date()} -> {df.Date.max().date()})")
    if args.xg_weight > 0:
        from xg import add_xg
        df = add_xg(df, args.league, args.seasons, refresh=args.refresh)
    preds = walk_forward(df, start_date=args.start, xi=args.xi, ridge=args.ridge,
                         form_weight=form_arg(args.form), form_n=args.form_n,
                         xg_weight=args.xg_weight)
    report(preds, args, f"{args.league}")


def cmd_scan(args):
    """Teste le modèle sur tous les championnats, en 1/N/2 et en Plus/Moins 2,5."""
    split = pd.Timestamp(args.split)
    rows = []
    for lg in args.leagues:
        try:
            df = load_league(lg, args.seasons)
        except Exception as e:
            print(f"  {lg} : données indisponibles ({e})")
            continue
        print(f"  {lg} {LEAGUES.get(lg, '')} : {len(df)} matchs, calcul en cours...")
        try:
            preds = walk_forward(df, start_date=args.start, verbose=False)
        except Exception as e:
            print(f"    échec : {e}")
            continue
        for kind in ("1x2", "ou"):
            if kind == "1x2":
                ev = evaluate_probabilities(preds, args.close)
                llm, llc = ev["logloss_modele"], ev["logloss_marche_cloture"]
                b = simulate_bets(preds, args.bet, args.close, args.min_edge, args.max_odds)
                bet_src = args.bet
            else:
                bet_src = args.bet if args.bet in OU_SOURCES else "Max"
                _, llm, llc = ou_logloss(preds, args.close)
                b = simulate_ou(preds, bet_src, args.close, args.min_edge, args.max_odds)
            if b.empty or b.CLV.isna().all():
                continue
            sm = summarize(b)
            ref = random_clv(preds, kind, bet_src, args.close)
            a, z = b[b.Date < split], b[b.Date >= split]
            rows.append({
                "champ": lg, "marché": "1N2" if kind == "1x2" else "+/-2.5",
                "préc_modèle": llm, "préc_marché": llc, "paris": sm["paris"],
                "ROI": sm["ROI"], "t": sm["t_stat_ROI"], "CLV": sm["CLV_moyenne"],
                "CLV_hasard": ref, "apport": sm["CLV_moyenne"] - ref,
                "CLV_avant": a.CLV.mean() if len(a) else np.nan,
                "CLV_après": z.CLV.mean() if len(z) else np.nan,
            })
    if not rows:
        raise SystemExit("Aucun résultat.")
    res = pd.DataFrame(rows).sort_values("apport", ascending=False)
    pct = lambda v: f"{v:+.1%}" if pd.notna(v) else "-"
    print(f"\n=== Résultats (paris aux cotes {args.bet}, edge > {args.min_edge:.0%}, "
          f"CLV contre la clôture Pinnacle) ===")
    print(res.to_string(index=False, formatters={
        "préc_modèle": "{:.3f}".format, "préc_marché": "{:.3f}".format, "ROI": pct, "t": "{:.1f}".format,
        "CLV": pct, "CLV_hasard": pct, "apport": pct, "CLV_avant": pct, "CLV_après": pct}))
    os.makedirs(OUT_DIR, exist_ok=True)
    res.to_csv(os.path.join(OUT_DIR, "scan.csv"), index=False, float_format="%.4f")
    ok = res[(res.CLV_avant > 0.005) & (res.CLV_après > 0.005)]
    print(f"""
Comment lire :
  - CLV > 0 : les paris battent la cote de clôture Pinnacle -> avantage réel sur la durée.
  - apport = CLV du modèle - CLV d'un pari au hasard aux mêmes cotes (ce que la sélection ajoute).
  - Un vrai avantage doit avoir une CLV positive AVANT et APRÈS le {split.date()} (deux périodes séparées).
  - Avec {len(res)} tests, quelques lignes positives par hasard sont attendues : seule la confirmation compte.
  - Attention : la cote "Max" est la meilleure de dizaines de bookmakers, souvent pas accessibles en France.
Lignes confirmées sur les deux périodes (CLV > +0,5 %) : {len(ok)}""")
    if len(ok):
        print(ok[["champ", "marché", "paris", "ROI", "CLV_avant", "CLV_après"]].to_string(
            index=False, formatters={"ROI": pct, "CLV_avant": pct, "CLV_après": pct}))


def cmd_probas(args):
    import probas
    probas.run(args, OUT_DIR)


def main():
    ap = argparse.ArgumentParser(description="Paris IA : probabilités + backtest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bet", default="B365", help="cotes utilisées pour parier (B365, PS, Max, Avg)")
        p.add_argument("--close", default="PSC", help="cotes de clôture de référence (PSC, AvgC)")
        p.add_argument("--min-edge", type=float, default=0.05)
        p.add_argument("--max-odds", type=float, default=5.0)
        p.add_argument("--market-weight", type=float, default=0.0,
                       help="0 = modèle pur, 0.5 = moitié modèle / moitié marché")
        p.add_argument("--staking", choices=["flat", "kelly"], default="flat")
        p.add_argument("--xi", type=float, default=0.0019, help="poids de la forme récente")
        p.add_argument("--ridge", type=float, default=0.5)
        p.add_argument("--form", default="auto",
                       help="poids de la forme : auto (estimé), off, ou un nombre (ex. 0.2)")
        p.add_argument("--form-n", type=int, default=5, help="nombre de derniers matchs pour la forme")
        p.add_argument("--xg-weight", type=float, default=0.0,
                       help="part des xG : 0 = buts seuls, 0.5 = moitié xG, 1 = xG seuls "
                            "(F1, E0, SP1, D1, I1 uniquement)")

    common(sub.add_parser("demo", help="test sur un championnat fictif"))

    b = sub.add_parser("backtest", help="backtest sur données réelles")
    b.add_argument("--league", default="F1")
    b.add_argument("--seasons", nargs="+", default=["2122", "2223", "2324", "2425", "2526"])
    b.add_argument("--start", default="2023-08-01", help="date de début des paris simulés")
    b.add_argument("--refresh", action="store_true")
    common(b)

    sc = sub.add_parser("scan", help="tous les championnats, 1N2 et Plus/Moins 2,5")
    sc.add_argument("--leagues", nargs="+", default=list(LEAGUES))
    sc.add_argument("--seasons", nargs="+", default=["2122", "2223", "2324", "2425", "2526"])
    sc.add_argument("--start", default="2023-08-01")
    sc.add_argument("--split", default="2025-07-01", help="sépare deux périodes pour confirmer")
    common(sc)
    sc.set_defaults(bet="Max")

    p = sub.add_parser("probas", help="probabilités des prochains matchs")
    p.add_argument("--leagues", nargs="+", default=["F1"],
                   help="championnats, ex. F1 E0 SP1 (voir la liste dans data.py)")
    p.add_argument("--seasons", nargs="+", default=["2526", "2627"])
    p.add_argument("--jours", type=int, default=7, help="matchs des N prochains jours")
    p.add_argument("--poids-marche", type=float, default=0.8,
                   help="part du marché dans les probas (0 = modèle seul, 1 = marché seul)")
    p.add_argument("--xg-weight", type=float, default=0.0)

    args = ap.parse_args()
    {"demo": cmd_demo, "backtest": cmd_backtest, "probas": cmd_probas, "scan": cmd_scan}[args.cmd](args)


if __name__ == "__main__":
    main()
