"""
Calcule les probabilités de tous les matchs à venir (22 championnats) et écrit
public/probabilites.json, lu par l'appli mobile. Lancé chaque jour par GitHub Actions.

  python export_json.py
"""
import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd

from data import LEAGUES
from probas import league_probas, load_all_fixtures

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "public", "probabilites.json")

PAYS = {"E": "Angleterre", "SC": "Écosse", "D": "Allemagne", "I": "Italie", "SP": "Espagne",
        "F": "France", "N": "Pays-Bas", "B": "Belgique", "P": "Portugal", "T": "Turquie", "G": "Grèce"}


def seasons_now(today):
    """Saison en cours + précédente, au format football-data ("2526", "2627")."""
    y = today.year % 100 if today.month >= 7 else today.year % 100 - 1
    return [f"{y - 1:02d}{y:02d}", f"{y:02d}{y + 1:02d}"]


def heure_paris(date, heure):
    """football-data donne l'heure anglaise : conversion en heure de Paris."""
    if not isinstance(heure, str) or ":" not in heure:
        return f"{date:%Y-%m-%d}", ""
    t = pd.Timestamp(f"{date:%Y-%m-%d} {heure}").tz_localize("Europe/London").tz_convert("Europe/Paris")
    return f"{t:%Y-%m-%d}", f"{t:%H:%M}"


def r3(x):
    return round(float(x), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jours", type=int, default=7)
    ap.add_argument("--poids-marche", type=float, default=0.8)
    args = ap.parse_args()
    args.xg_weight = 0.0

    today = pd.Timestamp.today().normalize()
    seasons = seasons_now(today)
    fixtures = load_all_fixtures()
    upcoming = fixtures[(fixtures.Date >= today) & (fixtures.Date <= today + pd.Timedelta(days=args.jours))]
    leagues = [lg for lg in LEAGUES if lg in set(upcoming.Div)]
    print(f"Saisons {seasons} | championnats avec des matchs à venir : {', '.join(leagues) or 'aucun'}")

    matchs = []
    for lg in leagues:
        try:
            rows = league_probas(lg, seasons, fixtures, args)
        except Exception as e:
            print(f"  {lg} : ignoré ({e})")
            continue
        code = "".join(c for c in lg if c.isalpha())
        for r in rows:
            jour, heure = heure_paris(r["date"], r["heure"])
            matchs.append({
                "id": f"{lg}-{r['date']:%Y%m%d}-{r['dom']}-{r['ext']}".replace(" ", "_"),
                "championnat": lg,
                "championnat_nom": LEAGUES[lg],
                "pays": PAYS.get(code, ""),
                "date": jour,
                "heure": heure,
                "domicile": r["dom"],
                "exterieur": r["ext"],
                "p1": r3(r["p1"]), "pN": r3(r["pN"]), "p2": r3(r["p2"]),
                "plus15": r3(r["plus15"]), "plus25": r3(r["plus25"]), "plus35": r3(r["plus35"]),
                "les2marquent": r3(r["btts"]),
                "scores": [{"score": f"{i}-{j}", "p": r3(p)} for (i, j), p in r["scores"]],
                "buts_attendus": [round(float(r["xg_dom"]), 2), round(float(r["xg_ext"]), 2)],
                "source": r["source"],
                "marche_1n2": [r3(v) for v in r["marche_1n2"]] if r["marche_1n2"] else None,
                "modele_1n2": [r3(v) for v in r["modele_1n2"]] if r["modele_1n2"] else None,
            })
        print(f"  {lg} : {len(rows)} matchs")

    matchs.sort(key=lambda m: (m["date"], m["heure"], m["championnat"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"mise_a_jour": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "poids_marche": args.poids_marche, "matchs": matchs}, f, ensure_ascii=False, indent=1)
    print(f"{len(matchs)} matchs écrits dans {OUT}")


if __name__ == "__main__":
    main()
