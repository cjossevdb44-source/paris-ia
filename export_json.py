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
from equipes import team_cards
from coupes import coupes
from historique import mettre_a_jour
from portefeuille import mettre_a_jour_portefeuilles
from winamax import ajouter_cotes
from probas import league_probas, load_all_fixtures, prepare_league

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "public", "probabilites.json")
OUT_EQUIPES = os.path.join(HERE, "public", "equipes.json")
OUT_HISTO = os.path.join(HERE, "public", "historique.json")
OUT_PORTEFEUILLE = os.path.join(HERE, "public", "portefeuille.json")
CACHE_COUPES = os.path.join(HERE, "public", "coupes_cache.json")
CACHE_WINAMAX = os.path.join(HERE, "public", "winamax_cache.json")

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
    avec_matchs = set(upcoming.Div)
    print(f"Saisons {seasons} | championnats avec des matchs à venir : {', '.join(sorted(avec_matchs)) or 'aucun'}")

    matchs, cartes, resultats = [], {}, {}
    for lg in LEAGUES:
        try:
            prepared = prepare_league(lg, seasons, args)
        except Exception as e:
            print(f"  {lg} : ignoré ({e})")
            continue
        resultats[lg] = prepared[0]
        try:
            rows = league_probas(lg, seasons, fixtures, args, prepared) if lg in avec_matchs else []
        except Exception as e:
            print(f"  {lg} : probabilités impossibles ({e})")
            rows = []
        debut = len(matchs)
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
                # probabilité de chaque score : grille[buts domicile][buts extérieur], de 0 à 6 buts
                "grille": [[round(float(v), 4) for v in ligne] for ligne in r["grille"]],
                "cotes_moy": r.get("cotes_moy"),
                "source": r["source"],
                "marche_1n2": [r3(v) for v in r["marche_1n2"]] if r["marche_1n2"] else None,
                "modele_1n2": [r3(v) for v in r["modele_1n2"]] if r["modele_1n2"] else None,
            })
        prochains = {}
        for m in sorted(matchs[debut:], key=lambda m: (m["date"], m["heure"])):
            prochains.setdefault(m["domicile"], m["id"])
            prochains.setdefault(m["exterieur"], m["id"])
        try:
            cartes.update(team_cards(lg, prepared[0], prepared[1], seasons[1], prochains))
        except Exception as e:
            print(f"  {lg} : fiches équipes impossibles ({e})")
        print(f"  {lg} : {len(rows)} matchs à venir")

    # coupes d'Europe (The Odds API, si une clé est configurée)
    matchs_coupes, resultats_coupes = coupes(CACHE_COUPES, cartes, args.jours)
    matchs += matchs_coupes

    # cotes Winamax des championnats suivis (Ligue 1, Premier League)
    ajouter_cotes(CACHE_WINAMAX, matchs)

    matchs.sort(key=lambda m: (m["date"], m["heure"], m["championnat"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"mise_a_jour": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "poids_marche": args.poids_marche, "matchs": matchs}, f, ensure_ascii=False, indent=1)
    print(f"{len(matchs)} matchs écrits dans {OUT}")

    with open(OUT_EQUIPES, "w", encoding="utf-8") as f:
        json.dump({"mise_a_jour": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "equipes": cartes}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(cartes)} fiches équipes écrites dans {OUT_EQUIPES}")

    entrees = mettre_a_jour(OUT_HISTO, matchs, resultats, resultats_coupes)
    mettre_a_jour_portefeuilles(OUT_PORTEFEUILLE, matchs, entrees)


if __name__ == "__main__":
    main()
