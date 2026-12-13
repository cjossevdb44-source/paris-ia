"""
Cotes Winamax pour certains championnats (The Odds API, région "eu" qui inclut winamax_fr).

Une interrogation par jour au maximum et par championnat, seulement s'il y a des matchs à venir.
Coût : 2 crédits (1/N/2 + plus/moins de buts) par championnat et par jour.
Les cotes sont rattachées aux matchs de football-data par le nom des équipes et la date.
"""
import json
import os
import urllib.parse
from datetime import datetime, timedelta, timezone

import pandas as pd

from coupes import API, _get, cotes_bookmaker, relier_nom

LIGUES = {"F1": "soccer_france_ligue_one", "E0": "soccer_epl"}
INTERVALLE_H = 20


def _charger(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"ligues": {}}


def ajouter_cotes(cache_path, matchs):
    """Ajoute `winamax` (et `winamax_maj`) aux matchs des championnats suivis."""
    cle = os.environ.get("ODDS_API_KEY", "").strip()
    cache = _charger(cache_path)
    maintenant = datetime.now(timezone.utc)
    a_venir = {m["championnat"] for m in matchs}

    for lg, sport in LIGUES.items():
        if lg not in a_venir or not cle:
            continue
        info = cache["ligues"].get(lg, {})
        if info.get("maj") and maintenant - datetime.fromisoformat(info["maj"]) < timedelta(hours=INTERVALLE_H):
            continue
        try:
            q = urllib.parse.urlencode({"apiKey": cle, "regions": "eu", "markets": "h2h,totals",
                                        "oddsFormat": "decimal"})
            events, restant = _get(f"{API}/{sport}/odds/?{q}")
            cache["ligues"][lg] = {
                "maj": maintenant.isoformat(timespec="minutes"),
                "matchs": [{"dom": ev["home_team"], "ext": ev["away_team"], "debut": ev["commence_time"],
                            "cotes": cotes_bookmaker(ev, "winamax_fr")} for ev in events],
            }
            print(f"  Winamax {lg} : {len(events)} matchs relevés (crédits restants : {restant})")
        except Exception as e:
            print(f"  Winamax {lg} : erreur API ({e})")

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, separators=(",", ":"))

    # rattachement aux matchs de l'appli
    relies = 0
    for lg, info in cache["ligues"].items():
        noms = sorted({n for m in matchs if m["championnat"] == lg for n in (m["domicile"], m["exterieur"])})
        index = {}
        for ev in info.get("matchs", []):
            if not ev["cotes"]:
                continue
            d, e = relier_nom(ev["dom"], noms), relier_nom(ev["ext"], noms)
            if d and e:
                jour = pd.Timestamp(ev["debut"]).tz_convert("Europe/Paris").date()
                index[(d, e)] = (jour, ev["cotes"])
        for m in matchs:
            if m["championnat"] != lg or (m["domicile"], m["exterieur"]) not in index:
                continue
            jour, cotes = index[(m["domicile"], m["exterieur"])]
            if abs((pd.Timestamp(m["date"]).date() - jour).days) <= 1:
                m["winamax"] = cotes
                m["winamax_maj"] = info["maj"]
                relies += 1
    if cache["ligues"]:
        print(f"  Winamax : cotes rattachées à {relies} matchs de championnat")
