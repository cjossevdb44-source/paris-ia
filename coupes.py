"""
Coupes d'Europe (Ligue des champions, Ligue Europa, Ligue Conférence) via The Odds API.

football-data.co.uk ne couvre pas les coupes : on récupère ici les matchs à venir, leurs cotes
(Pinnacle en priorité, sinon moyenne des bookmakers européens) et les résultats récents.
Les équipes venant de championnats différents, le modèle Dixon-Coles ne peut pas les comparer :
les probabilités viennent du marché seul (sans la marge), puis toute la grille des scores est
déduite de la même façon que pour les championnats.

Clé API : variable d'environnement ODDS_API_KEY (secret GitHub). Sans clé, les coupes sont ignorées.
Pour économiser l'offre gratuite (500 crédits / mois), les coupes ne sont interrogées que les jours
de match (et le lendemain, pour les scores), une fois par jour ; sinon une fois par semaine pour
découvrir les prochaines journées. Les autres passages réutilisent le cache public/coupes_cache.json.
"""
import difflib
import json
import os
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from probas import dc_matrix, fit_to_target, markets, rescale

API = "https://api.the-odds-api.com/v4/sports"
COUPES = {
    "UCL": ("soccer_uefa_champs_league", "Ligue des champions"),
    "UEL": ("soccer_uefa_europa_league", "Ligue Europa"),
    "UECL": ("soccer_uefa_europa_conference_league", "Ligue Conférence"),
}
RHO = -0.05            # correction des petits scores, valeur typique
INTERVALLE_H = 20      # une interrogation de l'API par jour au maximum
DECOUVERTE_J = 6       # sans match prévu, une interrogation par semaine pour découvrir le calendrier

# noms The Odds API -> noms football-data.co.uk (pour relier aux fiches équipes)
ALIAS = {
    "paris saint germain": "Paris SG", "inter milan": "Inter", "ac milan": "Milan",
    "atletico madrid": "Ath Madrid", "athletic bilbao": "Ath Bilbao", "manchester city": "Man City",
    "manchester united": "Man United", "tottenham hotspur": "Tottenham", "borussia dortmund": "Dortmund",
    "bayer leverkusen": "Leverkusen", "sporting lisbon": "Sp Lisbon", "sporting cp": "Sp Lisbon",
    "fc porto": "Porto", "olympique marseille": "Marseille", "olympique lyonnais": "Lyon",
    "as monaco": "Monaco", "lille osc": "Lille", "newcastle united": "Newcastle",
    "nottingham forest": "Nott'm Forest", "real sociedad": "Sociedad", "celta vigo": "Celta",
    "eintracht frankfurt": "Ein Frankfurt", "sporting braga": "Braga", "sc braga": "Braga",
    "olympiacos": "Olympiakos", "union saint gilloise": "St. Gilloise", "rc lens": "Lens",
    "stade rennais": "Rennes", "ogc nice": "Nice", "as roma": "Roma", "ss lazio": "Lazio",
    "real betis": "Betis", "vfb stuttgart": "Stuttgart", "borussia monchengladbach": "M'gladbach",
    "west ham united": "West Ham", "aston villa": "Aston Villa", "brighton and hove albion": "Brighton",
    "wolverhampton wanderers": "Wolves", "psv eindhoven": "PSV Eindhoven", "az alkmaar": "AZ Alkmaar",
    "bodo glimt": None, "fk bodo glimt": None,
}
MOTS_VIDES = {"fc", "cf", "ac", "sc", "afc", "club", "de", "the", "as", "sv", "fk", "cd", "ud", "sl", "1"}


def _norm(t):
    t = unicodedata.normalize("NFD", t).encode("ascii", "ignore").decode().lower()
    t = "".join(c if c.isalnum() else " " for c in t)
    return " ".join(w for w in t.split() if w not in MOTS_VIDES)


def relier_nom(nom, candidats):
    """
    Nom The Odds API -> nom football-data parmi `candidats` (liste de noms), ou None.
    Si un même nom existe dans plusieurs championnats, renvoie None (ambigu).
    """
    cible = ALIAS.get(" ".join(unicodedata.normalize("NFD", nom).encode("ascii", "ignore")
                               .decode().lower().replace("-", " ").split()), "absent")
    if cible is None:
        return None
    candidats = list(candidats)
    if cible != "absent" and candidats.count(cible) == 1:
        return cible
    par_norm = {}
    for n in candidats:
        par_norm.setdefault(_norm(n), []).append(n)
    cle = _norm(nom)
    if cle in par_norm and len(par_norm[cle]) == 1:
        return par_norm[cle][0]
    proche = difflib.get_close_matches(cle, list(par_norm), n=1, cutoff=0.85)
    if proche and len(par_norm[proche[0]]) == 1:
        return par_norm[proche[0]][0]
    return None


def relier_equipe(nom, cartes):
    """Cherche la fiche équipe (football-data) correspondant à un nom The Odds API."""
    par_nom = {}
    for cid, c in cartes.items():
        par_nom.setdefault(c["nom"], []).append(cid)
    trouve = relier_nom(nom, [n for n, ids in par_nom.items() for _ in ids])
    return par_nom[trouve][0] if trouve and len(par_nom[trouve]) == 1 else None


def cotes_bookmaker(event, cle="winamax_fr"):
    """Cotes d'un bookmaker pour un match : {"1", "N", "2", "+2.5", "-2.5"} (celles disponibles)."""
    for b in event.get("bookmakers", []):
        if b.get("key") != cle:
            continue
        cotes = {}
        for mk in b.get("markets", []):
            if mk["key"] == "h2h":
                for x in mk["outcomes"]:
                    code = "1" if x["name"] == event["home_team"] else "2" if x["name"] == event["away_team"] else "N"
                    cotes[code] = x["price"]
            elif mk["key"] == "totals":
                for x in mk["outcomes"]:
                    if x.get("point") == 2.5:
                        cotes["+2.5" if x["name"] == "Over" else "-2.5"] = x["price"]
        return cotes or None
    return None


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "paris-ia"})
    with urllib.request.urlopen(req, timeout=30) as r:
        restant = r.headers.get("x-requests-remaining")
        data = json.loads(r.read().decode("utf-8"))
    return data, restant


def _cotes_justes(event):
    """Probabilités 1/N/2 et Plus 2,5 sans marge : Pinnacle si dispo, sinon moyenne des bookmakers."""
    p1n2, pover, sources = [], [], []
    for b in event.get("bookmakers", []):
        for mk in b.get("markets", []):
            if mk["key"] == "h2h":
                o = {x["name"]: x["price"] for x in mk["outcomes"]}
                if {event["home_team"], event["away_team"], "Draw"} <= set(o):
                    inv = np.array([1 / o[event["home_team"]], 1 / o["Draw"], 1 / o[event["away_team"]]])
                    p1n2.append((b["key"], inv / inv.sum()))
            elif mk["key"] == "totals":
                o = {x["name"]: x["price"] for x in mk["outcomes"] if x.get("point") == 2.5}
                if {"Over", "Under"} <= set(o):
                    inv = np.array([1 / o["Over"], 1 / o["Under"]])
                    pover.append((b["key"], (inv / inv.sum())[0]))
    def choisir(liste):
        if not liste:
            return None, None
        pin = [v for k, v in liste if k == "pinnacle"]
        if pin:
            return pin[0], "Pinnacle"
        return np.mean([v for _, v in liste], axis=0), f"moyenne de {len(liste)} bookmakers"
    a, src = choisir(p1n2)
    b, _ = choisir(pover)
    return a, b, src


def cotes_moyennes(event):
    """Cote moyenne des bookmakers pour chaque issue (1, N, 2, +2.5, -2.5)."""
    cumul = {}
    for b in event.get("bookmakers", []):
        for code, v in (cotes_bookmaker(event, b["key"]) or {}).items():
            cumul.setdefault(code, []).append(v)
    return {k: round(float(np.mean(v)), 2) for k, v in cumul.items()} or None


def _match_coupe(code, nom_coupe, ev, cartes):
    t1n2, tover, src = _cotes_justes(ev)
    if t1n2 is None:
        return None
    lam, mu = fit_to_target(1.4, 1.1, RHO, t1n2, tover)
    grid = rescale(dc_matrix(lam, mu, RHO), t1n2, tover)
    mk = markets(grid)
    debut = pd.Timestamp(ev["commence_time"]).tz_convert("Europe/Paris")
    r3 = lambda x: round(float(x), 3)
    return {
        "id": f"{code}-{ev['id']}",
        "championnat": code, "championnat_nom": nom_coupe, "pays": "Europe",
        "date": f"{debut:%Y-%m-%d}", "heure": f"{debut:%H:%M}",
        "domicile": ev["home_team"], "exterieur": ev["away_team"],
        "id_dom": relier_equipe(ev["home_team"], cartes), "id_ext": relier_equipe(ev["away_team"], cartes),
        "p1": r3(mk["p1"]), "pN": r3(mk["pN"]), "p2": r3(mk["p2"]),
        "plus15": r3(mk["plus15"]), "plus25": r3(mk["plus25"]), "plus35": r3(mk["plus35"]),
        "les2marquent": r3(mk["btts"]),
        "scores": [{"score": f"{i}-{j}", "p": r3(p)} for (i, j), p in mk["scores"]],
        "buts_attendus": [round(float(lam), 2), round(float(mu), 2)],
        "grille": [[round(float(v), 4) for v in ligne] for ligne in grid[:7, :7]],
        "source": f"marché seul ({src})",
        "marche_1n2": [r3(v) for v in t1n2], "modele_1n2": None,
        "winamax": cotes_bookmaker(ev, "winamax_fr"),
        "cotes_moy": cotes_moyennes(ev),
        "winamax_maj": datetime.now(timezone.utc).isoformat(timespec="minutes"),
    }


def coupes(cache_path, cartes, jours=7):
    """
    Renvoie (matchs à venir, résultats {id du match: [buts dom, buts ext]}).
    N'appelle l'API qu'une fois par jour ; sinon réutilise le cache.
    """
    cle = os.environ.get("ODDS_API_KEY", "").strip()
    cache = {"maj": None, "matchs": [], "resultats": {}}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    maintenant = datetime.now(timezone.utc)
    age = maintenant - datetime.fromisoformat(cache["maj"]) if cache.get("maj") else None
    aujourd_hui = pd.Timestamp.now(tz="Europe/Paris").date()
    jours_match = {pd.Timestamp(m["date"]).date() for m in cache.get("matchs", [])}
    jour_utile = aujourd_hui in jours_match or (aujourd_hui - timedelta(days=1)) in jours_match
    a_interroger = (age is None                                          # premier passage
                    or age > timedelta(days=DECOUVERTE_J)                # découverte hebdomadaire
                    or (jour_utile and age > timedelta(hours=INTERVALLE_H)))

    if cle and a_interroger:
        matchs, resultats, restant = [], dict(cache.get("resultats", {})), None
        for code, (sport, nom) in COUPES.items():
            try:
                q = urllib.parse.urlencode({"apiKey": cle, "regions": "eu", "markets": "h2h,totals",
                                            "oddsFormat": "decimal"})
                events, restant = _get(f"{API}/{sport}/odds/?{q}")
                for ev in events:
                    m = _match_coupe(code, nom, ev, cartes)
                    if m:
                        matchs.append(m)
                q = urllib.parse.urlencode({"apiKey": cle, "daysFrom": 3})
                scores, restant = _get(f"{API}/{sport}/scores/?{q}")
                for s in scores:
                    if s.get("completed") and s.get("scores"):
                        sc = {x["name"]: int(x["score"]) for x in s["scores"]}
                        if s["home_team"] in sc and s["away_team"] in sc:
                            resultats[f"{code}-{s['id']}"] = [sc[s["home_team"]], sc[s["away_team"]]]
                print(f"  {code} : {sum(1 for m in matchs if m['championnat'] == code)} matchs")
            except Exception as e:
                print(f"  {code} : erreur API ({e})")
        print(f"  The Odds API : crédits restants ce mois-ci = {restant}")
        cache = {"maj": maintenant.isoformat(timespec="seconds"), "matchs": matchs, "resultats": resultats}
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, separators=(",", ":"))
    elif not cle:
        print("  Coupes d'Europe : pas de clé ODDS_API_KEY, ignorées")
    else:
        print(f"  Coupes d'Europe : cache du {cache['maj']} réutilisé "
              "(relevé seulement les jours de match, le lendemain et une fois par semaine)")

    # on ne garde que les matchs pas encore commencés et dans l'horizon demandé
    limite = pd.Timestamp.now(tz="Europe/Paris") + pd.Timedelta(days=jours)
    a_venir = [m for m in cache.get("matchs", [])
               if pd.Timestamp(f"{m['date']} {m['heure']}").tz_localize("Europe/Paris") <= limite]
    for m in a_venir:          # les fiches équipes ont pu changer depuis la mise en cache
        m["id_dom"] = relier_equipe(m["domicile"], cartes)
        m["id_ext"] = relier_equipe(m["exterieur"], cartes)
    return a_venir, cache.get("resultats", {})
