"""
Récupération des xG (expected goals) par match depuis understat.com
et rattachement aux matchs de football-data.co.uk.

Championnats disponibles : Ligue 1 (F1), Premier League (E0), Liga (SP1),
Bundesliga (D1), Serie A (I1). Pas de xG pour la Ligue 2 ni la Championship.
"""
import gzip
import json
import os
import urllib.request
from collections import Counter, defaultdict

import pandas as pd

from data import DATA_DIR

UNDERSTAT_LEAGUES = {"F1": "Ligue_1", "E0": "EPL", "SP1": "La_liga",
                     "D1": "Bundesliga", "I1": "Serie_A"}


def _fetch(league_slug, year):
    url = f"https://understat.com/getLeagueData/{league_slug}/{year}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": f"https://understat.com/league/{league_slug}/{year}",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    if raw[:2] == b"\x1f\x8b":           # réponse compressée
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")
    try:
        dates = json.loads(text)["dates"]
    except (ValueError, KeyError):
        dates = _parse_html(league_slug, year)
    if not dates:
        raise SystemExit(
            f"\nImpossible de récupérer les xG sur understat.com ({league_slug} {year}).\n"
            "Le site est peut-être en maintenance : ouvre https://understat.com dans ton navigateur.\n"
            "Relance la commande quand il refonctionne (les données déjà téléchargées sont gardées).")
    return dates


def _parse_html(league_slug, year):
    """Ancien format : les données sont intégrées dans la page HTML (variable datesData)."""
    import codecs
    import re
    try:
        req = urllib.request.Request(f"https://understat.com/league/{league_slug}/{year}",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            html = r.read().decode("utf-8", errors="replace")
        m = re.search(r"datesData\s*=\s*JSON\.parse\('(.+?)'\)", html)
        return json.loads(codecs.decode(m.group(1), "unicode_escape")) if m else []
    except Exception:
        return []


def load_understat(league, seasons, refresh=False):
    if league not in UNDERSTAT_LEAGUES:
        raise SystemExit(f"Pas de xG disponibles pour {league}. "
                         f"Championnats possibles : {', '.join(UNDERSTAT_LEAGUES)}")
    slug = UNDERSTAT_LEAGUES[league]
    rows = []
    for s in seasons:
        year = 2000 + int(s[:2])         # "2324" -> 2023 (Understat = année de début)
        path = os.path.join(DATA_DIR, f"understat_{slug}_{year}.json")
        if refresh or not os.path.exists(path) or os.path.getsize(path) < 10:
            print(f"  téléchargement xG {slug} {year} ...")
            dates = _fetch(slug, year)          # on télécharge AVANT d'écrire le fichier
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(dates, f)
        with open(path, encoding="utf-8") as f:
            for m in json.load(f):
                if not m.get("isResult"):
                    continue
                rows.append({
                    "Date": pd.Timestamp(m["datetime"]).normalize(),
                    "us_h": m["h"]["title"], "us_a": m["a"]["title"],
                    "gh": int(m["goals"]["h"]), "ga": int(m["goals"]["a"]),
                    "xGH": float(m["xG"]["h"]), "xGA": float(m["xG"]["a"]),
                })
    return pd.DataFrame(rows)


def _team_mapping(fd, us):
    """
    Les noms d'équipes diffèrent entre les deux sites ("Paris SG" / "Paris Saint Germain").
    On les associe automatiquement : mêmes dates (± 1 jour) et même score.
    """
    votes = defaultdict(Counter)
    fd_day = fd.assign(Day=fd.Date.dt.normalize())
    for shift in (-1, 0, 1):
        u = us.assign(Day=us.Date + pd.Timedelta(days=shift))
        j = fd_day.merge(u, left_on=["Day", "FTHG", "FTAG"], right_on=["Day", "gh", "ga"])
        for _, r in j.iterrows():
            votes[r.HomeTeam][r.us_h] += 1
            votes[r.AwayTeam][r.us_a] += 1
    return {t: c.most_common(1)[0][0] for t, c in votes.items() if c}


def add_xg(df, league, seasons, refresh=False):
    """Ajoute les colonnes xGH / xGA (NaN si le match n'a pas été retrouvé)."""
    us = load_understat(league, seasons, refresh=refresh)
    mapping = _team_mapping(df.dropna(subset=["FTHG", "FTAG"]), us)
    us = us.rename(columns={"us_h": "uh", "us_a": "ua"})
    out = df.copy()
    out["uh"] = out.HomeTeam.map(mapping)
    out["ua"] = out.AwayTeam.map(mapping)
    out["Day"] = out.Date.dt.normalize()
    out["xGH"] = float("nan")
    out["xGA"] = float("nan")
    for shift in (0, -1, 1):              # date exacte d'abord, puis ± 1 jour
        u = us.assign(Day=us.Date + pd.Timedelta(days=shift))[["Day", "uh", "ua", "xGH", "xGA"]]
        todo = out.xGH.isna()
        j = out.loc[todo, ["Day", "uh", "ua"]].reset_index().merge(u, on=["Day", "uh", "ua"])
        j = j.drop_duplicates("index").set_index("index")
        out.loc[j.index, "xGH"] = j.xGH
        out.loc[j.index, "xGA"] = j.xGA
    played = out.FTHG.notna()
    rate = out.loc[played, "xGH"].notna().mean()
    print(f"  xG trouvés pour {rate:.0%} des matchs joués")
    missing = sorted(set(df.HomeTeam) - set(mapping))
    if missing:
        print(f"  équipes sans correspondance xG : {', '.join(missing)}")
    return out.drop(columns=["uh", "ua", "Day"])
