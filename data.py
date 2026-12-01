"""
Chargement des données historiques de football-data.co.uk
(résultats + cotes de nombreux bookmakers, dont les cotes de CLÔTURE Pinnacle).

Codes championnats utiles :
  F1 = Ligue 1, F2 = Ligue 2, E0 = Premier League, E1 = Championship,
  D1 = Bundesliga, I1 = Serie A, SP1 = Liga, N1 = Eredivisie, P1 = Portugal
Codes saison : "2324" = 2023/24, "2425" = 2024/25, etc.
"""
import io
import os
import urllib.request

import numpy as np
import pandas as pd

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# anciens noms de colonnes -> noms actuels
ALIASES = {
    "BbMxH": "MaxH", "BbMxD": "MaxD", "BbMxA": "MaxA",
    "BbAvH": "AvgH", "BbAvD": "AvgD", "BbAvA": "AvgA",
    "BbMx>2.5": "Max>2.5", "BbMx<2.5": "Max<2.5", "BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5",
}

# cotes Plus / Moins de 2,5 buts : (plus, moins)
OU_SOURCES = {
    "B365": ("B365>2.5", "B365<2.5"),
    "PS":   ("P>2.5", "P<2.5"),
    "Max":  ("Max>2.5", "Max<2.5"),
    "Avg":  ("Avg>2.5", "Avg<2.5"),
    "PSC":  ("PC>2.5", "PC<2.5"),            # Pinnacle CLÔTURE
    "AvgC": ("AvgC>2.5", "AvgC<2.5"),
}

# championnats disponibles sur football-data.co.uk
LEAGUES = {
    "E0": "Angleterre Premier League", "E1": "Angleterre Championship", "E2": "Angleterre League One",
    "E3": "Angleterre League Two", "EC": "Angleterre National League",
    "SC0": "Écosse Premiership", "SC1": "Écosse Championship", "SC2": "Écosse League One",
    "SC3": "Écosse League Two", "D1": "Allemagne Bundesliga", "D2": "Allemagne 2. Bundesliga",
    "I1": "Italie Serie A", "I2": "Italie Serie B", "SP1": "Espagne Liga", "SP2": "Espagne Segunda",
    "F1": "France Ligue 1", "F2": "France Ligue 2", "N1": "Pays-Bas Eredivisie",
    "B1": "Belgique Pro League", "P1": "Portugal Liga", "T1": "Turquie Süper Lig", "G1": "Grèce Super League",
}

# préfixes de cotes 1X2 : (domicile, nul, extérieur)
ODDS_SOURCES = {
    "B365": ("B365H", "B365D", "B365A"),     # Bet365 (avant clôture)
    "PS":   ("PSH", "PSD", "PSA"),           # Pinnacle (avant clôture)
    "Max":  ("MaxH", "MaxD", "MaxA"),        # meilleure cote du marché
    "Avg":  ("AvgH", "AvgD", "AvgA"),        # cote moyenne
    "PSC":  ("PSCH", "PSCD", "PSCA"),        # Pinnacle CLÔTURE (référence du marché)
    "B365C": ("B365CH", "B365CD", "B365CA"),
    "AvgC": ("AvgCH", "AvgCD", "AvgCA"),
}


def _download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        content = r.read()
    with open(path, "wb") as f:
        f.write(content)


def _normalize(df):
    df = df.rename(columns=ALIASES)
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    for c in ["FTHG", "FTAG"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for cols in list(ODDS_SOURCES.values()) + list(OU_SOURCES.values()):
        for c in cols:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_league(league, seasons, refresh=False):
    """Télécharge (si besoin) et concatène plusieurs saisons d'un championnat."""
    frames = []
    for s in seasons:
        path = os.path.join(DATA_DIR, f"{league}_{s}.csv")
        if refresh or not os.path.exists(path):
            print(f"  téléchargement {league} {s} ...")
            try:
                _download(BASE_URL.format(season=s, league=league), path)
            except Exception as e:
                if os.path.exists(path):
                    print(f"    échec ({e}), version en cache utilisée")
                else:
                    print(f"    saison indisponible ({e})")
                    continue
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
        df = _normalize(df).copy()
        df["Season"] = s
        frames.append(df)
    if not frames:
        raise RuntimeError(f"aucune saison disponible pour {league}")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("Date").reset_index(drop=True)


def load_fixtures(league):
    """Matchs à venir (avec cotes actuelles) publiés par football-data.co.uk."""
    path = os.path.join(DATA_DIR, "fixtures.csv")
    _download(FIXTURES_URL, path)
    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    df.columns = [c.lstrip("﻿").lstrip("ï»¿") for c in df.columns]
    df = _normalize(df)
    return df[df["Div"] == league].reset_index(drop=True)


def odds(df, source):
    """Matrice (n, 3) des cotes H/D/A pour une source, NaN si absente."""
    cols = ODDS_SOURCES[source]
    if not all(c in df for c in cols):
        return np.full((len(df), 3), np.nan)
    return df[list(cols)].to_numpy(dtype=float)


def fair_probs(o):
    """Probabilités implicites sans la marge du bookmaker (normalisation proportionnelle)."""
    inv = 1.0 / o
    return inv / inv.sum(axis=1, keepdims=True)


def margin(o):
    return (1.0 / o).sum(axis=1) - 1.0


def add_form(df, n=5, use_xg=False):
    """
    Ajoute FormH / FormA : différence de buts moyenne de chaque équipe sur ses
    n derniers matchs (domicile + extérieur), calculée UNIQUEMENT avec les matchs
    joués avant. Ex. +1.2 = l'équipe a gagné en moyenne de 1,2 but sur ses 5 derniers.
    Ajoute aussi PtsH / PtsA : points pris sur ces n matchs (pour affichage).
    use_xg=True : la forme est mesurée en différence de xG (occasions) plutôt qu'en buts.
    """
    df = df.sort_values("Date").copy()
    gdh = df.FTHG - df.FTAG
    fdh = gdh
    if use_xg and "xGH" in df:
        fdh = (df.xGH - df.xGA).where(df.xGH.notna(), gdh)
    home = pd.DataFrame({"i": df.index, "side": "H", "Date": df.Date, "team": df.HomeTeam,
                         "gd": gdh, "fd": fdh})
    away = pd.DataFrame({"i": df.index, "side": "A", "Date": df.Date, "team": df.AwayTeam,
                         "gd": -gdh, "fd": -fdh})
    long = pd.concat([home, away]).sort_values(["Date", "i"], kind="stable")
    long["pts"] = np.select([long.gd > 0, long.gd == 0], [3, 1], 0).astype(float)
    long.loc[long.gd.isna(), "pts"] = np.nan
    g = long.groupby("team", sort=False)
    long["form"] = g.fd.transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
    long["formpts"] = g.pts.transform(lambda s: s.shift(1).rolling(n, min_periods=3).sum())
    for side, suffix in (("H", "H"), ("A", "A")):
        part = long[long.side == side].set_index("i")
        df["Form" + suffix] = part.form.reindex(df.index).fillna(0.0)
        df["Pts" + suffix] = part.formpts.reindex(df.index)
    return df


def ou_odds(df, source):
    """Matrice (n, 2) des cotes Plus / Moins de 2,5 buts, NaN si absente."""
    cols = OU_SOURCES[source]
    if not all(c in df for c in cols):
        return np.full((len(df), 2), np.nan)
    return df[list(cols)].to_numpy(dtype=float)
