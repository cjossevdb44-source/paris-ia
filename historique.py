"""
Historique des pronostics : la dernière prédiction faite AVANT chaque match,
puis le score réel une fois le match joué. Sert à l'écran « Fiabilité » de l'appli
et au règlement automatique des paris.
"""
import json
import os

import pandas as pd

GARDER_JOURS = 120        # on garde 4 mois d'historique
ABANDON_JOURS = 10        # match sans résultat après 10 jours (reporté) : retiré


def _coup_envoi(m):
    heure = m.get("heure") or "00:00"
    return pd.Timestamp(f"{m['date']} {heure}").tz_localize("Europe/Paris")


def mettre_a_jour(path, matchs, resultats, resultats_par_id=None):
    """
    matchs : liste des matchs exportés pour l'appli (date / heure de Paris).
    resultats : {code championnat: DataFrame des matchs joués (Date, HomeTeam, AwayTeam, FTHG, FTAG)}.
    resultats_par_id : {id du match: [buts dom, buts ext]} (coupes d'Europe).
    """
    resultats_par_id = resultats_par_id or {}
    data = {"entrees": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    entrees = data.get("entrees", {})
    maintenant = pd.Timestamp.now(tz="Europe/Paris")

    # 1. dernière prédiction avant le coup d'envoi
    for m in matchs:
        if _coup_envoi(m) <= maintenant:
            continue                      # match commencé : on fige la prédiction précédente
        ancien = entrees.get(m["id"], {})
        entrees[m["id"]] = {
            "id": m["id"], "championnat": m["championnat"], "date": m["date"], "heure": m["heure"],
            "domicile": m["domicile"], "exterieur": m["exterieur"],
            "p1": m["p1"], "pN": m["pN"], "p2": m["p2"],
            "plus15": m["plus15"], "plus25": m["plus25"], "plus35": m["plus35"],
            "les2marquent": m["les2marquent"], "score": m["scores"][0]["score"],
            "resultat": ancien.get("resultat"),
        }

    # 2. résultats des matchs joués
    aujourd_hui = maintenant.tz_localize(None).normalize()
    for e in entrees.values():
        if e.get("resultat") or pd.Timestamp(e["date"]) > aujourd_hui:
            continue
        if e["id"] in resultats_par_id:
            e["resultat"] = resultats_par_id[e["id"]]
            continue
        h = resultats.get(e["championnat"])
        if h is None or h.empty:
            continue
        d = pd.Timestamp(e["date"])
        r = h[(h.HomeTeam == e["domicile"]) & (h.AwayTeam == e["exterieur"])
              & ((h.Date - d).abs() <= pd.Timedelta(days=1))]
        if len(r):
            e["resultat"] = [int(r.iloc[0].FTHG), int(r.iloc[0].FTAG)]

    # 3. ménage
    limite = aujourd_hui - pd.Timedelta(days=GARDER_JOURS)
    abandon = aujourd_hui - pd.Timedelta(days=ABANDON_JOURS)
    entrees = {k: e for k, e in entrees.items()
               if pd.Timestamp(e["date"]) >= limite
               and (e.get("resultat") or pd.Timestamp(e["date"]) >= abandon)}

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mise_a_jour": maintenant.isoformat(timespec="seconds"),
                   "entrees": dict(sorted(entrees.items(), key=lambda kv: kv[1]["date"]))},
                  f, ensure_ascii=False, separators=(",", ":"))
    regles = sum(1 for e in entrees.values() if e.get("resultat"))
    print(f"Historique : {len(entrees)} pronostics, dont {regles} avec résultat")
    return entrees
