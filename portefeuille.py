"""
Portefeuilles virtuels automatiques : un test honnête des probabilités, sans choix humain.

Deux stratégies, 100 € fictifs au départ, mise fixe de 2 € :
  - « valeur »  : mise si la cote Winamax dépasse la cote juste d'au moins 5 %
                  (proba x cote - 1 >= 0,05). Une seule mise par match : la meilleure valeur.
  - « favoris » : mise sur l'issue annoncée à 70 % ou plus (la plus probable du match),
                  à la cote Winamax si elle existe, sinon à la cote moyenne des bookmakers.

Le pari est pris au premier passage où le match est éligible, avant le coup d'envoi, à la
cote relevée à ce moment-là. Il est réglé avec le score de l'historique des pronostics.
"""
import json
import os

import pandas as pd

CAPITAL = 100.0
MISE = 2.0
SEUIL_VALEUR = 0.05
SEUIL_FAVORI = 0.70
CODES = ("1", "N", "2", "+2.5", "-2.5")


def _proba(m, code):
    return {"1": m["p1"], "N": m["pN"], "2": m["p2"], "+2.5": m["plus25"], "-2.5": 1 - m["plus25"]}[code]


def _libelle(m, code):
    return {"1": f"Victoire {m['domicile']}", "N": "Match nul", "2": f"Victoire {m['exterieur']}",
            "+2.5": "Plus de 2,5 buts", "-2.5": "Moins de 2,5 buts"}[code]


def gagne(code, score):
    d, e = score
    return {"1": d > e, "N": d == e, "2": d < e, "+2.5": d + e > 2.5, "-2.5": d + e < 2.5}[code]


def choix_valeur(m):
    wm = m.get("winamax") or {}
    meilleur = None
    for code in CODES:
        if code in wm:
            v = _proba(m, code) * wm[code] - 1
            if v >= SEUIL_VALEUR and (meilleur is None or v > meilleur[3]):
                meilleur = (code, _proba(m, code), wm[code], v, "Winamax")
    return meilleur


def choix_favori(m):
    code = max(CODES, key=lambda c: _proba(m, c))
    p = _proba(m, code)
    if p < SEUIL_FAVORI:
        return None
    wm, moy = m.get("winamax") or {}, m.get("cotes_moy") or {}
    if code in wm:
        return (code, p, wm[code], p * wm[code] - 1, "Winamax")
    if code in moy:
        return (code, p, moy[code], p * moy[code] - 1, "cote moyenne")
    return None


STRATEGIES = {
    "valeur": {"nom": "Valeur Winamax", "regle": "Cote Winamax au-dessus de la cote juste d'au moins 5 %",
               "choix": choix_valeur},
    "favoris": {"nom": "Favoris à 70 % et +", "regle": "Issue annoncée à 70 % ou plus",
                "choix": choix_favori},
}


def _bilan(paris):
    regles = [p for p in paris if p["statut"] in ("gagne", "perdu")]
    gain = sum(p["gain"] for p in regles)
    attente = [p for p in paris if p["statut"] == "attente"]
    mise_regles = sum(p["mise"] for p in regles)
    return {
        "solde": round(CAPITAL + gain, 2),
        "disponible": round(CAPITAL + gain - sum(p["mise"] for p in attente), 2),
        "gain": round(gain, 2),
        "roi": round(gain / mise_regles, 4) if mise_regles else 0.0,
        "paris": len(paris), "regles": len(regles), "attente": len(attente),
        "gagnes": sum(1 for p in regles if p["statut"] == "gagne"),
        "valeur_moy": round(sum(p["valeur"] for p in paris) / len(paris), 4) if paris else 0.0,
    }


def mettre_a_jour_portefeuilles(path, matchs, entrees):
    data = {"capital": CAPITAL, "mise": MISE, "strategies": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    maintenant = pd.Timestamp.now(tz="Europe/Paris")
    aujourd_hui = maintenant.tz_localize(None).normalize()

    for cle, strat in STRATEGIES.items():
        s = data["strategies"].setdefault(cle, {"paris": []})
        s["nom"], s["regle"] = strat["nom"], strat["regle"]
        paris = s["paris"]
        deja = {p["matchId"] for p in paris}

        # 1. nouvelles mises (matchs pas encore commencés)
        for m in sorted(matchs, key=lambda m: (m["date"], m["heure"])):
            debut = pd.Timestamp(f"{m['date']} {m['heure'] or '00:00'}").tz_localize("Europe/Paris")
            if m["id"] in deja or debut <= maintenant:
                continue
            choix = strat["choix"](m)
            if not choix or _bilan(paris)["disponible"] < MISE:
                continue
            code, p, cote, v, source = choix
            paris.append({
                "id": f"{cle}-{m['id']}", "matchId": m["id"], "championnat": m["championnat"],
                "date": m["date"], "heure": m["heure"], "domicile": m["domicile"], "exterieur": m["exterieur"],
                "marche": code, "libelle": _libelle(m, code), "proba": round(p, 3), "cote": round(cote, 2),
                "valeur": round(v, 4), "source": source, "mise": MISE,
                "place_le": maintenant.isoformat(timespec="minutes"),
                "statut": "attente", "resultat": None, "gain": 0.0,
            })
            deja.add(m["id"])

        # 2. règlement avec les scores de l'historique
        for p in paris:
            if p["statut"] != "attente":
                continue
            e = entrees.get(p["matchId"])
            if e and e.get("resultat"):
                p["resultat"] = e["resultat"]
                ok = gagne(p["marche"], e["resultat"])
                p["statut"] = "gagne" if ok else "perdu"
                p["gain"] = round(p["mise"] * (p["cote"] - 1), 2) if ok else -p["mise"]
            elif e is None and pd.Timestamp(p["date"]) < aujourd_hui - pd.Timedelta(days=10):
                p["statut"] = "annule"          # match reporté ou introuvable : mise rendue

        s["bilan"] = _bilan(paris)
        b = s["bilan"]
        print(f"Portefeuille {cle} : solde {b['solde']} € | {b['paris']} paris "
              f"({b['attente']} en attente) | gain {b['gain']:+.2f} €")

    data["mise_a_jour"] = maintenant.isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
