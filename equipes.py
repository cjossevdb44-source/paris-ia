"""
Fiches équipes pour l'appli : classement, forme, niveau attaque / défense, derniers matchs.
"""
import numpy as np
import pandas as pd


def _resultat(gf, ga):
    return "V" if gf > ga else ("N" if gf == ga else "D")


def classement(saison):
    """Classement à partir des matchs joués de la saison (3 pts victoire, 1 nul)."""
    rows = []
    for _, m in saison.iterrows():
        for eq, gf, ga in ((m.HomeTeam, m.FTHG, m.FTAG), (m.AwayTeam, m.FTAG, m.FTHG)):
            rows.append({"equipe": eq, "J": 1, "V": int(gf > ga), "N": int(gf == ga), "D": int(gf < ga),
                         "BP": gf, "BC": ga, "Pts": 3 * (gf > ga) + (gf == ga)})
    if not rows:
        return pd.DataFrame(columns=["equipe", "J", "V", "N", "D", "BP", "BC", "Pts", "Diff", "rang"])
    t = pd.DataFrame(rows).groupby("equipe").sum(numeric_only=True).reset_index()
    t["Diff"] = t.BP - t.BC
    t = t.sort_values(["Pts", "Diff", "BP"], ascending=False).reset_index(drop=True)
    t["rang"] = np.arange(1, len(t) + 1)
    return t


def team_cards(league, hist, model, saison_code, prochains):
    """
    hist : matchs joués (colonnes Date, HomeTeam, AwayTeam, FTHG, FTAG, Season).
    prochains : {nom d'équipe: id du prochain match} pour les matchs à venir connus.
    """
    saison = hist[hist.Season == saison_code]
    table = classement(saison)
    equipes = list(table.equipe) if len(table) else sorted(set(hist.HomeTeam) | set(hist.AwayTeam))

    # niveau du modèle : buts marqués / encaissés attendus contre un adversaire moyen, terrain neutre
    idx = {t: i for i, t in enumerate(model.teams)}
    connus = [t for t in equipes if t in idx]
    att_moy = np.mean([model.att[idx[t]] for t in connus]) if connus else 0.0
    dfn_moy = np.mean([model.dfn[idx[t]] for t in connus]) if connus else 0.0
    niv = {}
    for t in connus:
        niv[t] = (float(np.exp(model.att[idx[t]] + dfn_moy + model.home / 2)),
                  float(np.exp(att_moy + model.dfn[idx[t]] + model.home / 2)))
    rang_att = {t: r + 1 for r, t in enumerate(sorted(niv, key=lambda x: -niv[x][0]))}
    rang_def = {t: r + 1 for r, t in enumerate(sorted(niv, key=lambda x: niv[x][1]))}

    joues = hist.sort_values("Date", ascending=False)
    cards = {}
    for t in equipes:
        mt = joues[(joues.HomeTeam == t) | (joues.AwayTeam == t)].head(5)
        derniers = []
        for _, m in mt.iterrows():
            dom = m.HomeTeam == t
            gf, ga = (m.FTHG, m.FTAG) if dom else (m.FTAG, m.FTHG)
            derniers.append({"date": f"{m.Date:%Y-%m-%d}", "adversaire": m.AwayTeam if dom else m.HomeTeam,
                             "lieu": "dom" if dom else "ext", "score": f"{int(m.FTHG)}-{int(m.FTAG)}",
                             "res": _resultat(gf, ga)})
        ligne = table[table.equipe == t]
        tl = ligne.iloc[0] if len(ligne) else None
        cards[f"{league}:{t}"] = {
            "id": f"{league}:{t}", "nom": t, "championnat": league,
            "rang": int(tl.rang) if tl is not None else None, "nb_equipes": int(len(table)),
            "joues": int(tl.J) if tl is not None else 0, "points": int(tl.Pts) if tl is not None else 0,
            "v": int(tl.V) if tl is not None else 0, "n": int(tl.N) if tl is not None else 0,
            "d": int(tl.D) if tl is not None else 0,
            "bp": int(tl.BP) if tl is not None else 0, "bc": int(tl.BC) if tl is not None else 0,
            "forme": [d["res"] for d in derniers],
            "derniers": derniers,
            "attaque": {"buts": round(niv[t][0], 2), "rang": rang_att[t]} if t in niv else None,
            "defense": {"buts": round(niv[t][1], 2), "rang": rang_def[t]} if t in niv else None,
            "prochain": prochains.get(t),
        }
    return cards
