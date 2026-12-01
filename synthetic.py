"""
Championnat fictif pour tester le programme sans internet.
Les forces des équipes évoluent dans le temps (forme), les cotes
d'ouverture sont bruitées et les cotes de clôture plus proches de la vérité,
comme dans la réalité.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson


def _true_probs(lam, mu, g=11):
    k = np.arange(g)
    m = np.outer(poisson.pmf(k, lam), poisson.pmf(k, mu))
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


def _book_odds(p, noise, marg, rng):
    q = p * np.exp(rng.normal(0, noise, 3))
    q = q / q.sum() * (1 + marg)
    return np.round(1 / q, 2)


def make_league(n_teams=20, n_seasons=4, seed=42):
    rng = np.random.default_rng(seed)
    teams = [f"Equipe_{chr(65 + i)}" for i in range(n_teams)]
    att = rng.normal(0, 0.25, n_teams)
    dfn = rng.normal(0, 0.25, n_teams)
    home = 0.25
    rows = []
    for s in range(n_seasons):
        pairs = [(i, j) for i in range(n_teams) for j in range(n_teams) if i != j]
        rng.shuffle(pairs)
        start = pd.Timestamp(f"{2021 + s}-08-07")
        per_round = n_teams // 2
        for r in range(len(pairs) // per_round):
            date = start + pd.Timedelta(days=7 * r)
            att += rng.normal(0, 0.02, n_teams)   # la forme évolue
            dfn += rng.normal(0, 0.02, n_teams)
            for i, j in pairs[r * per_round:(r + 1) * per_round]:
                lam = np.exp(att[i] + dfn[j] + home + 0.1)
                mu = np.exp(att[j] + dfn[i] + 0.1)
                p = _true_probs(lam, mu)
                ob = _book_odds(p, 0.12, 0.06, rng)    # Bet365 : plus bruité, marge 6 %
                oc = _book_odds(p, 0.04, 0.025, rng)   # Pinnacle clôture : précis, marge 2,5 %
                k = np.arange(11)
                po = 1 - (np.outer(poisson.pmf(k, lam), poisson.pmf(k, mu))[np.add.outer(k, k) <= 2]).sum()
                pob = np.clip(po + rng.normal(0, 0.04), 0.05, 0.95)
                poc = np.clip(po + rng.normal(0, 0.015), 0.05, 0.95)
                rows.append({
                    "Date": date, "Season": f"S{s + 1}",
                    "HomeTeam": teams[i], "AwayTeam": teams[j],
                    "FTHG": rng.poisson(lam), "FTAG": rng.poisson(mu),
                    "B365H": ob[0], "B365D": ob[1], "B365A": ob[2],
                    "PSCH": oc[0], "PSCD": oc[1], "PSCA": oc[2],
                    "MaxH": ob[0] * 1.03, "MaxD": ob[1] * 1.03, "MaxA": ob[2] * 1.03,
                    "Max>2.5": round(1 / pob / 1.03, 2), "Max<2.5": round(1 / (1 - pob) / 1.03, 2),
                    "PC>2.5": round(1 / poc / 1.025, 2), "PC<2.5": round(1 / (1 - poc) / 1.025, 2),
                })
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
