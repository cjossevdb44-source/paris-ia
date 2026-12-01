"""
Modèle Dixon-Coles (Poisson bivarié corrigé) avec pondération temporelle.

Chaque équipe a :
  - une force d'attaque  (att)
  - une faiblesse défensive (dfn)
Buts attendus domicile  = exp(att[dom] + dfn[ext] + avantage_domicile)
Buts attendus extérieur = exp(att[ext] + dfn[dom])

Les matchs récents pèsent plus que les anciens (décroissance exponentielle xi),
ce qui permet de capter la "forme du moment".
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


class DixonColes:
    def __init__(self, xi=0.0019, ridge=0.5, max_goals=10, form_weight="auto", xg_weight=0.0):
        # xi = 0.0019 -> un match d'il y a 1 an pèse ~50 % d'un match d'hier
        self.xi = xi
        # form_weight : "auto" = le modèle estime lui-même le poids de la forme (5 derniers matchs)
        #               0      = forme ignorée
        #               nombre = poids imposé (ex. 0.15)
        self.form_weight = form_weight
        # xg_weight : part des xG dans la mesure de l'attaque/défense
        #   0 = buts réels uniquement, 1 = xG uniquement, 0.5 = moitié-moitié
        self.xg_weight = xg_weight
        self.beta = 0.0
        self.ridge = ridge          # régularisation : ramène les petites équipes vers la moyenne
        self.max_goals = max_goals
        self.teams = []
        self.n_matches = {}

    # ------------------------------------------------------------------ fit
    def fit(self, df, ref_date):
        """df : colonnes Date, HomeTeam, AwayTeam, FTHG, FTAG (+ FormH, FormA si forme utilisée)."""
        df = df.dropna(subset=["FTHG", "FTAG"])
        teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = df.HomeTeam.map(idx).to_numpy()
        a = df.AwayTeam.map(idx).to_numpy()
        gx = df.FTHG.to_numpy(dtype=float)     # buts réels (pour la correction des petits scores)
        gy = df.FTAG.to_numpy(dtype=float)
        x, y = gx.copy(), gy.copy()
        if self.xg_weight > 0 and "xGH" in df:
            xh, xa = df.xGH.to_numpy(dtype=float), df.xGA.to_numpy(dtype=float)
            ok = ~np.isnan(xh) & ~np.isnan(xa)
            wx = self.xg_weight
            x[ok] = (1 - wx) * gx[ok] + wx * xh[ok]
            y[ok] = (1 - wx) * gy[ok] + wx * xa[ok]
        days = (ref_date - df.Date).dt.days.to_numpy(dtype=float)
        w = np.exp(-self.xi * days)
        const = gammaln(x + 1) + gammaln(y + 1)
        use_form = self.form_weight != 0 and "FormH" in df
        fd = (df.FormH - df.FormA).to_numpy(dtype=float) if use_form else np.zeros(len(df))

        m00 = (gx == 0) & (gy == 0)
        m01 = (gx == 0) & (gy == 1)
        m10 = (gx == 1) & (gy == 0)
        m11 = (gx == 1) & (gy == 1)
        ridge = self.ridge

        def nll_grad(p):
            att, dfn, home, rho, beta = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], p[2 * n + 2]
            loglam = att[h] + dfn[a] + home + beta * fd
            logmu = att[a] + dfn[h] - beta * fd
            lam, mu = np.exp(loglam), np.exp(logmu)

            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)

            ll = x * loglam - lam + y * logmu - mu - const + np.log(tau)
            f = -(w * ll).sum() + ridge * (att @ att + dfn @ dfn)

            # gradients par rapport à log(lambda), log(mu), rho
            g_l = x - lam
            g_m = y - mu
            g_r = np.zeros_like(lam)
            g_l[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
            g_m[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
            g_r[m00] = -lam[m00] * mu[m00] / tau[m00]
            g_l[m01] += lam[m01] * rho / tau[m01]
            g_r[m01] = lam[m01] / tau[m01]
            g_m[m10] += mu[m10] * rho / tau[m10]
            g_r[m10] = mu[m10] / tau[m10]
            g_r[m11] = -1 / tau[m11]

            g_l, g_m, g_r = w * g_l, w * g_m, w * g_r
            g_att = np.bincount(h, g_l, n) + np.bincount(a, g_m, n)
            g_dfn = np.bincount(a, g_l, n) + np.bincount(h, g_m, n)
            g_b = (g_l * fd - g_m * fd).sum()
            grad = -np.concatenate([g_att, g_dfn, [g_l.sum(), g_r.sum(), g_b]])
            grad[:2 * n] += 2 * ridge * p[:2 * n]
            return f, grad

        if not use_form:
            b_bounds, b0 = (0.0, 0.0), 0.0
        elif self.form_weight == "auto":
            b_bounds, b0 = (-1.0, 1.0), 0.0
        else:
            b_bounds, b0 = (float(self.form_weight),) * 2, float(self.form_weight)
        p0 = np.concatenate([np.zeros(2 * n), [0.25, -0.05, b0]])
        bounds = [(None, None)] * (2 * n + 1) + [(-0.25, 0.25), b_bounds]
        res = minimize(nll_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds)

        p = res.x
        self.teams = teams
        self._idx = idx
        self.att, self.dfn = p[:n], p[n:2 * n]
        self.home, self.rho, self.beta = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        counts = df.HomeTeam.value_counts().add(df.AwayTeam.value_counts(), fill_value=0)
        self.n_matches = counts.to_dict()
        return self

    # -------------------------------------------------------------- predict
    def score_matrix(self, home_team, away_team, form_h=0.0, form_a=0.0):
        i, j = self._idx[home_team], self._idx[away_team]
        fd = self.beta * (form_h - form_a)
        lam = np.exp(self.att[i] + self.dfn[j] + self.home + fd)
        mu = np.exp(self.att[j] + self.dfn[i] - fd)
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        m[0, 0] *= 1 - lam * mu * self.rho
        m[0, 1] *= 1 + lam * self.rho
        m[1, 0] *= 1 + mu * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum(), lam, mu

    def predict(self, home_team, away_team, min_matches=0, form_h=0.0, form_a=0.0):
        """Renvoie un dict de probabilités, ou None si équipe inconnue / trop peu de données."""
        for t in (home_team, away_team):
            if t not in self._idx or self.n_matches.get(t, 0) < min_matches:
                return None
        m, lam, mu = self.score_matrix(home_team, away_team, form_h, form_a)
        total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
        return {
            "pH": np.tril(m, -1).sum(),
            "pD": np.trace(m),
            "pA": np.triu(m, 1).sum(),
            "pOver25": m[total > 2.5].sum(),
            "xG_home": lam,
            "xG_away": mu,
        }

    def ratings(self):
        """Classement des équipes selon le modèle (utile pour vérifier que c'est cohérent)."""
        import pandas as pd
        r = pd.DataFrame({"equipe": self.teams, "attaque": self.att, "defense": -self.dfn})
        r["global"] = r.attaque + r.defense
        return r.sort_values("global", ascending=False).reset_index(drop=True)
