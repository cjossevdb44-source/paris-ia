# Paris IA — probabilités de matchs + backtest

Modèle **Dixon-Coles** : il estime l'attaque et la défense de chaque équipe à partir des scores passés, en donnant plus de poids aux matchs récents (la forme). Il en tire les probabilités 1/N/2, puis il cherche les paris où la cote est meilleure que la probabilité estimée (le *value betting*).

Le backtest rejoue les saisons passées semaine par semaine, sans jamais regarder le futur, et compare le résultat aux **cotes de clôture Pinnacle**, la référence la plus précise du marché.

## Installation (Windows)

1. Dézippe le dossier, par exemple dans `C:\Users\Clement\Documents\paris_ia`
2. Ouvre un terminal (touche Windows → tape `cmd` → Entrée)
3. Va dans le dossier :
   ```
   cd C:\Users\Clement\Documents\paris_ia
   ```
4. Installe les dépendances :
   ```
   pip install -r requirements.txt
   ```

## Utilisation

**Test sans internet** (championnat fictif, en ~5 secondes) :
```
python main.py demo
```

**Backtest réel sur la Ligue 1** (télécharge les données de football-data.co.uk) :
```
python main.py backtest --league F1
```
Autres championnats : `E0` Premier League, `D1` Bundesliga, `I1` Serie A, `SP1` Liga, `F2` Ligue 2, `N1` Eredivisie, `P1` Portugal.

**Probabilités des prochains matchs** (1/N/2, buts, les deux marquent, scores exacts) :
```
python main.py probas --leagues F1 E0 SP1
```
Options : `--jours 3` (horizon), `--poids-marche 0.8` (part du marché, 0 = modèle seul).

Les résultats (liste des paris simulés, courbe de gains) sont enregistrés dans le dossier `resultats\`.

## Options utiles

| Option | Rôle | Défaut |
|---|---|---|
| `--min-edge 0.10` | avantage minimum exigé pour parier | 0.05 |
| `--max-odds 4` | ignore les cotes trop hautes | 5 |
| `--bet Max` | parier à la meilleure cote du marché (`B365`, `PS`, `Max`, `Avg`) | B365 |
| `--xi 0.003` | plus de poids à la forme récente | 0.0019 |
| `--market-weight 0.5` | mélange le modèle à 50 % avec la proba du marché | 0 |
| `--staking kelly` | mises proportionnelles à l'avantage | flat |

## Comment savoir si ça marche vraiment

- **logloss_modele vs logloss_marche_cloture** : si le modèle a la valeur la plus haute, le marché est plus précis que lui.
- **CLV moyenne** : c'est l'indicateur le plus fiable. Si elle est positive de façon régulière, tu prends de meilleures cotes que la clôture, et c'est un vrai avantage. Si elle est négative ou nulle, un ROI positif est très probablement de la chance.
- **t_stat_ROI** : en dessous de 2, le résultat n'est pas statistiquement fiable.

Règle d'or : aucun pari réel tant que le backtest **et** plusieurs mois de suivi en virtuel ne montrent pas une CLV positive.

## Pistes d'amélioration

- Intégrer les xG (Understat, FBref) au lieu des buts seuls, pour mesurer une forme moins bruitée
- Prendre en compte les blessés et suspendus, et le calendrier (matchs de coupe d'Europe)
- Ajouter les marchés plus/moins de 2,5 buts (la proba `pOver25` est déjà calculée)
- Brancher l'ensemble sur une appli Expo + Supabase, comme le scanner de trading
