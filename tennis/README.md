# Tennis — Elo + backtest

Le modèle combine un classement Elo global, un Elo par surface, le format du match (2 ou 3 sets gagnants) et le classement ATP/WTA. Il est réentraîné chaque saison, uniquement sur le passé. Les données viennent de tennis-data.co.uk.

```
cd C:\Users\cjoss\paris_ia\paris_ia\tennis
pip install openpyxl
python tennis.py demo
python tennis.py backtest --circuit atp
python tennis.py backtest --circuit wta
```

Options : `--bet Max` (meilleure cote du marché), `--min-edge 0.10`, `--market-weight 0.8` (ancrage sur le marché), `--paris-des 2021`.
