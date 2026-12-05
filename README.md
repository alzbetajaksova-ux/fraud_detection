# Fraud Detection – PaySim (OZ, TUKE)

Zadanie z predmetu Objavovanie znalostí: detekcia podvodných mobilných transakcií podľa metodológie CRISP-DM (úroveň 3).
Hlavný nástroj je RapidMiner (Altair AI Studio), Python len doplnkovo (grafy, PR-AUC, súhrnné tabuľky).

**Autori:** Alžbeta Jakšová (úroveň 1), Martin Kratochvíl (úrovne 2 a 3)

## Dáta

Dataset PaySim (Kaggle: *Synthetic Financial Datasets For Fraud Detection*), súbor `PS_20174392719_1491204439457_log.csv`
(6 362 620 riadkov, 471 MB). Do gitu sa nedáva – stiahni ho z Teams a ulož do `data/raw/`.

## Príprava prostredia

1. Altair AI Studio s **edukačnou licenciou** (bezplatná verzia má limit 10 000 riadkov), pamäť aspoň 8 GB
   (Settings → System → Maximum amount of memory).
2. Rozšírenia z Marketplace: **Operator Toolbox** (Isolation Forest) a **Python Scripting**.
3. Panel Repository → ≡ → **Create repository** → New local repository, alias `fraud_detection`,
   zrušiť „Use standard location“, Root directory = `<cesta k projektu>/rapidminer`.
   Procesy otváraj **z panela Repository** (používajú relatívne cesty `../data/...`).
4. V každom procese nastav makro **`projekt`** na cestu k priečinku projektu
   (View → Show Panel → Context → Macros). Cesty k CSV sa skladajú z tohto makra.

## Spustenie (poradie je dôležité)

| Proces | Čo robí | Trvanie | Kontrola |
|---|---|---|---|
| `01_import` | načíta CSV → `data/paysim_raw` | ~3 min | 6 362 620 riadkov |
| `01_pochopenie_dat` | štatistiky, korelácie, spojenie s agregáciou príjemcov → `data/paysim_joined` | ~6 min | 3 CSV v `reports/results` |
| `02_priprava_dat` | filter TRANSFER/CASH_OUT, odvodené atribúty, váhy, split 70/30 → `data/train`, `data/test` | ~4 min | 2 770 409 riadkov, 8 213 podvodov |
| `03_baseline_modely` | logistická regresia a rozhodovací strom na S1/S2 | ~4 min | DT S1 test: 2 363 / 101 / 31 452 |
| `04_optimalizacia` | GBT, DT, LR: Optimize Parameters (Grid) + 5-fold CV, split fit/valid 80/20, modely → `models/` | ~3 min | GBT test (prah 0,5): 2 455 / 9 / 13 582 |
| `05_prah` | prah s 95 % senzitivitou na valid, vyhodnotenie train/test | ~1 min | prahy LR 0,359, DT 0,895, GBT 0,949 |
| `06_popisne_modely` | k-Means (voľba k podľa Davies-Bouldin), Isolation Forest, PCA | ~2 min | k = 7, zhluk 1 má 27,4 % podvodov |

Python doplnky (`pip install -r python/requirements.txt`), spúšťať po príslušnom procese:
- `python/eda_grafy.py` – grafy k prieskumu dát (po 01)
- `python/korelacie_vahy_grafy.py` – korelačná matica a dôležitosť atribútov, Obr. 4 a 5 (po 02)
- `python/roc_pr_grafy.py`, `python/ekonomika.py` – ROC/PR krivky a ekonomika baseline (po 03)
- `python/prah_a_porovnanie.py` – kontrola prahu a súhrnná tabuľka `model_comparison.csv/.xlsx` (po 05)
- `python/roc_pr_opt.py` – ROC/PR krivky optimalizovaných modelov (po 05)
- `python/popisne_grafy.py` – grafy popisných modelov (po 06)

Spustenie procesu bez GUI (macOS):
`"/Applications/AI Studio 2026.1.1.app/Contents/Resources/RapidMiner-Studio/scripts/ai-studio-batch-osx.sh" "//fraud_detection/processes/04_optimalizacia"`

## Sady atribútov

- **S1** (hlavná): `is_transfer`, `amount_log`, 4 zostatky, `hour`, `dest_tx_count`, `dest_total_amount`
- **S2**: S1 + `errorBalanceOrig`, `errorBalanceDest`, `drains_account`, `dest_zero_balances`

## Štruktúra

```
rapidminer/processes/   procesy 01–06 (.rmp); repozitár RapidMinera je priečinok rapidminer/
python/                 doplnkové skripty (grafy, PR-AUC, súhrnné tabuľky)
reports/figures/        grafy pre dokumentáciu
reports/results/        výsledné tabuľky (CSV, model_comparison.xlsx)
dokumentacia.docx       dokumentácia
```

Mimo gitu (vzniknú spustením procesov): `rapidminer/data/`, `rapidminer/models/`, `reports/results/*predikcie*.csv`,
`reports/results/06_vizualizacia.csv` (potrebný pre `python/popisne_grafy.py`).
