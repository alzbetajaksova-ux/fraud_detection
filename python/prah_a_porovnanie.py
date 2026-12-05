"""Ladenie prahu a súhrnné porovnanie modelov (kapitoly 4.2 a 5.2).

Vstupy (vytvorí proces 04_optimalizacia a 03_baseline_modely):
  reports/results/04_predikcie_{GBT,DT,LR}_{train,valid,test}.csv
  reports/results/03_predikcie_S1_{LR,DT}_test.csv, 03_kontingencna_S1_*_train.csv

Prah vyberá proces 05_prah v RapidMineri (reports/results/05_prahy.csv); tento skript ho len overí
a z exportovaných predikcií zostaví súhrnnú tabuľku vrátane PR-AUC a ekonomiky.

Postup:
  1. Prah vyberáme LEN na validačnej množine (20 % trénovacej, pôvodný pomer tried, model ju nevidel).
     Pravidlo: najvyšší prah, pri ktorom je senzitivita na validácii ešte aspoň 95 % (cieľ z kap. 1.2).
     Vyšší prah = menej falošných poplachov, teda maximalizujeme precision pri splnenom cieli senzitivity.
  2. Zvolený prah použijeme na trénovaciu (fit) a testovaciu množinu.
Výstupy: reports/results/05_prahy_kontrola.csv, reports/results/model_comparison.csv (+ .xlsx, ak je openpyxl).
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'reports', 'results')
NAKLAD = 1000          # náklad jednej manuálnej kontroly v PJ (kap. 1.5)
CIEL_SENZ = 0.95

NAZOV = {'GBT': 'Gradient Boosted Trees', 'DT': 'Rozhodovací strom', 'LR': 'Logistická regresia'}


def nacitaj(subor):
    d = pd.read_csv(os.path.join(RES, subor))
    return d['isFraud'].astype(int).values, d['confidence(1)'].values, d['amount'].values


def metriky(y, sc, amt, prah, pred=None):
    if pred is None:
        pred = sc > prah   # rovnako ako RapidMiner: pri rovnosti so prahom = bežná transakcia
    tp = int(((pred) & (y == 1)).sum()); fn = int(((~pred) & (y == 1)).sum())
    fp = int(((pred) & (y == 0)).sum()); tn = int(((~pred) & (y == 0)).sum())
    senz = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else 0.0
    zachr = amt[pred & (y == 1)].sum(); strata = amt[(~pred) & (y == 1)].sum()
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, accuracy=(tp + tn) / len(y), senzitivita=senz,
                specificita=spec, precision=prec, F1=2 * prec * senz / (prec + senz) if prec + senz else 0.0,
                AUC=roc_auc_score(y, sc), PR_AUC=average_precision_score(y, sc),
                poplachy=tp + fp, zachranena_suma_mil=zachr / 1e6, strata_mil=strata / 1e6,
                podiel_sumy=zachr / (zachr + strata), naklad_mil=(tp + fp) * NAKLAD / 1e6,
                cisty_prinos_mil=(zachr - (tp + fp) * NAKLAD) / 1e6)


def vyber_prah(y, sc):
    """Najvyšší prah so senzitivitou >= CIEL_SENZ na validácii."""
    pos = np.sort(sc[y == 1])                    # skóre podvodov vzostupne
    k = int(np.floor((1 - CIEL_SENZ) * len(pos)))  # koľko podvodov smieme prehliadnuť
    return float(pos[k])                         # prah = skóre k-teho najslabšieho podvodu


grid = {}
for m in ['GBT', 'DT', 'LR']:
    g = pd.read_csv(os.path.join(RES, f'04_grid_{m}.csv'))
    grid[m] = g.sort_values('AUC_CV', ascending=False).iloc[0].drop('AUC_CV').to_dict()

prahy_rm = pd.read_csv(os.path.join(RES, '05_prahy.csv')).set_index('model')['prah']  # z procesu 05_prah
riadky, prahy = [], []
for m in ['LR', 'DT', 'GBT']:
    # skóre na validácii z procesu 05 (ten istý načítaný model, ktorým 05 vyberá prah)
    yv, sv, av = nacitaj(f'05_predikcie_{m}_valid.csv')
    t = float(prahy_rm[m])
    kontrola = vyber_prah(yv, sv)
    if abs(kontrola - t) > 1e-9:
        print(f'POZOR {m}: prah z RapidMinera {t} != kontrolny vypocet {kontrola}')
    mv = metriky(yv, sv, av, t)
    prahy.append(dict(model=m, prah=t, valid_senzitivita=mv['senzitivita'], valid_precision=mv['precision'],
                      valid_FP=mv['FP'], valid_podvody=int(yv.sum())))
    par = '; '.join(f'{k}={v}' for k, v in grid[m].items())
    for mnozina in ['train', 'test']:
        # prah 0,5: predikcie z procesu 04
        y, sc, a = nacitaj(f'04_predikcie_{m}_{mnozina}.csv')
        riadky.append(dict(model=NAZOV[m], variant='optimalizovaný', sada='S1', mnozina=mnozina, prah=0.5,
                           typ_prahu='0,5', parametre=par, **metriky(y, sc, a, 0.5)))
        # ladený prah: rozhodnutie Apply Threshold z procesu 05
        d = pd.read_csv(os.path.join(RES, f'05_predikcie_{m}_{mnozina}_prah.csv'))
        y, sc, a = d['isFraud'].astype(int).values, d['confidence(1)'].values, d['amount'].values
        r = metriky(y, sc, a, t, pred=(d['prediction(isFraud)'].astype(int).values == 1))
        riadky.append(dict(model=NAZOV[m], variant='optimalizovaný', sada='S1', mnozina=mnozina, prah=t,
                           typ_prahu='ladený', parametre=par, **r))

# baseline z procesu 03 (prah 0,5) – test z predikcií
BASE_PAR = {'LR': 'bez regularizácie, Z-normalizácia',
            'DT': 'gain_ratio; max. hĺbka=8; min. list=2; bez pruningu'}
for m in ['LR', 'DT']:
    y, sc, a = nacitaj(f'03_predikcie_S1_{m}_test.csv')
    riadky.append(dict(model=NAZOV[m], variant='baseline', sada='S1', mnozina='test', prah=0.5, typ_prahu='0,5',
                       parametre=BASE_PAR[m], **metriky(y, sc, a, 0.5)))

df = pd.DataFrame(riadky)
pd.DataFrame(prahy).to_csv(os.path.join(RES, '05_prahy_kontrola.csv'), index=False)
df.to_csv(os.path.join(RES, 'model_comparison.csv'), index=False)
try:
    df.to_excel(os.path.join(RES, 'model_comparison.xlsx'), index=False)
except Exception as e:  # openpyxl nemusí byť nainštalovaný
    print('xlsx sa nevytvoril:', e)

pd.set_option('display.width', 250)
print(pd.DataFrame(prahy).to_string(index=False))
print(df[['model', 'variant', 'mnozina', 'typ_prahu', 'prah', 'TP', 'FN', 'FP', 'accuracy', 'senzitivita',
          'specificita', 'precision', 'F1', 'AUC', 'PR_AUC', 'podiel_sumy', 'cisty_prinos_mil']]
      .round(4).to_string(index=False))
