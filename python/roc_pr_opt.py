"""ROC a PR krivky optimalizovaných modelov na testovacej množine (kapitola 5.2).
Vstupy: reports/results/04_predikcie_*_test.csv (proces 04), 05_predikcie_*_test_prah.csv (proces 05),
03_predikcie_S1_*_test.csv (baseline, proces 03)."""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'reports', 'results'); OUT = os.path.join(ROOT, 'reports', 'figures')
INK = '#1f1f1e'; INK2 = '#5f5e5a'; GRID = '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8})
MOD = [('GBT', 'Gradient Boosted Trees', '#3a9e6f', '04_predikcie_GBT_test.csv', '05_predikcie_GBT_test_prah.csv'),
       ('DT', 'Rozhodovací strom', '#eb6834', '04_predikcie_DT_test.csv', '05_predikcie_DT_test_prah.csv'),
       ('LR', 'Logistická regresia', '#2a78d6', '04_predikcie_LR_test.csv', '05_predikcie_LR_test_prah.csv')]
BASE = [('DT', '#eb6834', '03_predikcie_S1_DT_test.csv'), ('LR', '#2a78d6', '03_predikcie_S1_LR_test.csv')]
f = lambda x: f'{x:.3f}'.replace('.', ',')

fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), dpi=150)
for k, col, sub in BASE:   # baseline – tenka bodkovana ciara
    d = pd.read_csv(os.path.join(RES, sub)); y = d.isFraud.astype(int); s = d['confidence(1)']
    fpr, tpr, _ = roc_curve(y, s); ax[0].plot(fpr * 100, tpr * 100, color=col, lw=1, ls=':', alpha=0.9)
    pr, rc, _ = precision_recall_curve(y, s); ax[1].step(rc * 100, pr * 100, where='post', color=col, lw=1, ls=':', alpha=0.9)
for k, name, col, sub, sub_t in MOD:
    d = pd.read_csv(os.path.join(RES, sub)); y = d.isFraud.astype(int).values; s = d['confidence(1)'].values
    fpr, tpr, _ = roc_curve(y, s)
    ax[0].plot(fpr * 100, tpr * 100, color=col, lw=2, label=f'{name} (AUC {f(roc_auc_score(y, s))})')
    pr, rc, _ = precision_recall_curve(y, s)
    ax[1].step(rc * 100, pr * 100, where='post', color=col, lw=2, label=f'{name} (PR-AUC {f(average_precision_score(y, s))})')
    p5 = s > 0.5; tp = (p5 & (y == 1)).sum()
    ax[0].plot((p5 & (y == 0)).sum() / (y == 0).sum() * 100, tp / (y == 1).sum() * 100, 'o', ms=7, color=col, mec='white', mew=1.5, zorder=5)
    ax[1].plot(tp / (y == 1).sum() * 100, tp / p5.sum() * 100, 'o', ms=7, color=col, mec='white', mew=1.5, zorder=5)
    t = pd.read_csv(os.path.join(RES, sub_t)); yt = t.isFraud.astype(int).values; pt = t['prediction(isFraud)'].astype(int).values == 1
    tpt = (pt & (yt == 1)).sum()
    ax[0].plot((pt & (yt == 0)).sum() / (yt == 0).sum() * 100, tpt / (yt == 1).sum() * 100, 'D', ms=7, color=col, mec='white', mew=1.5, zorder=5)
    ax[1].plot(tpt / (yt == 1).sum() * 100, tpt / pt.sum() * 100, 'D', ms=7, color=col, mec='white', mew=1.5, zorder=5)
ax[0].set_xlim(0, 10); ax[0].set_ylim(50, 101)
ax[0].set_xlabel('Falošné poplachy (% bežných transakcií)'); ax[0].set_ylabel('Zachytené podvody – senzitivita (%)')
ax[0].set_title('ROC krivky (výrez 0–10 % falošných poplachov)', loc='left', color=INK, fontsize=12)
ax[1].set_xlim(0, 100); ax[1].set_ylim(0, 101)
ax[1].set_xlabel('Zachytené podvody – senzitivita (%)'); ax[1].set_ylabel('Presnosť poplachov – precision (%)')
ax[1].set_title('Precision–recall krivky', loc='left', color=INK, fontsize=12)
for a in ax:
    a.plot([], [], 'o', color=INK2, mec='white', label='prah 0,5'); a.plot([], [], 'D', color=INK2, mec='white', label='ladený prah')
    a.plot([], [], ':', color=INK2, label='baseline (kap. 5.1)')
    if a is ax[1]:
        a.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.01, 0.30), fontsize=8.5, labelcolor=INK)
    else:
        a.legend(frameon=False, loc='lower right', fontsize=9, labelcolor=INK)
fig.suptitle('Optimalizované modely na testovacej množine (sada S1)', x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '05_roc_pr_opt.png')); plt.close(fig)
print('hotovo')
