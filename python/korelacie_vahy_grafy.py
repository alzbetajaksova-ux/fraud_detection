"""Grafy ku kapitolám 2.6 a 3.5: korelačná matica (Obr. 4) a dôležitosť atribútov (Obr. 5).
Vstupy: data/raw/PS_20174392719_1491204439457_log.csv (korelácie) a reports/results/02_vahy_*.csv (proces 02_priprava_dat).
Korelačnú maticu počíta aj proces 01_pochopenie_dat (operátor Correlation Matrix, rovnaké atribúty, celý dataset);
do CSV ju RapidMiner neukladá, preto ju tu prepočítavame (Pearson) priamo z pôvodných dát."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'reports', 'results'); OUT = os.path.join(ROOT, 'reports', 'figures')
RAW = os.path.join(ROOT, 'data', 'raw', 'PS_20174392719_1491204439457_log.csv')
INK = '#1f1f1e'; INK2 = '#5f5e5a'; GRID = '#e6e5e0'; BLUE = '#2a78d6'; ORANGE = '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
sk = lambda x, d=2: f'{x:.{d}f}'.replace('.', ',')

# ---------------- 1) korelačná matica (Obr. 4) ----------------
ATR = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'isFraud']
d = pd.read_csv(RAW, usecols=ATR)
c = d[ATR].corr(method='pearson')
c.round(4).to_csv(os.path.join(RES, '01_korelacna_matica.csv'))
cmap = LinearSegmentedColormap.from_list('div', [ORANGE, '#faf7f2', BLUE])
fig, ax = plt.subplots(figsize=(8, 6.6), dpi=150)
im = ax.imshow(c.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(ATR))); ax.set_xticklabels(ATR, rotation=35, ha='right')
ax.set_yticks(range(len(ATR))); ax.set_yticklabels(ATR); ax.grid(False)
for k in np.arange(-.5, len(ATR)):  # biele okraje buniek (aj vonkajšie, bez orezania, aby nepresvitala farba bunky)
    ax.axhline(k, color='white', lw=3, clip_on=False); ax.axvline(k, color='white', lw=3, clip_on=False)
for s in ax.spines.values(): s.set_visible(False)
for i in range(len(ATR)):
    for j in range(len(ATR)):
        v = c.values[i, j]
        ax.text(j, i, sk(v), ha='center', va='center', fontsize=9, color='white' if abs(v) > 0.6 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: sk(x).replace('-', '−')))
ax.set_title('Korelačná matica číselných atribútov (Pearson)', loc='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '01_korelacna_matica.png')); plt.close(fig)

# ---------------- 2) dôležitosť atribútov (Obr. 5) ----------------
S2_NAVYSE = {'errorBalanceOrig', 'errorBalanceDest', 'drains_account', 'dest_zero_balances'}
ig = pd.read_csv(os.path.join(RES, '02_vahy_information_gain.csv')).set_index('Attribute')['Weight']
kor = pd.read_csv(os.path.join(RES, '02_vahy_korelacia.csv')).set_index('Attribute')['Weight']
poradie = ig.sort_values(ascending=False).index.tolist()
farby = [ORANGE if a in S2_NAVYSE else BLUE for a in poradie]
y = np.arange(len(poradie))
fig, ax = plt.subplots(1, 2, figsize=(10, 5.5), dpi=150, sharey=True)
for a, s, nazov, dec, lim in [(ax[0], ig, 'Information Gain', 4, 0.035), (ax[1], kor, '|Korelácia| s cieľom isFraud', 3, 1.2)]:
    v = s.reindex(poradie).values
    a.barh(y, v, color=farby, height=0.65)
    for yi, vi in zip(y, v): a.text(vi + lim * 0.01, yi, sk(vi, dec), va='center', fontsize=9, color=INK)
    a.set_xlim(0, lim); a.set_title(nazov, loc='left', color=INK, fontsize=11)
    a.grid(axis='y', visible=False)
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:g}'.replace('.', ',')))
ax[0].set_yticks(y); ax[0].set_yticklabels(poradie); ax[0].invert_yaxis()
fig.legend(handles=[Patch(color=BLUE, label='sada S1'), Patch(color=ORANGE, label='len v sade S2 (atribúty zo zostatkov)')],
           loc='lower center', ncol=2, frameon=False)
fig.suptitle('Dôležitosť atribútov voči cieľovému atribútu isFraud', x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, '02_dolezitost_atributov.png')); plt.close(fig)

print(c.round(2).to_string())
print('hotovo: 01_korelacna_matica.png, 02_dolezitost_atributov.png, 01_korelacna_matica.csv')
