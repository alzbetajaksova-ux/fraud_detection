"""Grafy a súhrnné čísla k popisným modelom (kapitoly 4.3 a 5.3). Vstupy: reports/results/06_*.csv
(vytvorí proces 06_popisne_modely). isFraud sa pri učení nepoužil – slúži len na spätnú interpretáciu."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'reports', 'results'); OUT = os.path.join(ROOT, 'reports', 'figures')
INK = '#1f1f1e'; INK2 = '#5f5e5a'; GRID = '#e6e5e0'; ORANGE = '#eb6834'; GRAY = '#b9b8b2'; BLUE = '#2a78d6'
PAL = ['#2a78d6', '#eb6834', '#3a9e6f', '#8a5cc2', '#c9a227', '#d6457a', '#5f5e5a']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
sk = lambda x, d=0: f'{x:,.{d}f}'.replace(',', ' ').replace('.', ',')
ciarka = matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:g}'.replace('.', ','))  # desatinná čiarka na osiach

# ---------------- 1) voľba k ----------------
k = pd.read_csv(os.path.join(RES, '06_kmeans_volba_k.csv'))
kbest = int(k.loc[k.davies_bouldin.idxmin(), 'k'])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
ax[0].plot(k.k, k.davies_bouldin, 'o-', color=BLUE, lw=2)
ax[0].plot(kbest, k.davies_bouldin.min(), 'o', ms=11, mfc='none', mec=ORANGE, mew=2.2)
ax[0].set_title('Davies-Bouldin index (menej = lepšie)', loc='left', color=INK, fontsize=11)
ax[1].plot(k.k, k.avg_within_distance, 'o-', color=GRAY, lw=2)
ax[1].set_title('Priemerná vzdialenosť od centroidu', loc='left', color=INK, fontsize=11)
for a in ax: a.set_xlabel('počet zhlukov k'); a.set_xticks(k.k.astype(int)); a.yaxis.set_major_formatter(ciarka)
fig.suptitle(f'Voľba počtu zhlukov – minimum Davies-Bouldin indexu pri k = {kbest}', x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '06_volba_k.png')); plt.close(fig)

# ---------------- 2) profil zhlukov ----------------
p = pd.read_csv(os.path.join(RES, '06_kmeans_profil.csv'))
p['id'] = p.cluster.str.replace('cluster_', '').astype(int); p = p.sort_values('id')
n = p['count(podvod)'].sum(); frauds = p['sum(podvod)'].sum(); base = frauds / n
p['podiel_vzorky'] = p['count(podvod)'] / n * 100
p['podiel_podvodov'] = p['average(podvod)'] * 100
p['zachytene'] = p['sum(podvod)'] / frauds * 100
lab = [f'Zhluk {i}' for i in p.id]
fig, ax = plt.subplots(1, 3, figsize=(13, 4), dpi=150, sharey=True)
ax[0].barh(lab, p.podiel_vzorky, color=GRAY, height=0.6); ax[0].set_title('Veľkosť zhluku (% vzorky)', loc='left', color=INK, fontsize=11)
cols = [ORANGE if v > base * 100 * 5 else GRAY for v in p.podiel_podvodov]
ax[1].barh(lab, p.podiel_podvodov, color=cols, height=0.6); ax[1].set_title('Podiel podvodov v zhluku (%)', loc='left', color=INK, fontsize=11)
ax[1].axvline(base * 100, color=INK2, ls=':', lw=1); ax[1].text(base * 100 + 0.5, len(p) - 0.45, f'celá vzorka {sk(base*100,2)} %', fontsize=8, color=INK2)
ax[2].barh(lab, p.zachytene, color=cols, height=0.6); ax[2].set_title('Podiel všetkých podvodov (%)', loc='left', color=INK, fontsize=11)
for a, c, d in [(ax[0], 'podiel_vzorky', 1), (ax[1], 'podiel_podvodov', 2), (ax[2], 'zachytene', 1)]:
    for y, v in zip(lab, p[c]): a.text(v, y, ' ' + sk(v, d), va='center', fontsize=9, color=INK)
    a.set_xlim(0, p[c].max() * 1.3)
ax[0].invert_yaxis()
fig.suptitle('k-Means (k = %d): podvody sa sústreďujú v jednom malom zhluku' % len(p), x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '06_zhluky_profil.png')); plt.close(fig)

# ---------------- 3) centroidy (z-skóre) ----------------
c = pd.read_csv(os.path.join(RES, '06_kmeans_centroidy.csv'))
c['id'] = c.cluster.str.replace('cluster_', '').astype(int); c = c.sort_values('id')
NAZ = {'is_transfer': 'TRANSFER', 'amount_log': 'suma (log)', 'log_oldOrg': 'odosielateľ pred', 'log_newOrig': 'odosielateľ po',
       'log_oldDest': 'príjemca pred', 'log_newDest': 'príjemca po', 'log_dest_cnt': 'počet tx príjemcu',
       'log_dest_total': 'suma tx príjemcu', 'hour_sin': 'hodina (sin)', 'hour_cos': 'hodina (cos)'}
m = c[list(NAZ)].values
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
im = ax.imshow(np.clip(m, -3, 3), cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
ax.set_xticks(range(len(NAZ))); ax.set_xticklabels(NAZ.values(), rotation=30, ha='right')
ax.set_yticks(range(len(c))); ax.set_yticklabels([f'Zhluk {i}' for i in c.id]); ax.grid(False)
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        ax.text(j, i, sk(round(m[i, j], 1) + 0.0, 1), ha='center', va='center', fontsize=8, color='white' if abs(m[i, j]) > 1.8 else INK)
fig.colorbar(im, ax=ax, label='z-skóre (orezané na ±3)')
ax.set_title('Centroidy zhlukov (normalizované vstupy, 0 = priemer)', loc='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '06_centroidy.png')); plt.close(fig)

# ---------------- 4) PCA – zhluky a anomálie ----------------
v = pd.read_csv(os.path.join(RES, '06_vizualizacia.csv'))
v['cid'] = v.cluster.str.replace('cluster_', '').astype(int)
s = v.sample(25000, random_state=42); f = v[v.podvod == 1]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150, sharex=True, sharey=True)
for i in sorted(v.cid.unique()):
    q = s[s.cid == i]; ax[0].scatter(q.pc_1, q.pc_2, s=3, color=PAL[i % len(PAL)], alpha=0.5, label=f'Zhluk {i}', rasterized=True)
ax[0].scatter(f.pc_1, f.pc_2, s=14, marker='x', color=INK, lw=0.9, label='podvod')
ax[0].legend(frameon=False, markerscale=3, fontsize=8, loc='best', ncol=2)
ax[0].set_title('k-Means zhluky (25 000 transakcií) a podvody', loc='left', color=INK, fontsize=11)
sc = ax[1].scatter(s.pc_1, s.pc_2, s=3, c=s.outlier_score, cmap='magma_r', alpha=0.6, rasterized=True)
ax[1].scatter(f.pc_1, f.pc_2, s=14, marker='x', color=BLUE, lw=0.9, label='podvod'); ax[1].legend(frameon=False, fontsize=8)
fig.colorbar(sc, ax=ax[1], label='skóre anomálie (Isolation Forest)')
ax[1].set_title('Skóre anomálie Isolation Forest', loc='left', color=INK, fontsize=11)
for a in ax: a.set_xlabel('1. hlavný komponent (PCA)')
ax[0].set_ylabel('2. hlavný komponent (PCA)')
fig.suptitle('Vizualizácia popisných modelov v priestore dvoch hlavných komponentov', x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '06_pca.png')); plt.close(fig)

# ---------------- 5) Isolation Forest – podvody podľa skóre ----------------
y = v.podvod.values; sc_ = v.outlier_score.values
order = np.argsort(-sc_); cum = np.cumsum(y[order]) / y.sum() * 100; x = np.arange(1, len(y) + 1) / len(y) * 100
d = pd.read_csv(os.path.join(RES, '06_iforest_decily.csv'))
d['i'] = d.skore_decil.str.replace('range', '').astype(int); d = d.sort_values('i')
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
ax[0].bar(d.i, d['average(podvod)'] * 100, color=[ORANGE if i >= 9 else GRAY for i in d.i])
ax[0].axhline(base * 100, color=INK2, ls=':', lw=1)
for i, r in d.iterrows(): ax[0].text(r.i, r['average(podvod)'] * 100, sk(r['average(podvod)'] * 100, 2), ha='center', va='bottom', fontsize=8)
ax[0].set_xticks(d.i); ax[0].set_xlabel('decil skóre anomálie (10 = najneobvyklejšie)'); ax[0].set_ylabel('% podvodov')
ax[0].set_title('Podiel podvodov v decile skóre', loc='left', color=INK, fontsize=11); ax[0].yaxis.set_major_formatter(ciarka)
ax[1].plot(x, cum, color=ORANGE, lw=2, label='Isolation Forest'); ax[1].plot([0, 100], [0, 100], color=INK2, ls=':', lw=1, label='náhodné poradie')
for t, dx, dy in [(1, 1.5, -4), (5, 1.5, -8), (10, 1.5, -6)]:  # posuny popiskov, aby sa neprekrývali
    val = cum[int(len(y) * t / 100) - 1]; ax[1].plot(t, val, 'o', color=ORANGE); ax[1].text(t + dx, val + dy, f'top {t} %: {sk(val,1)} % podvodov', fontsize=9)
ax[1].set_xlabel('% transakcií s najvyšším skóre'); ax[1].set_ylabel('% zachytených podvodov'); ax[1].legend(frameon=False, loc='lower right')
ax[1].set_title('Kumulatívny podiel podvodov (gain krivka)', loc='left', color=INK, fontsize=11)
fig.suptitle('Isolation Forest bez znalosti isFraud: neobvyklé transakcie obsahujú viac podvodov', x=0.02, ha='left', color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '06_iforest.png')); plt.close(fig)

# ---------------- súhrnné čísla ----------------
print(f'vzorka: {len(v)} transakcií, podvodov {int(y.sum())} ({sk(base*100,3)} %), zvolené k = {kbest}')
print(p[['cluster', 'count(podvod)', 'podiel_vzorky', 'podiel_podvodov', 'zachytene']].round(2).to_string(index=False))
top = p.loc[p.podiel_podvodov.idxmax()]
print(f"najrizikovejší zhluk {top.cluster}: lift = {top.podiel_podvodov/100/base:.1f}x")
print(f'Isolation Forest: AUC = {roc_auc_score(y, sc_):.3f}, PR-AUC = {average_precision_score(y, sc_):.3f}')
for t in [1, 5, 10]:
    print(f'  top {t} % skóre: {cum[int(len(y)*t/100)-1]:.1f} % podvodov')
