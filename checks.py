"""Consistency checks that need no generator results from replay.py: they compare the two
supplementary sheets with each other's structure and with what the paper reports.

Every number quoted from the paper is typed in below next to the number recomputed from the sheet.
Needs numpy and scipy.
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


S1, S2 = read('Data_Sheet_1.csv'), read('Data_Sheet_2.csv')
num = lambda d, k: d[k].astype(float)
N1, N2 = len(S1['Group']), len(S2['Gender'])
n_checks = 0


def head(title):
    global n_checks
    n_checks += 1
    print(f'\n[{n_checks}] {title}')


def uniform_stream(seed, offset, n):
    return np.random.RandomState(seed).random_sample(offset + n)[offset:]


def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    se = np.sqrt(np.diag(r @ r / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b, se, 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))


# 1 ----------------------------------------------------------------------------------------
head('Cells held at a bound of the scale (the draw was clipped), per numeric column')
rs = np.random.RandomState(42)
rs.normal(0, 1, N1)
groups = [('HT_HC', 50, 3.18, 0.89), ('HT_LC', 53, 2.38, 0.78), ('LT_HC', 55, 2.59, 0.98), ('LT_LC', 56, 2.35, 1.05)]
raw = {'S1 BeingEnvied': np.concatenate([rs.normal(m, s, n) for _, n, m, s in groups])}
rs = np.random.RandomState(44)
rs.choice(['a', 'b'], size=N1, p=[0.34, 0.66])
raw['S1 Age'] = rs.normal(26.51, 5.18, N1)
raw['S1 TenureYears'] = rs.normal(2.89, 4.98, N1)
rs = np.random.RandomState(43)
for p in ([.64, .36], [.5, .3, .15, .05], [.26, .3, .39, .05]):
    rs.choice(len(p), size=N2, p=p)
for col, m, s in [('JobPerformance', 4.34, .59), ('PerceivedTrust', 3.89, .65), ('CompetitiveClimate', 3.13, .82),
                  ('BeingEnvied', 2.26, 1.0), ('WorkplaceExclusion', 1.15, .37)]:
    raw['S2 ' + col] = rs.normal(m, s, N2)
bounds = {'S1 BeingEnvied': (1, 5), 'S1 Age': (18, np.inf), 'S1 TenureYears': (0, np.inf)}
for k, x in raw.items():
    lo, hi = bounds.get(k, (1, 5))
    d = S1 if k.startswith('S1') else S2
    pub = num(d, k[3:])
    below, above = int((x < lo).sum()), int((x > hi).sum())
    at = int(((pub == lo) | (pub == hi)).sum())
    print(f'  {k:24s} draws below {lo}: {below:3d}, above {hi}: {above:3d}; published cells equal to a bound: {at:3d} of {len(x)}')

# 2 ----------------------------------------------------------------------------------------
head('Categorical columns are monotone functions of one uniform stream (runs when rows are sorted by the draw)')
cats = [('S1 Gender', S1['Gender'], 44, 0), ('S1 Education', S1['Education'], 44, 770), ('S1 Industry', S1['Industry'], 44, 984),
        ('S2 Gender', S2['Gender'], 43, 0), ('S2 AgeGroup', S2['AgeGroup'], 43, 278), ('S2 Education', S2['Education'], 43, 556)]


def runs(u, labels):
    s = labels[np.argsort(u)]
    return 1 + int((s[1:] != s[:-1]).sum())


for name, lab, seed, off in cats:
    n = len(lab)
    big = np.random.RandomState(seed).random_sample(off + n + 1500)
    k = len(set(lab))
    ctrl = [runs(big[o:o + n], lab) for o in range(0, 1500, 7) if o != off]
    print(f'  {name:14s} {k} levels: {runs(big[off:off + n], lab)} runs at stream position {off} '
          f'(minimum possible {k}); other positions, min {min(ctrl)}, median {int(np.median(ctrl))}')

# 3 ----------------------------------------------------------------------------------------
head('Cut points of the categorical columns: the interval each cumulative probability is confined to')
order = {'S1 Gender': ['Male', 'Female'], 'S1 Education': ['CollegeOrBelow', 'Bachelor', 'Master', 'PhD'],
         'S1 Industry': ['IT', 'Education', 'Manufacturing', 'Other'], 'S2 Gender': ['Male', 'Female'],
         'S2 AgeGroup': ['21-30', '31-40', '41-50', '51-60'], 'S2 Education': ['<Associate', 'Associate', 'Bachelor', 'Master+']}
used = {'S1 Gender': [.34], 'S1 Education': [.07, .67, .97], 'S1 Industry': [.19, .32, .39],
        'S2 Gender': [.64], 'S2 AgeGroup': [.5, .8, .95], 'S2 Education': [.26, .56, .95]}
for name, lab, seed, off in cats:
    u = uniform_stream(seed, off, len(lab))
    parts = []
    for j, c in enumerate(used[name]):
        lo = u[lab == order[name][j]].max()
        hi = u[np.isin(lab, order[name][j + 1:])].min()
        parts.append(f'({lo:.4f}, {hi:.4f}] used {c:.2f}')
    print(f'  {name:14s} ' + '; '.join(parts))
print('  (the thresholds are fitted to the sheet; any value inside each interval gives the same sheet)')

# 4 ----------------------------------------------------------------------------------------
head('Study 1 sample description in the text vs the sheet')
print(f'  n: text 214, sheet {N1}')
print(f'  male: text 73 (34.1%), sheet {(S1["Gender"] == "Male").sum()}; female: text 141, sheet {(S1["Gender"] == "Female").sum()}')
for lab, tx in (('CollegeOrBelow', 14), ('Bachelor', 130), ('Master', 65), ('PhD', 5)):
    print(f'  education {lab}: text {tx}, sheet {(S1["Education"] == lab).sum()}')
for lab, tx in (('IT', 41), ('Education', 28), ('Manufacturing', 15), ('Other', 130)):
    print(f'  industry {lab}: text {tx}, sheet {(S1["Industry"] == lab).sum()}')
a, t = num(S1, 'Age'), num(S1, 'TenureYears')
print(f'  Age: text mean 26.51, SD 5.18; sheet mean {a.mean():.2f}, SD {a.std(ddof=1):.2f}')
print(f'  TenureYears: text mean 2.89, SD 4.98; sheet mean {t.mean():.2f}, SD {t.std(ddof=1):.2f}')
print(f'  TenureYears exceeds Age - 18 in {(t > a - 18).sum()} of {N1} rows; Age-Tenure correlation {np.corrcoef(a, t)[0, 1]:.2f}')

# 5 ----------------------------------------------------------------------------------------
head('Study 1 BeingEnvied by condition: text M (SD) vs sheet')
env = num(S1, 'BeingEnvied')
txt = {'HT_HC': (3.18, .89), 'HT_LC': (2.38, .78), 'LT_HC': (2.59, .98), 'LT_LC': (2.35, 1.05)}
for g, (m, s) in txt.items():
    x = env[S1['Group'] == g]
    print(f'  {g}: n {len(x)}, text {m:.2f} ({s:.2f}), sheet {x.mean():.2f} ({x.std(ddof=1):.2f})')
for lab, a_, b_, tt in (('high climate, high vs low trust', 'HT_HC', 'LT_HC', 'text t(103) = 3.20'),
                        ('low climate, high vs low trust', 'HT_LC', 'LT_LC', 'text t(107) = 0.15')):
    r = stats.ttest_ind(env[S1['Group'] == a_], env[S1['Group'] == b_])
    print(f'  {lab}: {tt}; sheet t({int(r.df)}) = {r.statistic:.2f}, p = {r.pvalue:.3f}')
print('  (the four condition means and SDs in the text equal the draw parameters in replay.py)')

# 6 ----------------------------------------------------------------------------------------
head('Study 1 Tables 1 and 2 recomputed from the sheet')
tr, cc = num(S1, 'PerceivedTrust'), num(S1, 'CompetitiveClimate')
code = {'HT_HC': (1, 1), 'HT_LC': (1, 0), 'LT_HC': (0, 1), 'LT_LC': (0, 0)}
print('  PerceivedTrust / CompetitiveClimate equal the condition code in every row:',
      all((tr[i], cc[i]) == code[g] for i, g in enumerate(S1['Group'])))
print(f'  Table 1 M (SD): trust 0.48 (0.50), climate 0.49 (0.50), envy 2.61 (0.98); sheet {tr.mean():.2f} ({tr.std(ddof=1):.2f}), '
      f'{cc.mean():.2f} ({cc.std(ddof=1):.2f}), {env.mean():.2f} ({env.std(ddof=1):.2f})')
print(f'  Table 1 r with envy: trust 0.15*, climate 0.26***, trust-climate -0.01; sheet {np.corrcoef(tr, env)[0, 1]:.2f}, '
      f'{np.corrcoef(cc, env)[0, 1]:.2f}, {np.corrcoef(tr, cc)[0, 1]:.2f}')
b, se, r2 = ols(env, [tr, cc])
print(f'  Table 2 Model 1: constant 2.61 (0.06), trust 0.30 (0.13), climate 0.51 (0.13), R2 0.09; '
      f'sheet {b[0]:.2f} ({se[0]:.2f}), {b[1]:.2f} ({se[1]:.2f}), {b[2]:.2f} ({se[2]:.2f}), R2 {r2:.2f}')
b, se, r2 = ols(env, [tr, cc, tr * cc])
print(f'  Table 2 Model 2: interaction 0.56 (0.26), R2 0.11; sheet {b[3]:.2f} ({se[3]:.2f}), R2 {r2:.2f}')

# 7 ----------------------------------------------------------------------------------------
head('Study 2 Table 3 (M, SD) and its correlations vs the sheet')
g = (S2['Gender'] == 'Female').astype(float)
ag = np.array([['21-30', '31-40', '41-50', '51-60'].index(v) + 1 for v in S2['AgeGroup']], float)
ed = np.array([['<Associate', 'Associate', 'Bachelor', 'Master+'].index(v) + 1 for v in S2['Education']], float)
cols = {'Gender': g, 'Age': ag, 'Education level': ed, 'Job performance': num(S2, 'JobPerformance'),
        'Perceived trust': num(S2, 'PerceivedTrust'), 'Perceived competitive climate': num(S2, 'CompetitiveClimate'),
        'Being the target of envy': num(S2, 'BeingEnvied'), 'Workplace exclusion': num(S2, 'WorkplaceExclusion')}
paper = [(0.36, 0.48), (1.76, 0.79), (2.22, 0.89), (4.34, 0.59), (3.89, 0.65), (3.13, 0.82), (2.26, 1.00), (1.15, 0.37)]
for (k, x), (pm, ps) in zip(cols.items(), paper):
    print(f'  {k:30s} paper {pm:.2f} ({ps:.2f})   sheet {x.mean():.2f} ({x.std(ddof=1):.2f})')
M = np.corrcoef(np.array(list(cols.values())))
off = np.abs(M[np.triu_indices(8, 1)])
print(f'  sheet correlations between the 8 variables: largest |r| = {off.max():.2f}, 5 numeric columns only: '
      f'{np.abs(M[3:, 3:][np.triu_indices(5, 1)]).max():.2f}')
print(f'  paper r (climate, envy) = 0.39***, (trust, climate) = 0.22***, (age, envy) = 0.27***; '
      f'sheet {M[5, 6]:.2f}, {M[4, 5]:.2f}, {M[1, 6]:.2f}')
print(f'  text: 178 male (64.0%), 100 female (36.0%); sheet {(S2["Gender"] == "Male").sum()} and {(S2["Gender"] == "Female").sum()}')
print('  text education: 4.3% master+, 39.2% bachelor, 30.2% college, 26.3% below college; sheet '
      + ', '.join(f'{100 * (S2["Education"] == l).mean():.1f}%' for l in ('Master+', 'Bachelor', 'Associate', '<Associate')))

# 8 ----------------------------------------------------------------------------------------
head('Study 2 Tables 5 and 6 (regressions) recomputed from the sheet')
y = cols['Being the target of envy']
ctl = [g, ag, ed, cols['Job performance']]
for lab, extra, pr2 in (('Model 1', [], .09), ('Model 2', [cols['Perceived trust']], .09),
                        ('Model 3', [cols['Perceived trust'], cols['Perceived competitive climate']], .21),
                        ('Model 4', [cols['Perceived trust'], cols['Perceived competitive climate'],
                                     cols['Perceived trust'] * cols['Perceived competitive climate']], .23)):
    b, se, r2 = ols(y, ctl + extra)
    print(f'  Table 5 {lab}: paper R2 {pr2:.2f}; sheet R2 {r2:.2f}; Age coefficient paper '
          f'{ {"Model 1": 0.34, "Model 2": 0.33, "Model 3": 0.27, "Model 4": 0.26}[lab]:.2f}, sheet {b[2]:.2f} ({se[2]:.2f})')
b, se, r2 = ols(y, ctl + [cols['Perceived trust'], cols['Perceived competitive climate']])
print(f'  Table 5 Model 3 climate coefficient: paper 0.43*** (0.08), sheet {b[6]:.2f} ({se[6]:.2f})')
y = cols['Workplace exclusion']
b, se, r2 = ols(y, ctl + [cols['Perceived trust'], cols['Being the target of envy']])
print(f'  Table 6 Model 3: paper envy 0.06* (0.03), R2 0.07; sheet envy {b[6]:.2f} ({se[6]:.2f}), R2 {r2:.2f}')
b, se, r2 = ols(y, ctl)
print(f'  Table 6 Model 1: paper Gender -0.14* (0.06), R2 0.04; sheet Gender {b[1]:.2f} ({se[1]:.2f}), R2 {r2:.2f}')

# 9 ----------------------------------------------------------------------------------------
head('Row structure')
print('  Data_Sheet_1 rows are sorted by condition (HT_HC, HT_LC, LT_HC, LT_LC) with sizes',
      [int((S1['Group'] == g_).sum()) for g_ in txt], '; text: 50, 53, 55, 56')
print(f'  Data_Sheet_2 rows: {N2}; the sheet has no column naming the team or the leader (the text: 65 leaders, 278 employees)')
print(f'  Data_Sheet_2 distinct values per numeric column: '
      + ', '.join(f'{k} {len(set(S2[k]))}' for k in ('JobPerformance', 'PerceivedTrust', 'CompetitiveClimate', 'BeingEnvied', 'WorkplaceExclusion')))
