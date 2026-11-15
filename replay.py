"""Regenerate the two supplementary data sheets of Song, Yao & Li (2025), Front. Psychol.,
doi:10.3389/fpsyg.2025.1680581, from NumPy's legacy Mersenne Twister (np.random.RandomState).

Study 1 (Data_Sheet_1.csv, 214 rows) uses seeds 42 and 44, Study 2 (Data_Sheet_2.csv, 278 rows)
uses seed 43. Each sheet is one program: seed once, draw the columns in order.

Writes compare.csv (published, generated, diff for every generated cell) and exits non-zero
unless every generated cell equals the published one at its printed precision.
Only NumPy and the standard library are used.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------
# Study 1: Data_Sheet_1.csv.  Rows are sorted by condition (50, 53, 55, 56 rows).
# ---------------------------------------------------------------------------------------------
S1 = read('Data_Sheet_1.csv')
N1 = len(S1)                                            # 214
GROUPS = [('HT_HC', 50, 3.18, 0.89),                    # (condition, rows, mean, sd)
          ('HT_LC', 53, 2.38, 0.78),
          ('LT_HC', 55, 2.59, 0.98),
          ('LT_LC', 56, 2.35, 1.05)]

gen1 = {}                                               # column -> list of generated values

# seed 42: BeingEnvied, one normal block per condition, clipped to the 1-5 scale.
rs = np.random.RandomState(42)
rs.normal(0, 1, N1)         # 214 normal draws precede the first block; they match no published column
envy = [np.clip(rs.normal(m, s, n), 1, 5) for _, n, m, s in GROUPS]
gen1['BeingEnvied'] = np.concatenate(envy)

# seed 44: Gender, Age, TenureYears, Education, Industry, in this order.
rs = np.random.RandomState(44)
gen1['Gender'] = rs.choice(['Male', 'Female'], size=N1, p=[0.34, 0.66])
gen1['Age'] = np.maximum(rs.normal(26.51, 5.18, N1), 18)           # floor at 18, printed to 0.1
gen1['TenureYears'] = np.maximum(rs.normal(2.89, 4.98, N1), 0)     # floor at 0, printed to 0.1
gen1['Education'] = rs.choice(['CollegeOrBelow', 'Bachelor', 'Master', 'PhD'], size=N1,
                              p=[0.07, 0.60, 0.30, 0.03])
gen1['Industry'] = rs.choice(['IT', 'Education', 'Manufacturing', 'Other'], size=N1,
                             p=[0.19, 0.13, 0.07, 0.61])

# printed decimals of each numeric column (0 = category, text comparison)
DEC1 = {'BeingEnvied': 9, 'Age': 1, 'TenureYears': 1,
        'Gender': None, 'Education': None, 'Industry': None}

# ---------------------------------------------------------------------------------------------
# Study 2: Data_Sheet_2.csv (278 rows), seed 43.
# ---------------------------------------------------------------------------------------------
S2 = read('Data_Sheet_2.csv')
N2 = len(S2)                                            # 278
rs = np.random.RandomState(43)
gen2 = {}
gen2['Gender'] = rs.choice(['Male', 'Female'], size=N2, p=[0.64, 0.36])
gen2['AgeGroup'] = rs.choice(['21-30', '31-40', '41-50', '51-60'], size=N2, p=[0.50, 0.30, 0.15, 0.05])
gen2['Education'] = rs.choice(['<Associate', 'Associate', 'Bachelor', 'Master+'], size=N2,
                              p=[0.26, 0.30, 0.39, 0.05])
for col, m, s in [('JobPerformance', 4.34, 0.59), ('PerceivedTrust', 3.89, 0.65),
                  ('CompetitiveClimate', 3.13, 0.82), ('BeingEnvied', 2.26, 1.00),
                  ('WorkplaceExclusion', 1.15, 0.37)]:
    gen2[col] = np.clip(rs.normal(m, s, N2), 1, 5)      # 5-point scale, printed to 0.01
DEC2 = {'JobPerformance': 2, 'PerceivedTrust': 2, 'CompetitiveClimate': 2, 'BeingEnvied': 2,
        'WorkplaceExclusion': 2, 'Gender': None, 'AgeGroup': None, 'Education': None}

# ---------------------------------------------------------------------------------------------
# Compare every generated cell with the published one.
# ---------------------------------------------------------------------------------------------
COLS = ['Gender', 'AgeGroup', 'Education', 'Industry', 'Age', 'TenureYears', 'JobPerformance',
        'PerceivedTrust', 'CompetitiveClimate', 'BeingEnvied', 'WorkplaceExclusion']
header = ['sheet', 'row', 'Group']
for c in COLS:
    header += [f'{c}_published', f'{c}_generated', f'{c}_diff']

out, tally = [], {}
for sheet, rows, gen, dec in (('Data_Sheet_1', S1, gen1, DEC1), ('Data_Sheet_2', S2, gen2, DEC2)):
    for i, r in enumerate(rows):
        rec = {h: '' for h in header}
        rec.update(sheet=sheet, row=i + 2, Group=r.get('Group', ''))     # row = line number in the CSV
        for c, g in gen.items():
            pub = r[c]
            k = tally.setdefault((sheet, c), [0, 0])
            k[1] += 1
            if dec[c] is None:                                           # categorical: text comparison
                rec[f'{c}_published'], rec[f'{c}_generated'] = pub, str(g[i])
                k[0] += pub == str(g[i])
            else:
                p, x = float(pub), float(g[i])
                rec[f'{c}_published'], rec[f'{c}_generated'] = pub, repr(x)
                d = p - x
                rec[f'{c}_diff'] = '0' if d == 0 else f'{d:.2e}'
                k[0] += abs(d) <= 0.5 * 10.0 ** -dec[c] + 1e-12          # printed = round(generated)
        out.append(rec)

with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, header)
    w.writeheader()
    w.writerows(out)

ok = n = 0
for (sheet, c), (a, b) in tally.items():
    print(f'{sheet} {c}: {a} of {b} cells reproduced')
    ok += a
    n += b
print(f'\n{ok} of {n} cells reproduced (Data_Sheet_1: {sum(a for (s, _), (a, b) in tally.items() if s == "Data_Sheet_1")}'
      f' of {sum(b for (s, _), (a, b) in tally.items() if s == "Data_Sheet_1")}; Data_Sheet_2: '
      f'{sum(a for (s, _), (a, b) in tally.items() if s == "Data_Sheet_2")}'
      f' of {sum(b for (s, _), (a, b) in tally.items() if s == "Data_Sheet_2")}).')
sys.exit(0 if ok == n else 1)
