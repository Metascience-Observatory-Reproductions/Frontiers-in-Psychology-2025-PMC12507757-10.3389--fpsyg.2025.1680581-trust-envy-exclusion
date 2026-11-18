# Reproducing data in "Trusted but isolated: how perceived trust from leaders leads to workplace exclusion through being the target of envy" with a random number generator

**Summary**

- Both supplementary data sheets of the paper are reproduced cell for cell by NumPy's legacy `RandomState`: `Data_Sheet_1` (Study 1, 214 rows, seeds 42 and 44) and `Data_Sheet_2` (Study 2, 278 rows, seed 43). `replay.py` reproduces 3,508 of 3,508 cells: 2,032 numeric cells and 1,476 categorical cells (gender, age group, education, industry).
- Recipe: each numeric column is `rs.normal(mean, sd, n)` clipped to the scale (1–5; age at least 18; tenure at least 0) and printed to a fixed number of decimals. Each categorical column is `rs.choice(levels, p=...)`.
- The mean and SD used for every column are the mean and SD the paper reports for that variable. The sheets' own means, SDs, correlations and regressions do not match the paper's tables (checks 5–8 below).
- The paper presents the sheets as its data ("The original contributions presented in the study are included in the article/supplementary material") and does not say anything was generated.

## Paper

Linjia Song, Kai Yao, Lingyu Li. "Trusted but isolated: how perceived trust from leaders leads to workplace exclusion through being the target of envy". *Frontiers in Psychology* 16 (2025), article 1680581.
DOI: <https://doi.org/10.3389/fpsyg.2025.1680581> · Europe PMC: <https://europepmc.org/article/PMC/PMC12507757>

## Dataset

The two files are the article's supplementary material (`Data_Sheet_1.CSV`, `Data_Sheet_2.CSV`, copied here as `Data_Sheet_1.csv` and `Data_Sheet_2.csv`).

- **Data_Sheet_1** (Study 1, a scenario experiment): `Group` (four conditions, rows sorted by condition), `PerceivedTrust` and `CompetitiveClimate` (0/1 condition codes), `BeingEnvied`, `Gender`, `Age`, `TenureYears`, `Education`, `Industry`. The paper: "A total of 235 full-time employees of companies were recruited through the alumni network to participate in the experiment." and "this study ultimately obtained 214 valid samples (effective recovery rate of 91.1%)." It also states "The average age was 26.51 years (SD = 5.18) and the average length of service was 2.89 years (SD = 4.98)."
- **Data_Sheet_2** (Study 2, a field survey): `Gender`, `AgeGroup`, `Education`, `JobPerformance`, `PerceivedTrust`, `CompetitiveClimate`, `BeingEnvied`, `WorkplaceExclusion`. The paper: "Ultimately, 65 valid leadership data sets were collected (with an effective response rate of 84.4%) and 278 valid employee data sets (with an effective response rate of 89.1%)."
- Data availability statement: "The original contributions presented in the study are included in the article/supplementary material, further inquiries can be directed to the corresponding author."
- No statement that any values were generated. "Random" and "simulation" in the paper refer to random assignment to conditions ("we utilized the Randomizer function in Typeform"), random selection of employees in large teams, and a Monte Carlo simulation for confidence intervals.

## Finding

```python
import numpy as np

# Study 2, Data_Sheet_2 (278 rows)
rs = np.random.RandomState(43)
Gender    = rs.choice(['Male', 'Female'], 278, p=[.64, .36])
AgeGroup  = rs.choice(['21-30', '31-40', '41-50', '51-60'], 278, p=[.50, .30, .15, .05])
Education = rs.choice(['<Associate', 'Associate', 'Bachelor', 'Master+'], 278, p=[.26, .30, .39, .05])
JobPerformance     = np.clip(rs.normal(4.34, .59, 278), 1, 5)   # printed to 2 decimals
PerceivedTrust     = np.clip(rs.normal(3.89, .65, 278), 1, 5)
CompetitiveClimate = np.clip(rs.normal(3.13, .82, 278), 1, 5)
BeingEnvied        = np.clip(rs.normal(2.26, 1.00, 278), 1, 5)
WorkplaceExclusion = np.clip(rs.normal(1.15, .37, 278), 1, 5)

# Study 1, Data_Sheet_1 (214 rows, sorted by condition)
rs = np.random.RandomState(42)
rs.normal(0, 1, 214)                       # 214 draws that match no published column
BeingEnvied = np.concatenate([np.clip(rs.normal(m, s, n), 1, 5) for n, m, s in
    [(50, 3.18, .89), (53, 2.38, .78), (55, 2.59, .98), (56, 2.35, 1.05)]])  # printed to 9 decimals
rs = np.random.RandomState(44)
Gender = rs.choice(['Male', 'Female'], 214, p=[.34, .66])
Age    = np.maximum(rs.normal(26.51, 5.18, 214), 18)             # printed to 1 decimal
Tenure = np.maximum(rs.normal(2.89, 4.98, 214), 0)               # printed to 1 decimal
Education = rs.choice(['CollegeOrBelow', 'Bachelor', 'Master', 'PhD'], 214, p=[.07, .60, .30, .03])
Industry  = rs.choice(['IT', 'Education', 'Manufacturing', 'Other'], 214, p=[.19, .13, .07, .61])
```

- **Distributions.** Every numeric column is normal with the mean and SD the paper reports: Table 3 for Study 2 (for example job performance 4.34 (0.59), workplace exclusion 1.15 (0.37)), the four condition means and SDs in "Hypothesis testing" for Study 1 (3.18 (0.89), 2.38 (0.78), 2.59 (0.98), 2.35 (1.05)), and the age and tenure means and SDs in the Study 1 sample description. Draws beyond the scale are held at the bound (259 draws; check 1).
- **One program per sheet.** The columns of a sheet are consecutive stretches of one seeded stream, in the order shown in the recipe. Study 2 draws its three categorical columns first and then the five numeric columns; the screen had found only the numeric ones.
- **Categorical columns.** Sorting the rows by the uniform draw puts the categories in contiguous blocks (check 2). The cumulative cut points were read off the sheet, so they are fitted. Within the intervals in check 3 other values give the same sheet.
- **Derived columns.** `PerceivedTrust` and `CompetitiveClimate` in Study 1 are the 0/1 condition codes, not draws. `Group` is the design cell.
- The paper does not say the values were simulated.
- The "Generator details" section below is the screen's own record of the 1,781 numeric values it matched (per column, without the clipped cells or the categorical columns); `replay.py` covers all 3,508 cells.

Run `python replay.py`. It prints per-column counts and ends with:

```
3508 of 3508 cells reproduced (Data_Sheet_1: 1284 of 1284; Data_Sheet_2: 2224 of 2224).
```

## Published vs generated values

Built from `compare.csv`, which has all 3,508 cells with `published`, `generated` (exact, before rounding) and `diff`. Generated values are shown rounded as printed. Rows are CSV line numbers. Data_Sheet_1, first and last row of each condition:

<table>
<tr><th rowspan="2">row</th><th rowspan="2">Group</th><th colspan="2">BeingEnvied</th><th colspan="2">Age</th><th colspan="2">TenureYears</th><th colspan="2">Gender</th><th colspan="2">Education</th><th colspan="2">Industry</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>2</td><td>HT_HC</td><td>2.899410372</td><td>2.899410372</td><td>30.4</td><td>30.4</td><td>3</td><td>3.0</td><td>Female</td><td>Female</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
<tr><td>51</td><td>HT_HC</td><td>2.268294999</td><td>2.268294999</td><td>20.7</td><td>20.7</td><td>3.5</td><td>3.5</td><td>Male</td><td>Male</td><td>Bachelor</td><td>Bachelor</td><td>IT</td><td>IT</td></tr>
<tr><td>52</td><td>HT_LC</td><td>2.182996842</td><td>2.182996842</td><td>20.8</td><td>20.8</td><td>0.9</td><td>0.9</td><td>Female</td><td>Female</td><td>Master</td><td>Master</td><td>Manufacturing</td><td>Manufacturing</td></tr>
<tr><td>104</td><td>HT_LC</td><td>2.911923318</td><td>2.911923318</td><td>35.3</td><td>35.3</td><td>9.5</td><td>9.5</td><td>Female</td><td>Female</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
<tr><td>105</td><td>LT_HC</td><td>2.285938579</td><td>2.285938579</td><td>22.8</td><td>22.8</td><td>3.6</td><td>3.6</td><td>Male</td><td>Male</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
<tr><td>159</td><td>LT_HC</td><td>3.078038325</td><td>3.078038325</td><td>22.4</td><td>22.4</td><td>0</td><td>0.0</td><td>Female</td><td>Female</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
<tr><td>160</td><td>LT_LC</td><td>3.873700788</td><td>3.873700788</td><td>24.6</td><td>24.6</td><td>0</td><td>0.0</td><td>Female</td><td>Female</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
<tr><td>215</td><td>LT_LC</td><td>3.070354033</td><td>3.070354033</td><td>23.1</td><td>23.1</td><td>0</td><td>0.0</td><td>Male</td><td>Male</td><td>Bachelor</td><td>Bachelor</td><td>Other</td><td>Other</td></tr>
</table>

Data_Sheet_2, first three and last two rows:

<table>
<tr><th rowspan="2">row</th><th colspan="2">JobPerformance</th><th colspan="2">PerceivedTrust</th><th colspan="2">CompetitiveClimate</th><th colspan="2">BeingEnvied</th><th colspan="2">WorkplaceExclusion</th><th colspan="2">Gender</th><th colspan="2">AgeGroup</th><th colspan="2">Education</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>2</td><td>3.33</td><td>3.33</td><td>3.38</td><td>3.38</td><td>3.28</td><td>3.28</td><td>2.17</td><td>2.17</td><td>1</td><td>1.00</td><td>Male</td><td>Male</td><td>41-50</td><td>41-50</td><td>&lt;Associate</td><td>&lt;Associate</td></tr>
<tr><td>3</td><td>5</td><td>5.00</td><td>4.96</td><td>4.96</td><td>3.61</td><td>3.61</td><td>3.2</td><td>3.20</td><td>1.49</td><td>1.49</td><td>Male</td><td>Male</td><td>21-30</td><td>21-30</td><td>Bachelor</td><td>Bachelor</td></tr>
<tr><td>4</td><td>4.45</td><td>4.45</td><td>4.27</td><td>4.27</td><td>3.94</td><td>3.94</td><td>3.07</td><td>3.07</td><td>1.26</td><td>1.26</td><td>Male</td><td>Male</td><td>41-50</td><td>41-50</td><td>Bachelor</td><td>Bachelor</td></tr>
<tr><td>278</td><td>3.83</td><td>3.83</td><td>4.1</td><td>4.10</td><td>3.52</td><td>3.52</td><td>1.29</td><td>1.29</td><td>1</td><td>1.00</td><td>Female</td><td>Female</td><td>51-60</td><td>51-60</td><td>&lt;Associate</td><td>&lt;Associate</td></tr>
<tr><td>279</td><td>3.66</td><td>3.66</td><td>2.72</td><td>2.72</td><td>3.05</td><td>3.05</td><td>1.61</td><td>1.61</td><td>1</td><td>1.00</td><td>Male</td><td>Male</td><td>51-60</td><td>51-60</td><td>Associate</td><td>Associate</td></tr></table>

## Supporting observations (`python checks.py`)

1. **Clipping.** Of 2,032 numeric cells, 264 equal a bound of the scale. For 259 of them the raw draw lies beyond the bound; the other 5 are draws that round to the bound (for example 97 of 278 `WorkplaceExclusion` cells equal 1, and 58 of 214 `TenureYears` draws are negative, 59 cells equal 0).
2. **Categorical columns follow one stream.** Sorted by the draw at the matching stream position, `Gender` forms 2 runs, `AgeGroup`, `Education` and `Industry` 4 runs (the minimum). At about 214 other stream positions the minimum number of runs was 80 to 163, depending on the column.
3. **Cut points.** For example Study 2 `AgeGroup` has cumulative cut points in (0.4949, 0.5007], (0.7980, 0.8059] and (0.9485, 0.9554], that is 0.50, 0.80, 0.95. Study 2 `Education` is less constrained: (0.2535, 0.2729], (0.5588, 0.5723], (0.9489, 0.9638].
4. **Study 1 sample description.** Text vs sheet: men 73 vs 71; bachelor 130 vs 141, master 65 vs 55; IT 41 vs 50, other 130 vs 121; mean age (SD) 26.51 (5.18) vs 27.05 (4.88); tenure 2.89 (4.98) vs 4.13 (3.78). In 43 of 214 rows `TenureYears` exceeds `Age` − 18.
5. **Study 1 conditions.** Text means (SD) 3.18 (0.89), 2.38 (0.78), 2.59 (0.98), 2.35 (1.05); sheet 3.10 (0.94), 2.49 (0.67), 2.58 (0.73), 2.60 (1.08). Text t(103) = 3.20 vs 3.23 in the sheet; t(107) = 0.15 vs −0.62.
6. **Study 1 Tables 1 and 2.** Table 1 gives envy M = 2.61, SD = 0.98 and r with trust 0.15, with climate 0.26; the sheet gives 2.68, 0.90, 0.11, 0.16. Table 2 Model 1: trust 0.30, climate 0.51, R² 0.09 in the paper; 0.20, 0.29, 0.04 in the sheet.
7. **Study 2 Table 3.** The sheet's largest absolute correlation among the 8 variables is 0.16; the five numeric columns are nearly uncorrelated (largest 0.09). The paper reports, for example, r = 0.39 (climate, envy), 0.22 (trust, climate), 0.27 (age, envy); the sheet gives 0.02, −0.09, −0.04. The five scale means are 4.27, 3.92, 3.19, 2.37, 1.23 in the sheet (paper: 4.34, 3.89, 3.13, 2.26, 1.15). Education shares in the text (4.3%, 39.2%, 30.2%, 26.3%) vs the sheet (2.9%, 43.5%, 33.5%, 20.1%).
8. **Study 2 Tables 5 and 6.** Recomputed with the sheet, Table 5 R² is 0.01 to 0.02 (paper: 0.09 to 0.23); the climate coefficient in Model 3 is 0.03 (paper: 0.43). Table 6 Model 3 envy coefficient is 0.01 (paper: 0.06).

## Not explained

- **214 draws before Study 1's `BeingEnvied`.** Seed 42's first 214 normal draws precede the first condition block and match no published column. They might belong to a variable that is not in the sheet (the paper also measures manipulation checks); this was not tested.
- **Cut points.** The categorical probabilities are inferred, not independently known (check 3).
- **Why the paper's statistics differ from the sheets.** The paper's means and SDs equal the draw parameters, not the sheets' own statistics; the correlations and regressions of Tables 1, 2, 3, 5 and 6 are not reproduced from the sheets (checks 5–8). This repository does not establish which data the tables were computed from.
- **Study 2 structure.** The sheet has no team or leader identifier, and no continuous age (the text gives a mean age of 32.99, SD 7.88). The 65 leader-rated data sets are not in the sheet.

## Open checks

- Whether an earlier version (thesis, preprint, conference paper) by these authors exists was not searched.
- Whether the stream continues into unpublished variables (for example the Study 1 manipulation checks) is not tested.

## Technical notes

- `np.random.RandomState` is the legacy Mersenne Twister. `normal()` uses the polar method, which takes two uniform doubles (4 words) per pair of normals and rejects some pairs, so a column of 278 normals consumes slightly more than 278 doubles.
- Stream positions count normals from the seed. Study 2: `JobPerformance` 656–933, `PerceivedTrust` 934–1211, `CompetitiveClimate` 1212–1489, `BeingEnvied` 1490–1767, `WorkplaceExclusion` 1768–2045. The position 656 corresponds to the 834 uniform doubles consumed by the three `choice` calls (3 × 278).
- Study 1, seed 44: `Gender` uses 214 doubles, then `Age` is at normal positions 168–381 and `TenureYears` 382–595; the `Education` draws start at uniform index 770 and `Industry` at 984. Seed 42: the four `BeingEnvied` blocks are at 214–263, 264–316, 317–371, 372–427, in the order HT_HC, HT_LC, LT_HC, LT_LC.
- `RandomState` keeps the unused second value of a normal pair between calls, so the blocks of odd length (53 and 55 rows) continue the same normal stream.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'BeingEnvied' | `np.random.seed(42)`, then `np.random.normal(2.59, 0.98, 372)` | — | 317–371 | 55 of 55 |
| F1B2 | , column 'BeingEnvied' | `np.random.seed(42)`, then `np.random.normal(2.38, 0.78, 317)` | — | 264–316 | 52 of 52 |
| F1B3 | , column 'BeingEnvied' | `np.random.seed(42)`, then `np.random.normal(2.35, 1.05, 428)` | — | 372–427 | 51 of 51 |
| F1B4 | , column 'BeingEnvied' | `np.random.seed(42)`, then `np.random.normal(3.18, 0.89, 264)` | — | 214–263 | 46 of 46 |
| F2B1 | , column 'Age' | `np.random.seed(44)`, then `np.random.normal(26.51, 5.18, 382)` | — | 168–381 | 206 of 206 |
| F2B2 | , column 'TenureYears' | `np.random.seed(44)`, then `np.random.normal(2.89, 4.98, 596)` | — | 382–595 | 158 of 158 |
| F3B1 | , column 'CompetitiveClimate' | `np.random.seed(43)`, then `np.random.normal(3.13, 0.82, 1490)` | — | 1212–1489 | 273 of 273 |
| F3B2 | , column 'PerceivedTrust' | `np.random.seed(43)`, then `np.random.normal(3.89, 0.65, 1212)` | — | 934–1211 | 264 of 264 |
| F3B3 | , column 'BeingEnvied' | `np.random.seed(43)`, then `np.random.normal(2.26, 1, 1768)` | — | 1490–1767 | 247 of 247 |
| F3B4 | , column 'JobPerformance' | `np.random.seed(43)`, then `np.random.normal(4.34, 0.59, 934)` | — | 656–933 | 245 of 245 |
| F3B5 | , column 'WorkplaceExclusion' | `np.random.seed(43)`, then `np.random.normal(1.15, 0.37, 2045)` | — | 1768–2044 | 184 of 184 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Data_Sheet_1.csv`, `Data_Sheet_2.csv` | the paper's supplementary sheets (published values) |
| `replay.py` | regenerates both sheets with NumPy and compares every generated cell; writes `compare.csv` |
| `compare.csv` | published, generated and diff for every cell |
| `checks.py` | recomputed summaries, clipping, categorical structure, comparison with the paper's tables |
| `requirements.txt` | `numpy`, `scipy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "The author(s) declare that no financial support was received for the research and/or publication of this article."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
