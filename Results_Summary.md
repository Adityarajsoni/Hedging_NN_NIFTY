# NIFTY 50 Option Hedging --- Experimental Results Summary

**Project:** Hedging with Linear Regressions and Neural Networks on Real
Option Data\
**Market:** NIFTY 50 index options (NSE)\
**Data period:** January 2023 -- October 2026\
**Purpose:** Consolidated record of the experimental results, numerical
comparisons, coefficient observations and diagnostic plots shared during
the project.

> **Scope and interpretation.** This document consolidates the outputs
> and figures shared in the conversation. It does not claim that every
> experiment is statistically significant. Values are reproduced from
> the displayed summaries and tables; rounded values may differ slightly
> between outputs. Where a result was not supplied, it is marked as
> unavailable rather than inferred.

------------------------------------------------------------------------

## 1. Dataset and cleaning results

The cleaning notebook reported:

  Item                                              Result
  ----------------------------- --------------------------
  NSE files read                                       943
  Trading days                                         943
  Date range                      2023-01-02 to 2026-10-30
  Rows read                                      1,492,985
  Duplicate rows dropped                                 0
  Option rows before cleaning                    1,490,156
  Final samples                                    749,750
  Calls                                            366,393
  Puts                                             383,357

### 1.1 Data checks

-   File formats: `udiff` = 959,543 rows; `old` = 533,442 rows.
-   On 573 common days, `index_file` and `UndrlygPric` matched exactly
    in the reported comparison (median and maximum absolute difference
    both 0.0000%).
-   Spot source counts: `index_file` = 943 days.
-   Spot versus near-expiry parity-forward check: median absolute
    difference = 0.063%; zero days exceeded 1%.
-   No rate files were found in the rates folder, so the cleaning
    pipeline used a flat risk-free rate of 6.50%.
-   Implied dividend yield: median = -0.0017; IQR = \[-0.0192, 0.0129\].
-   The notebook reported 943 trading days and inferred non-trading
    weekdays by year as 15 (2023), 16 (2024), 13 (2025), and 13 (2026),
    with a note to check for missing files if the inferred count is
    unexpectedly high.

### 1.2 Cleaning funnel

  Cleaning step                                Removed   Remaining
  --------------------------------- ------------------ -----------
  Starting option rows                             ---   1,490,156
  Zero / low volume                   653,036 (43.82%)     837,120
  Close below 0.05                                   0     837,120
  Expiry day                            34,846 (2.34%)     802,274
  Negative time value                   52,524 (3.52%)     749,750
  Deep in-the-money                                  0     749,750
  Implied volatility not solvable                    0     749,750

The reported final sample counts were 366,393 calls and 383,357 puts.

### 1.3 Descriptive statistics of cleaned samples

  Variable            Mean         Std. dev.         Min      Median         Max
  ------------ ----------- ----------------- ----------- ----------- -----------
  `tau0`          0.131295         0.2795158    0.004032    0.060484    5.149194
  `M0`            1.009554          0.084421    0.647287    1.001412    2.169479
  `implvol0`      0.174636          0.105429    0.020119    0.145523    3.739102
  `delta_bs`      0.030337          0.493622   -1.004383   -0.003091    1.044453
  `vega_n`        6.882827          7.600636    0.000208    4.849416   81.355375
  `vanna_n`      -0.012615          1.217056   -9.604735   -0.163032    7.094977
  `q`            -0.004570          0.060053   -0.479678   -0.001870    0.477403
  `r`             0.065000   approximately 0    0.065000    0.065000    0.065000

### 1.4 Samples by calendar year

  Year     Samples
  ------ ---------
  2023     157,884
  2024     190,833
  2025     208,711
  2026     192,322

------------------------------------------------------------------------

## 2. Experimental configuration represented in the results

The main result folders correspond to:

-   Underlying: NIFTY 50.
-   Moneyness selection: `HALFMONEY=otm`, `MINM=0.8`, `MAXM=1.5`.
-   Main minimum time to maturity: `MINTAU=0`.
-   Price field: `NEXT=traded`.
-   Rolling window setting in the result path: `WINDOW=90D`.
-   `KickTmrZeroVolume=False`.
-   Hedging frequencies: 1D and 2D.
-   Additional robustness configuration: 2D with `MINTAU=10`.
-   Neural-network feature configuration actually run and reported:
    `delta_vega`.

The neural-network feature alternatives `normal_feature` and
`delta_vega_vanna` were explicitly excluded from the planned work and
are not included in this summary.

------------------------------------------------------------------------

## 3. Overall MSHE results

The `summary.py` outputs reported mean squared hedging error (MSHE).
Lower MSHE indicates a smaller squared hedging error.

### 3.1 One-day hedging frequency (1D)

  ----------------------------------------------------------------------------------------------
  Strategy                     Calls         Puts      Overall  Call vs BS  Put vs BS Overall vs
                                                                       (%)        (%)     BS (%)
  --------------------- ------------ ------------ ------------ ----------- ---------- ----------
  Fixed_Constants             0.0110       0.0089       0.0099       -14.7       -3.6      -10.0

  Vega_only                   0.0109       0.0096       0.0102       -15.2        3.5       -7.2

  Delta_Vega_Vanna            0.0109       0.0097       0.0103       -15.4        5.0       -6.6

  Delta_Vega                  0.0109       0.0097       0.0103       -15.2        5.2       -6.5

  Delta_Vanna                 0.0109       0.0098       0.0103       -15.0        5.6       -6.2

  Hull_White                  0.0109       0.0099       0.0104       -15.6        6.6       -6.1

  Delta_Gamma_Vanna           0.0108       0.0099       0.0104       -15.9        6.9       -6.1

  Hull_White_relaxed          0.0108       0.0099       0.0104       -15.7        6.8       -6.1

  Bias                        0.0111       0.0097       0.0104       -13.7        4.6       -5.9

  Delta_only                  0.0110       0.0098       0.0104       -14.6        6.1       -5.7

  Delta_Vega_Gamma_Va         0.0110       0.0098       0.0104       -14.4        5.9       -5.7

  Delta_Vega_Gamma            0.0111       0.0098       0.0104       -14.1        5.5       -5.7

  Delta_Gamma                 0.0110       0.0100       0.0105       -14.4        7.5       -5.0

  Gamma_only                  0.0119       0.0095       0.0107        -7.5        2.2       -3.3

  Vanna_only                  0.0121       0.0095       0.0107        -6.4        2.4       -2.6

  **NN_Delta_Vega**       **0.0115**   **0.0103**   **0.0108**   **-11.0**   **10.8**   **-1.6**

  BS_Benchmark                0.0129       0.0093       0.0110         0.0        0.0        0.0

  No_Hedge                    0.0450       0.0429       0.0439       249.7      362.9      298.2
  ----------------------------------------------------------------------------------------------

Reported sample count for the 1D comparison: **328,753**.

**1D interpretation:**

-   All listed regression strategies in this summary improve the
    combined MSHE relative to the Black--Scholes benchmark.
-   The strongest overall result in the displayed table is
    `Fixed_Constants` (MSHE 0.0099; 10.0% lower than BS).
-   `Delta_Vega_Vanna` reports an overall improvement of 6.6%.
-   `NN_Delta_Vega` improves overall MSHE by 1.6%, but is weaker than
    the leading regression strategies.
-   Call-option MSHE improves for the displayed regression strategies
    and HedgeNet.
-   Most sensitivity-based regression strategies worsen put MSHE
    relative to BS. `Fixed_Constants` is an exception, with a 3.6%
    reduction.
-   HedgeNet's put MSHE is 10.8% higher than the BS benchmark in this 1D
    result.

### 3.2 Two-day hedging frequency (2D)

  ----------------------------------------------------------------------------------------------
  Strategy                     Calls         Puts      Overall  Call vs BS  Put vs BS Overall vs
                                                                       (%)        (%)     BS (%)
  --------------------- ------------ ------------ ------------ ----------- ---------- ----------
  Hull_White                  0.0168       0.0145       0.0156       -17.8        1.3       -9.8

  Hull_White_relaxed          0.0168       0.0145       0.0156       -17.9        1.6       -9.7

  Delta_Vega_Vanna            0.0169       0.0145       0.0157       -17.7        1.5       -9.6

  Delta_Vega_Gamma            0.0170       0.0144       0.0157       -17.0        0.9       -9.5

  Delta_Vega                  0.0171       0.0144       0.0157       -16.6        0.4       -9.5

  Delta_Vega_Gamma_Va         0.0169       0.0145       0.0157       -17.5        1.7       -9.4

  Delta_Gamma_Vanna           0.0170       0.0146       0.0157       -17.2        1.8       -9.2

  Delta_Vanna                 0.0170       0.0145       0.0158       -16.9        1.6       -9.1

  Vega_only                   0.0172       0.0144       0.0158       -15.9        1.0       -8.8

  Delta_only                  0.0174       0.0144       0.0159       -15.1        0.5       -8.5

  Delta_Gamma                 0.0174       0.0144       0.0159       -15.1        0.9       -8.3

  Fixed_Constants             0.0177       0.0141       0.0159       -13.4       -1.3       -8.3

  Bias                        0.0174       0.0145       0.0159       -15.1        1.6       -8.1

  Gamma_only                  0.0183       0.0144       0.0163       -10.5        0.7       -5.8

  Vanna_only                  0.0187       0.0146       0.0166        -8.8        2.2       -4.2

  **NN_Delta_Vega**       **0.0171**   **0.0145**   **0.0158**   **-16.3**    **1.6**   **-8.8**

  BS_Benchmark                0.0205       0.0143       0.0173         0.0        0.0        0.0

  No_Hedge                    0.0882       0.0721       0.0800       330.6      404.2      361.5
  ----------------------------------------------------------------------------------------------

Reported sample count for the 2D comparison: **315,311**.

**2D interpretation:**

-   The best overall MSHE in the displayed table is `Hull_White`
    (0.0156; 9.8% lower than BS), with `Hull_White_relaxed` close behind
    (0.0156; 9.7% lower).
-   `Delta_Vega_Vanna` improves overall MSHE by 9.6%.
-   `NN_Delta_Vega` improves overall MSHE by 8.8%.
-   Call MSHE improves substantially for all listed regression models
    and HedgeNet.
-   Put results are much closer to the BS benchmark. Most strategies
    show a small deterioration; `Fixed_Constants` is slightly better
    than BS for puts.
-   HedgeNet is competitive with several regression specifications but
    does not outperform the best overall regression result.

### 3.3 Robustness: 2D with minimum 10 days to expiry

Configuration: `FREQ=2D`, `MINTAU=10`, otherwise the same reported
OTM/moneyness, traded-price and 90D-window settings.

  ---------------------------------------------------------------------------------------
  Strategy                   Calls       Puts    Overall Call vs BS  Put vs BS Overall vs
                                                                (%)        (%)     BS (%)
  --------------------- ---------- ---------- ---------- ---------- ---------- ----------
  Hull_White_relaxed        0.0190     0.0146     0.0168      -20.5        1.5      -12.1

  Delta_Vega_Vanna          0.0190     0.0146     0.0167      -20.4        1.2      -12.1

  Delta_Vega                0.0192     0.0144     0.0168      -19.5        0.2      -12.0

  Hull_White                0.0190     0.0146     0.0168      -20.3        1.4      -12.0

  Delta_Vega_Gamma_Va       0.0190     0.0146     0.0168      -20.1        1.4      -11.9

  Delta_Gamma_Vanna         0.0190     0.0147     0.0168      -20.3        1.8      -11.8

  Delta_Vega_Gamma          0.0192     0.0145     0.0168      -19.5        1.0      -11.6

  Delta_Vanna               0.0192     0.0146     0.0169      -19.4        1.5      -11.4

  Vega_only                 0.0193     0.0146     0.0169      -19.2        1.2      -11.4

  Bias                      0.0194     0.0147     0.0170      -18.4        1.9      -10.6

  Delta_only                0.0197     0.0145     0.0170      -17.5        0.7      -10.6

  Fixed_Constants           0.0202     0.0141     0.0171      -15.3       -1.9      -10.2

  Delta_Gamma               0.0197     0.0146     0.0171      -17.3        1.5      -10.1

  Gamma_only                0.0207     0.0146     0.0176      -13.1        1.2       -7.6

  Vanna_only                0.0216     0.0148     0.0181       -9.6        2.5       -5.0

  BS_Benchmark              0.0238     0.0144     0.0191        0.0        0.0        0.0

  No_Hedge                  0.1099     0.0817     0.0956      360.8      467.3      401.6
  ---------------------------------------------------------------------------------------

Reported sample count: **201,665**.

**Robustness interpretation:**

-   Excluding options with fewer than 10 days to expiry is associated
    with a larger overall improvement for the leading regression
    strategies: approximately 12.0--12.1% relative to BS.
-   The strongest displayed overall result is `Hull_White_relaxed`
    (12.1% improvement), closely followed by `Delta_Vega_Vanna` (12.1%;
    displayed absolute MSHE 0.0167).
-   Calls show improvements of approximately 17.5--20.5% for the leading
    strategies.
-   Put MSHE remains close to or slightly worse than BS, except for
    `Fixed_Constants`, which improves by 1.9%.
-   A HedgeNet result for this `MINTAU=10` configuration was not
    supplied; do not infer one.

------------------------------------------------------------------------

## 4. Call and put comparison tables

The user also supplied separate tables with absolute MSHE values
multiplied by 100 and percentage changes versus BS. These are reproduced
below because they provide a convenient call/put comparison across the
1D and 2D settings.

### 4.1 Calls

  Strategy                1D absolute   1D change (%)   2D absolute   2D change (%)
  --------------------- ------------- --------------- ------------- ---------------
  No_Hedge                      4.501          249.74         8.824          330.59
  BS_Benchmark                  1.287             0.0         2.049             0.0
  Fixed_Constants               1.097          -14.74         1.774          -13.43
  Delta_only                    1.099          -14.58         1.739          -15.12
  Vega_only                     1.091          -15.23         1.723          -15.93
  Gamma_only                    1.191           -7.45         1.833          -10.54
  Vanna_only                    1.205           -6.36         1.869           -8.80
  Bias                          1.111          -13.68         1.741          -15.06
  Delta_Gamma                   1.102          -14.40         1.741          -15.05
  Delta_Vega                    1.091          -15.21         1.708          -16.63
  Delta_Vanna                   1.094          -15.01         1.704          -16.86
  Delta_Vega_Gamma              1.106          -14.06         1.701          -17.01
  Delta_Vega_Vanna              1.089          -15.40         1.687          -17.66
  Delta_Gamma_Vanna             1.082          -15.95         1.696          -17.22
  Delta_Vega_Gamma_Va           1.101          -14.42         1.691          -17.46
  Hull_White                    1.087          -15.57         1.685          -17.79
  Hull_White_relaxed            1.085          -15.73         1.682          -17.94
  NN_Delta_Vega                 1.146          -10.98         1.715          -16.32

### 4.2 Puts

  Strategy                1D absolute   1D change (%)   2D absolute   2D change (%)
  --------------------- ------------- --------------- ------------- ---------------
  No_Hedge                      4.287          362.91         7.208          404.18
  BS_Benchmark                  0.926             0.0         1.430             0.0
  Fixed_Constants               0.893           -3.60         1.412           -1.26
  Delta_only                    0.983            6.15         1.437            0.52
  Vega_only                     0.959            3.52         1.444            0.97
  Gamma_only                    0.947            2.24         1.440            0.72
  Vanna_only                    0.948            2.38         1.462            2.23
  Bias                          0.968            4.57         1.453            1.61
  Delta_Gamma                   0.996            7.51         1.443            0.94
  Delta_Vega                    0.974            5.16         1.435            0.39
  Delta_Vanna                   0.978            5.63         1.453            1.61
  Delta_Vega_Gamma              0.977            5.50         1.442            0.87
  Delta_Vega_Vanna              0.973            5.02         1.451            1.46
  Delta_Gamma_Vanna             0.990            6.92         1.456            1.81
  Delta_Vega_Gamma_Va           0.981            5.94         1.454            1.70
  Hull_White                    0.987            6.60         1.449            1.32
  Hull_White_relaxed            0.989            6.76         1.452            1.56
  NN_Delta_Vega                 1.026           10.82         1.452            1.57

**Note on units and rounding:** These separate tables report absolute
values around 1.287 for the 1D call BS benchmark, while `summary.py`
reports around 0.0129. The values differ by a factor of 100, as expected
from the table's stated scaling. The 2D values follow the same
convention. Small discrepancies in the last decimal place arise from
rounding.

------------------------------------------------------------------------

## 5. Regression coefficient results

The `summary.py` outputs included rolling-window coefficients for
`Delta_only` and `Delta_Vega_Vanna`.

### 5.1 Delta-only coefficients: 1D

    Window   Call coefficient   Put coefficient
  -------- ------------------ -----------------
         0              0.886             0.929
         1              0.760             1.169
         2              0.763             1.163
         3              0.775             1.136
         4              0.766             1.131
         5              0.799             1.119
         6              0.880             0.986
         7              0.897             0.972
         8              0.872             1.043
         9              0.817             1.087

### 5.2 Delta--Vega--Vanna coefficients: 1D

  ----------------------------------------------------------------------------
      Window Call Delta  Call Vega Call Vanna  Put Delta   Put Vega  Put Vanna
  ---------- ---------- ---------- ---------- ---------- ---------- ----------
           0      0.990     -0.003     -0.008      1.076      0.002     -0.015

           1      0.795     -0.001     -0.008      1.370      0.003     -0.025

           2      0.815     -0.001     -0.006      1.336      0.003     -0.015

           3      0.823     -0.001     -0.007      1.296      0.004     -0.011

           4      0.821     -0.001     -0.009      1.264      0.003     -0.005

           5      0.853     -0.001     -0.005      1.191      0.003      0.009

           6      0.974     -0.002     -0.005      1.012      0.002      0.011

           7      0.985     -0.002     -0.007      1.001      0.001      0.005

           8      0.965     -0.002     -0.005      1.056      0.000     -0.002

           9      0.926     -0.003     -0.009      1.089     -0.000     -0.005
  ----------------------------------------------------------------------------

### 5.3 Delta-only coefficients: 2D

    Window   Call coefficient   Put coefficient
  -------- ------------------ -----------------
         0              0.923             0.920
         1              0.915             0.901
         2              0.887             0.973
         3              0.888             0.978
         4              0.856             0.995
         5              0.857             1.036
         6              0.870             1.037
         7              0.889             1.002
         8              0.855             1.080
         9              0.806             1.117

### 5.4 Delta--Vega--Vanna coefficients: 2D

  ----------------------------------------------------------------------------
      Window Call Delta  Call Vega Call Vanna  Put Delta   Put Vega  Put Vanna
  ---------- ---------- ---------- ---------- ---------- ---------- ----------
           0      1.003     -0.002     -0.005      1.066      0.002     -0.016

           1      0.993     -0.002     -0.006      1.046      0.002     -0.021

           2      0.975     -0.002     -0.007      1.087      0.002     -0.007

           3      0.965     -0.002     -0.007      1.079      0.003     -0.002

           4      0.941     -0.002     -0.011      1.074      0.002      0.003

           5      0.943     -0.002     -0.011      1.056      0.002      0.016

           6      0.950     -0.002     -0.009      1.055      0.002      0.015

           7      0.967     -0.002     -0.009      1.033      0.001      0.004

           8      0.931     -0.002     -0.012      1.072      0.000      0.005

           9      0.902     -0.002     -0.015      1.104      0.000      0.005
  ----------------------------------------------------------------------------

**Coefficient interpretation:**

-   The rolling coefficients are not constant across windows.
-   Call Delta coefficients are generally below or near 1 in the
    displayed tables.
-   Put Delta coefficients vary around 1 and are above 1 in several
    windows.
-   Vega and Vanna coefficients are comparatively small in numerical
    magnitude; their units and scaling matter when interpreting their
    size.
-   These coefficients describe fitted hedge adjustments in the
    particular regression specification. They should not be interpreted
    as universal economic constants.

------------------------------------------------------------------------

## 6. Diagnostic plots and qualitative findings

The user shared plots of regression coefficients and hedging errors
against option characteristics, along with ANN-versus-regression
hedge-ratio comparisons.

### 6.1 Coefficients across rolling windows

The coefficient plots covered Delta, Gamma, Vega, Vanna and Bias over
ten time windows, separately for calls and puts.

Visual observations from the supplied figures:

-   Delta coefficients vary across windows and differ between calls and
    puts.
-   Gamma coefficients change sign and magnitude across windows in the
    displayed regressions.
-   Vega coefficients are small and show different signs for calls and
    puts.
-   Vanna coefficients vary across windows, with visible call/put
    differences.
-   Bias coefficients also vary over time.

These plots support the observation that fitted hedge adjustments are
time-varying. Exact confidence-interval definitions were not provided in
the conversation; do not label the error bars as 95% confidence
intervals unless confirmed from the plotting code.

### 6.2 Hedging error against option characteristics

The supplied figures examined hedging error against:

-   Vega
-   Gamma
-   Delta
-   Time to maturity
-   Moneyness

The y-axis in several plots is on a logarithmic scale. The figures
separate calls and puts and include error bars.

Qualitative patterns visible in the supplied plots:

-   **Vega:** Hedging error generally declines as Vega increases in the
    displayed plots.
-   **Gamma:** Call errors generally decline over much of the plotted
    Gamma range; put errors are more dispersed and show larger
    uncertainty in some groups.
-   **Delta:** Errors vary across Delta groups and differ between calls
    and puts.
-   **Time to maturity:** Short-maturity groups often show higher
    errors; errors generally decline over much of the displayed maturity
    range.
-   **Moneyness:** Errors vary across moneyness groups, with differences
    between calls and puts and around the at-the-money region.

These are descriptive associations in the plotted groups. They do not
establish that changing one option characteristic causally changes
hedging error.

Some figure layouts contained an empty right-hand subplot. It should be
treated as an unused panel, not as a zero-error result.

### 6.3 ANN versus Delta--Vega--Vanna regression hedge ratios

The supplied scatter plots compared ANN and Delta--Vega--Vanna
regression hedge ratios across three maturity groups:

-   `0 <= tau < 1 month`
-   `1 month <= tau < 6 months`
-   `tau >= 6 months`

They showed two time windows (Window 1 and Window 10).

Visual observations:

-   The two methods show substantial agreement in many regions.
-   Agreement appears particularly close in the medium-maturity panels.
-   Some deviations are visible at extreme hedge-ratio values,
    especially in the short- and long-maturity panels.
-   In Window 10, some short-maturity ANN predictions appear to flatten
    relative to the regression relationship at the upper end.

The axes and exact point-generation details should be checked in the
plotting code before assigning a more specific statistical
interpretation.

### 6.4 Other hedging comparison plots

The user also supplied figures comparing:

-   Zero hedge
-   Black--Scholes Delta
-   Delta--Vega--Vanna regression
-   Hull--White regression
-   ANN

The plots included mean squared hedging error, MSHE-to-zero-hedge
ratios, percentage comparisons and mean squared P&L across time windows.
The visible figures generally show the zero-hedge strategy with
substantially larger error than hedged strategies, while the regression
and ANN approaches cluster more closely. Exact values should be taken
from the numerical summary tables rather than estimated from the plotted
markers.

------------------------------------------------------------------------

## 7. Main findings from the experiments

### Finding 1 --- Regression strategies improve call hedging

Across both 1D and 2D experiments, sensitivity-based regression
strategies reduce call-option MSHE relative to Black--Scholes. In the
supplied call comparison table, leading regression improvements are
approximately 15--16% for 1D and 17--18% for 2D.

### Finding 2 --- Put-option results are different

For puts, most sensitivity-based regressions show a small increase in
MSHE relative to Black--Scholes. The fixed-constant strategy is an
exception and improves put MSHE slightly in both frequencies. HedgeNet
has a particularly unfavourable put result in 1D.

### Finding 3 --- HedgeNet improves on Black--Scholes overall, but not on the strongest regressions

-   1D: `NN_Delta_Vega` improves overall MSHE by 1.6% relative to BS.
-   2D: `NN_Delta_Vega` improves overall MSHE by 8.8% relative to BS.
-   In both cases, the strongest reported regression strategy has lower
    overall MSHE.

### Finding 4 --- Removing very short maturities strengthens the regression results

For 2D with `MINTAU=10`, leading regression strategies improve overall
MSHE by approximately 12.0--12.1% relative to BS, compared with
approximately 9.5--9.8% for the leading strategies in the 2D
all-maturity experiment.

### Finding 5 --- Fitted coefficients vary across time windows

The rolling-window coefficients for Delta-only and Delta--Vega--Vanna
regressions vary across the ten displayed windows. This indicates that
the fitted hedge adjustment is not constant over the sample.

### Finding 6 --- Option characteristics are associated with hedging-error variation

The diagnostic plots show differences in hedging error across Vega,
Gamma, Delta, maturity and moneyness groups, with distinct patterns for
calls and puts.

### Finding 7 --- ANN and regression hedge ratios often look similar

The ANN-versus-regression plots show substantial agreement in many
maturity groups. This is consistent with the relatively close aggregate
performance of the models, although the plotted agreement alone does not
prove why their MSHE values are similar.

------------------------------------------------------------------------

## 8. Overall conclusion

For the NIFTY 50 option sample and configurations tested,
regression-based hedging strategies generally improve upon
Black--Scholes Delta hedging for calls. The improvement is less
consistent for puts, where many regression strategies produce slightly
higher MSHE than the Black--Scholes benchmark.

The Delta--Vega--Vanna, Hull--White and relaxed Hull--White
specifications are among the strongest regression approaches in the
displayed experiments. The fixed-constant strategy is also notable,
especially in the 1D overall comparison and for put options.

The Delta--Vega HedgeNet improves overall MSHE relative to
Black--Scholes in both reported frequencies, but it does not outperform
the strongest regression strategies. Its put performance is notably
weaker in the 1D experiment.

The results therefore broadly support the proposition that
sensitivity-based linear regression can be a strong, comparatively
simple alternative to a neural-network hedging model in this dataset.
This conclusion is limited to the data, model configurations and
evaluation procedures represented in the supplied results.

------------------------------------------------------------------------

## 9. Caveats and items to verify before publication

1.  **Statistical significance:** The numerical summaries provide point
    estimates. The confidence-interval figures were shared, but their
    exact construction was not specified here. Verify whether error bars
    represent standard deviation, standard error, bootstrap intervals or
    another quantity before making significance claims.
2.  **Out-of-sample evaluation:** Confirm that regression and ANN models
    use identical train/test dates and the same evaluation observations.
3.  **Rate assumption:** The cleaning output explicitly reported no rate
    files and a flat rate of 6.50%. State this for the run represented
    by that output.
4.  **Price source:** The main configuration uses `NEXT=traded`. Explain
    the limitations of trade-based closing prices and the
    zero/low-volume filtering.
5.  **Rolling window:** The result path contains `WINDOW=90D`. Do not
    describe this as a 360-day window unless the implementation confirms
    that separately.
6.  **Confidence intervals:** Do not call plotted error bars 95%
    confidence intervals until their calculation is verified.
7.  **ANN robustness:** No ANN output was supplied for the `MINTAU=10`
    robustness run.
8.  **Feature scope:** Only `FEATURE_SET=delta_vega` neural-network
    results are included. The `normal_feature` and `delta_vega_vanna`
    neural-network feature experiments were intentionally excluded.
9.  **Rounding:** Some displayed values are rounded. Use the underlying
    unrounded outputs for final rankings and calculations.
10. **P&L interpretation:** Lower MSHE indicates lower squared hedging
    error under the chosen metric. It does not, by itself, establish
    profitability after transaction costs or prove that a strategy is
    commercially optimal.

------------------------------------------------------------------------

## 10. Quick reference: headline numbers

  ------------------------------------------------------------------------------
  Experiment      Best reported                Overall MSHE    Improvement vs BS
                  overall strategy                          
  --------------- -------------------- -------------------- --------------------
  1D, all         Fixed_Constants                    0.0099                10.0%
  maturities                                                

  2D, all         Hull_White                         0.0156                 9.8%
  maturities                                                

  2D, tau \>= 10  Hull_White_relaxed /      0.0168 / 0.0167                12.1%
  days            Delta_Vega_Vanna                          
                  (rounded tie)                             
  ------------------------------------------------------------------------------

**HedgeNet (`delta_vega`) headline results:**

  Experiment     Overall MSHE   Improvement vs BS
  ------------ -------------- -------------------
  1D                   0.0108                1.6%
  2D                   0.0158                8.8%

*End of consolidated experimental-results summary.*
