## Shuffle test of the slope rule

Rule: measured/predicted in [0.8, 1.4], or, where both shifts are below 0.0005, |measured - predicted| <= 0.0003. Data: `docs/re_study/tierA/diagnostics_local_slope.json` (produced by `bifurcation/tier_a_diagnostics.py`).

- True pairing: **16 of 18** runs agree (disagree: parametric_re0.1_3090_q0.2_corners_s21, parametric_re0.1_3090_q0.65_corners_s21).
- 1,000,000 random pairings (seed 2026): at most **10** agree, mean 2.00; 0 reach 16.

| agreements | shuffles |
|---|---|
| 0 | 120,155 |
| 1 | 270,183 |
| 2 | 286,273 |
| 3 | 191,739 |
| 4 | 90,213 |
| 5 | 31,154 |
| 6 | 8,205 |
| 7 | 1,751 |
| 8 | 284 |
| 9 | 39 |
| 10 | 4 |
