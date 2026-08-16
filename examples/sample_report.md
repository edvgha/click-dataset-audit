# Click dataset audit report

- rows: **20,000**
- clicks: **3,176**
- CTR: **0.1588**

## 1. Data sufficiency

| check | status | measured | required | reason |
|---|---|---|---|---|
| precision | PASS | +-3.2% | +-10% | CTR=0.1588 known to +-3.2% (relative). Good enough. |
| EPV | PASS | 264.7 | >=20 | 3,176 clicks / 12 parameters = 264.7 events per variable. Stable fit. |
| levels | PASS | brand:4 lvls; device:3 lvls | >=20 clicks/level | 'brand': all 4 levels have >=20 clicks; unseen risk 0.0000. | 'device': all 3 levels have >=20 clicks; unseen risk 0.0000. |
| ranges | PASS | 7 features checked | >=50 rows/bin | all numeric prediction ranges supported by training rows. |
| missing | PASS | max 0.0% NaN | <=20% | No feature exceeds the missing-value threshold. |
| power | PASS | MDE=0.0146 | delta=0.0159 | Smallest detectable CTR difference with current groups: 0.0146 (abs). You asked to detect 0.0159. OK. |
| learning_curve | PASS | AUC 0.711 | >=0.65 | Target reached: AUC 0.711 (still rising -- more rows are optional bonus) (750:0.640, 1500:0.654, 3000:0.676, 6000:0.690, 10500:0.714, 15000:0.711). |

**Sufficiency verdict:** PASS -- data is sufficient: 20,000 rows / 3,176 clicks cover precision, parameters, levels, ranges, missingness and power.

## 2. Feature roles

| feature | role | univariate | p_adj_logit | shap_share | perm_auc_drop | cluster |
|---|---|---|---|---|---|---|
| f_price | driver | d=-0.45 | 0.0000 | 20.3% | +0.0693 | 5 |
| f_price_dup | redundant/proxy (cluster with f_price) | d=-0.43 | 0.3476 | 7.4% | +0.0377 | 5 |
| f_rating | driver | d=+0.45 | 0.0000 | 18.0% | +0.0525 | 3 |
| f_popularity | redundant/proxy (cluster with f_rating) | d=+0.34 | 0.7425 | 5.3% | +0.0028 | 3 |
| f_novelty | nonlinear/shape (invisible to linear tests) | d=+0.01 | 0.4698 | 18.5% | +0.0452 | 1 |
| f_delivery_days | driver + interacts with device | d=-0.20 | 0.0000 | 8.3% | +0.0200 | 7 |
| f_noise | noise (no signal in any lens) | d=+0.02 | 0.3803 | 5.0% | +0.0040 | 2 |
| brand | driver | V=0.086 | 0.0000 | 12.7% | +0.0196 | 4 |
| device | interaction-only (with f_delivery_days) | V=0.010 | 0.4745 | 4.5% | +0.0109 | 6 |

LightGBM test AUC: **0.7037** (ceiling of what these features explain)

Top cross-cluster interactions (SHAP screen, LRT p-value):

| feat_a | feat_b | shap_strength | p_interaction |
|---|---|---|---|
| device | f_delivery_days | 0.0628 | 0.0 |
| f_novelty | f_rating | 0.0544 | 0.6026 |
| f_novelty | f_price | 0.0523 | 0.5897 |

## 3. Suggestions

1. [redundancy] Cluster {f_rating, f_popularity} carries one signal: keep one representative (the most actionable / cheapest to log) or aggregate them; interpret importance at cluster level, never split credit between twins.
2. [redundancy] Cluster {f_price, f_price_dup} carries one signal: keep one representative (the most actionable / cheapest to log) or aggregate them; interpret importance at cluster level, never split credit between twins.
3. [shape] 'f_novelty' has a nonlinear (likely U-shaped) effect: add a squared/spline term for linear models, or engineer 'distance from optimum'.
4. [cleanup] 'f_noise' shows no signal in any lens: candidate to drop (confirm with a drop-retrain before deleting).
5. [interaction] Effect of 'device' depends on 'f_delivery_days' (LRT p=6.7e-18): add an explicit interaction feature for linear models and consider segment-specific analysis.
6. [method] All findings are associations on observational data; before acting on any of them as a cause, run an A/B test.

## Final verdict

Sufficiency: PASS -- data is sufficient: 20,000 rows / 3,176 clicks cover precision, parameters, levels, ranges, missingness and power. | Feature space: 4 driver, 2 redundant/proxy, 1 nonlinear/shape, 1 noise, 1 interaction-only. | Feature-set ceiling: test AUC 0.704 with a flexible model.
