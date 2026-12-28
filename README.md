# Fraud Detection System

Catching credit card fraud in 1,048,575 **simulated** payments. Only 0.57% of them are fraud.

**Built by:** Anthony Rodrigues (me) and [Mark Rodrigues](https://www.linkedin.com/in/markrodrigues07/), April 27 to May 3, 2026  
**Data:** made by the Sparkov simulator (Kartik2112's set), [shared on Hugging Face](https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions)  
**Scores:** precision at 95% recall, and AUPRC (the area under the precision-recall curve)

## CatBoost precision at 95% recall: 31% to 93%

**The problem.** Set to catch 95% of the fraud, CatBoost had 31% precision. Only 31 in 100 alerts were real fraud. It saw each payment on its own and knew nothing about the card's past.

**What I built.** A feature pipeline that rebuilds each card's past for every one of the 1M+ payments and turns it into 22 signals. 8 of them count the card's payments and add up its spending over the last 1 hour, 6 hours, 24 hours and 7 days. The other 14 compare the payment with the card's usual amount, time, place and shops, or with what is normal for that kind of shop.

**The proof.** I trained on January 1 to December 13, 2019 and tested on the next three months: 209,715 payments, 1,145 of them fraud. With the 22 signals, 93 in 100 CatBoost alerts were real fraud. The same signals lifted XGBoost and the random forest too.

| Precision at 95% recall | First run, April 2026 | Run again, December 2026 |
|-------|------:|------:|
| CatBoost | 31% to **93%** | 30% to **94%** |
| XGBoost | 25% to **88%** | 24% to **90%** |
| Random forest | 22% to **81%** | 23% to **82%** |

Before is 17 plain features, such as amount, hour and shop category. After is the same 17 plus the 22 signals. The model settings did not change.

**Why I ran it again.** Some of my first signals looked ahead. The main two: one could see some later payments, and one used fraud labels from the test months. So I rebuilt all 22 to use only what came before, and wrote tests that delete the later payments and expect the same signals. Then I trained each model with 3 to 10 random seeds. The result held. The table shows the averages, and the ten CatBoost runs range from 92% to 95%.

**The gain came from the pipeline, not the model.** Without the 8 time-window signals, CatBoost loses 42% of its AUPRC gain (0.880 to 0.982), and its precision at 95% recall falls from 94% to 56%. 30 Optuna tuning trials, scored before the test months, moved AUPRC by under 0.001 on average. Both come from the second run.

**The limits.**

- The payments are simulated. I expect lower scores on real ones.
- The class weight matters. Mark also put the payments in time order, and his CatBoost scored 90% precision at 95% recall with a weight of 172. With that weight, mine scores 90% as well. With my weight of 5 it scores 94%. I first chose 5 by looking at the test months. On the last tenth of the training period it also beats 172, 93% against 71%.
- The public data file rounds its card numbers: 943 numbers for 965 home addresses. Where two cards share a number, their pasts are mixed.

**Where to check.** For the second run: [the 22 signals](src/time_ordered_signals.py), [the tests that they never look ahead](tests/test_time_order.py), [the training script](src/time_ordered_rerun.py) and [the scores of all 87 runs](results/time_ordered_signals.json). For the first run, the notebooks keep their saved outputs: [the signals and the three models](notebooks/phase3_feature_engineering.ipynb) (my [commit 027ac49](https://github.com/anthonyrodrigues443/Fraud-Detection-System/commit/027ac49)) and [the tuning](notebooks/phase4_tuning_error_analysis.ipynb) (30 trials, although its summary line says 100). Mark's version is in [his report](reports/day3_phase3_mark_report.md) and [his notebook](notebooks/phase3_mark_complementary.ipynb).

**Who did what.** I picked the dataset, compared the model families, built the 22 signals, ran the 30 tuning trials above and studied what the model gets wrong. Mark checked the train and test split, tested ways to handle rare fraud, added 14 more features and ran a tuning study of his own. He also wrote the production version: the ensemble, the app, the API and the speed tests.

---

## Current Status

**Finished in May 2026, main result run again in December.** The production version is Mark's. It averages CatBoost, XGBoost and LightGBM on 53 features: my 39 (17 plain ones and the 22 signals) plus 14 of his. On the same test months his ensemble scored **0.9840 AUPRC**. At its best alert threshold it cost **$1,705**, counting each missed fraud in full and $1.50 for each false alarm. That threshold was picked on the test months. Two of the signals use fraud labels from earlier payments in those months, as my first run did. The Streamlit app, the FastAPI service and the Dockerfile are his too.

Nothing is hosted. The API and the tests run from a fresh clone. The app and the training script first need a data file that is not in the repo (see [Quick Start](#quick-start)). All 111 tests pass on my machine. One of them needs the payment file and is skipped without it. The [model card](models/model_card.md) and the [full report](reports/final_report.md) are in the repo.

Mark also tested CatBoost against Claude Opus 4.6 on 50 payments, half of them fraud. F1 was 1.000 against 0.864.

---

## Dataset

| Metric | Value |
|--------|-------|
| Source | Hugging Face: [`santosh3110/credit_card_fraud_transactions`](https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions) |
| Total transactions | 1,048,575 |
| Fraud rate | 0.573% (6,006 fraud / 1,042,569 legit) |
| Imbalance ratio | 174:1 |
| Date range | 2019-01-01 to 2020-03-10 (434 days) |
| Unique cards | 943 card numbers (avg 1,112 txns each; 63% have at least one fraud) |
| Problems in the file | It looks like an Excel export. It stops at Excel's row limit, and it rounds the card numbers, so 965 home addresses share 943 numbers. Birth years have two digits, so anyone born before 1976 got an age 100 years too low. Fixing the ages changes little: precision at 95% recall is 32% without the 22 signals and 95% with them. |
| Train / Test (temporal) | 838,860 / 209,715 (cutoff 2019-12-13) |
| Features | 53 engineered (17 baseline + 22 behavioral + 14 statistical) |

---

## Key Findings

Findings 2, 6 and 7 are mine. Findings 1, 3, 4 and 5 are Mark's. I measured 6 and 7 on a weaker re-run (0.9431 AUPRC) whose time windows came out wrong, so take them with care. The Phase 6 notes say why.

1. **Random split overstates production AUPRC by 10.8 points (13.1%)**: XGBoost scores 0.9314 on stratified random but only 0.8237 on temporal split. A random split trains on payments made after the ones it is tested on, often from the same card. A temporal split trains only on earlier payments. Almost all cards are still on both sides (888 of the 897 test cards), so we cannot say how much of the gap comes from the cards.

2. **Behavioral feature engineering > model architecture**: Adding 22 behavioral features (velocity, amount z-score, temporal, geographic, category-merchant) to CatBoost lifts AUPRC from 0.8764 to 0.9824 (+0.1060). This is 3× larger than the model-family lift in Phase 2 (CatBoost vs XGBoost: +0.0342). Per-card velocity windows (1h/6h/24h/7d) alone account for 46% of the lift, or 42% in the December run.

3. **SMOTE, ADASYN and Bayesian target encoding all fail on the temporal split**: each finishes at the bottom of its ablation. TE costs −0.4883 AUPRC at α=100 and never recovers above 0.84 across α∈{1,10,100,500,2000}. It memorizes training-period base rates that don't transfer. A running fraud rate per category uses the labels too and did no such harm. Structural encodings (frequency counts, log transforms) survive.

4. **CatBoost beats the LLMs on F1, speed and cost**: On a stratified 50-sample test (25 fraud, 25 legit), CatBoost achieves F1=1.000 while Claude Opus 4.6 lands at F1=0.864 (49 answers, one could not be read) and Claude Haiku 4.5 at F1=0.485. The production ensemble scores one payment in 12.4 ms, against 13.0 s for Opus (both medians). The estimated cost per 1k predictions is $0.0001 for CatBoost, against $4.50 for Opus. Opus raised no false alarms but missed 6 of the 25 frauds (24%), such as small late-evening ones. The LLMs got 17 facts per payment, velocity and z-scores included, and no solved examples.

5. **A simple uniform average beats a trainable meta-learner on a saturated model** — Uniform mean of CatBoost+XGBoost+LightGBM probabilities reaches AUPRC=0.9817 and min cost $1,844, beating every single booster *and* a LogReg-stacked meta (which overfit despite 125k calibration samples, degenerating to coefs CB=21.6/XGB=2.3/LGB=-2.6). This is one test. In Phase 3 a trained combiner did slightly better than the simple average, 0.9822 against 0.9815.

6. **85.5% of caught fraud can be hidden by changing just 1 feature** — Counterfactual analysis on 200 true-positive frauds: setting only the top-SHAP feature to the legitimate median flips 85.5% of predictions below 0.5; 12.5% need 2 features, 2% need 3. The model relies on a single dominant signal per transaction. Production should require multi-signal thresholds, not a single high-confidence score.

7. **Feature importance barely moved across 3 monthly windows**: Spearman rank correlation of per-window SHAP rankings was 0.992 (W1↔W2), 0.987 (W1↔W3) and 0.994 (W2↔W3). That is three months of simulated data and one weaker run, so it does not prove the model can go without retraining. `amt_cat_zscore` is also a hub node in SHAP interactions: it appears in ALL top 5 interaction pairs (with `cat_fraud_rate`, `log_amt`, `category_encoded`, `amt`, `amt_ratio_to_mean`).

---

## Models Compared

**Experiments span Phases 1 to 6** (Phase 1 baselines, Phase 2 imbalance and model families, Phase 3 feature engineering, Phase 5 advanced techniques + LLM head-to-head, Phase 6 deep explainability):

| Phase | Models / Strategies |
|-------|---------------------|
| 1 | Majority class, LogReg (default), LogReg (balanced), XGBoost (random), XGBoost (temporal), 4-rule engine, 4 single-rule baselines, GaussianNB, k-NN(5), IsolationForest |
| 2 | XGBoost × 7 spw values (1, 5, 17.4, 87, 172, 350, 870), +SMOTE, +ADASYN, +Undersample, +threshold tuning (test-set), +OOF threshold, +Focal Loss (all Mark); CatBoost, random forest, XGBoost, ExtraTrees, MLP, LightGBM and linear SVM, plus 3 averaged ensembles (all Anthony) |
| 3 | CatBoost/XGBoost/RF baseline-vs-+22-behavioral, 5-group ablation (velocity, amount-deviation, temporal, geographic, category-merchant), stacking (LogReg meta + simple/weighted avg), Mark's 5 statistical groups (Bayesian TE, per-merchant velocity, card×merchant repeat, frequency encoding, multiplicative interactions), TE α-sweep (1/10/100/500/2000), 53-feat clean stack, LogReg on 59 features |
| 5 | TreeSHAP explainability, Isolation Forest standalone + CatBoost hybrid weight sweep, per-category threshold optimization, single-feature ablation (top 8), 7-group feature-family ablation (Velocity / Baseline / Temporal / Geographic / Category / Mark-stat / AmountDev), CB+XGB+LGB simple-average + LogReg-stacked meta, isotonic + Platt calibration, LLM head-to-head (Claude Haiku 4.5, Claude Opus 4.6 — GPT-5.4 usage-limited) on stratified 50-sample test |
| 6 | TreeSHAP interaction values (39×39 matrix on 500 stratified samples), fraud subtype profiling (high/low amount × night/day × new/repeat merchant), LIME local explanations on 3 case studies (borderline TP, near-miss FN, confident FP), temporal-stability Spearman correlation across 3 monthly windows, greedy counterfactual analysis on 200 TPs, FN/FP/TP/TN feature-median forensics |

---

## Iteration Summary

### Phase 1: EDA + Baselines — 2026-04-27

<table>
<tr>
<td valign="top" width="38%">

**EDA Run 1 (Anthony):** Established AUPRC as primary metric, engineered 17 features, and ran 4 baselines. XGBoost dominated at AUPRC=0.9314 (random split) — 2.6× higher than best LogReg. Counterintuitive: class_weight='balanced' LogReg *lowered* AUPRC (0.36 → 0.25) despite lifting recall from 9% to 85%.<br><br>
**EDA Run 2 (Mark):** Audited temporal vs random split and added rules engine, GaussianNB, k-NN, and IsolationForest. XGBoost on temporal split: AUPRC=0.8237, which is 10.8 points below the random-split number. Only 943 unique cards in 1.05M transactions; card-level leakage drives the inflation.

</td>
<td align="center" width="24%">

<img src="results/mark_random_vs_temporal_split.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** Both runs together reveal that the "0.93 champion" exists only on a leaky evaluation setup. The honest production ceiling heading into Phase 2 is 0.8237. The supervised lift is large (0.82 vs 0.07 for IsolationForest), confirming labels are essential — unsupervised anomaly detection alone is operationally useless on this dataset.<br><br>
**Surprise:** Adding a 4th rule to the rules engine *lowered* AUPRC from 0.13 (best single rule: amt > P99) to 0.07. More domain knowledge encoded as OR-style rules can be worse than less, when each rule has low individual precision.<br><br>
**Research:** Hayat & Magnier (2025, arXiv:2506.02703): many fraud papers leak test data and skip a split by time; Davis & Goadrich (2006): AUPRC is the right metric for imbalanced data.<br><br>
**Best Model So Far:** XGBoost, temporal split — AUPRC=0.8237

</td>
</tr>
</table>

---

### Phase 2: Imbalance Strategies and Model Families (2026-04-28)

<table>
<tr>
<td valign="top" width="38%">

**Model Run 1 (Mark):** Fixed XGBoost (n_est=200, depth=6, lr=0.1) and swept 9 imbalance strategies on the temporal split: 7 scale_pos_weight values, SMOTE, ADASYN, random undersampling, threshold tuning, and focal loss. spw=5 wins AUPRC=0.8526, tied by focal loss (γ=2, α=0.25) at 4× the training time.<br><br>
**Model Run 2 (Anthony):** Compared 7 models on the same 17 features and the same split. CatBoost won with AUPRC=0.8872, ahead of random forest (0.8771) and XGBoost (0.8530). LightGBM fell to 0.4095. None of 3 averaged ensembles beat CatBoost alone (best 0.8736).

</td>
<td align="center" width="24%">

<img src="results/mark_phase2_leaderboard.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** The Phase 1 model (XGBoost spw=172) was not the optimal XGBoost configuration, just the textbook heuristic. Sweeping spw in {1, 5, 17.4} would have added +0.029 AUPRC for free. Phase 3 feature engineering and Phase 4 tuning must now beat AUPRC=0.8872, not 0.8237.<br><br>
**Surprise:** spw=87 falls into a local AUPRC minimum *below* spw=172 (0.7947 vs 0.8237). The spw → AUPRC relationship is non-monotonic with a local dip in the 50–200 range. Don't interpolate; sweep.<br><br>
**Research:** Hayat & Magnier (2025): SMOTE applied before the split leaks test data and inflates the scores; Trisanto et al.: focal loss is sensitive to γ, sometimes underperforms weighted cross-entropy on tabular fraud.<br><br>
**Best Model So Far:** CatBoost spw=5, 200 trees, temporal split: AUPRC=0.8872

</td>
</tr>
</table>

---

### Phase 3: Feature Engineering — 2026-04-29

<table>
<tr>
<td valign="top" width="38%">

**Domain Features (Anthony):** Engineered 22 behavioral features in 5 groups (velocity, amount z-score, temporal, geographic, category-merchant) on top of Phase 2's 17. CatBoost AUPRC jumped 0.8764 → 0.9824 (+0.1060) and Prec@95Recall went 0.31 → 0.93. Both sides use 500 trees here. With 200 trees in Phase 2, the 17-feature CatBoost scored 0.8872 AUPRC, with the same precision at 95% recall (0.315). Group ablation: velocity alone accounts for 0.0485 of the +0.1060 lift (46%). No other group accounts for more than 2.9%.<br><br>
**Statistical Features (Mark):** Layered 5 automated FE families on Anthony's 39-feature pipeline — Bayesian target encoding (Micci-Barreca 2001), per-merchant velocity (BreachRadar), card×merchant repeat, frequency encoding, multiplicative interactions. TE catastrophically poisoned the model: AUPRC 0.9791 → 0.4908 at α=100, never recovering above 0.84 even at α=2000. Best clean addition: per-merchant velocity (+0.0024 AUPRC).

</td>
<td align="center" width="24%">

<img src="results/phase3_ablation.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** Anthony's per-card velocity already captured nearly every signal worth capturing. Mark's clean additions (53-feat stack, no TE) reach 0.9811 — within 0.001 of the single best Mark group, confirming diminishing returns. Pair Mark's Phase 1 (random-split inflation), Phase 2 (SMOTE/ADASYN bottom-2), and Phase 3 (TE collapse) findings: every target-aware FE technique fails on temporal split.<br><br>
**Surprise:** Bayesian target encoding, invented in Micci-Barreca's 2001 paper *specifically for fraud detection* (ZIP/IP/SKU), costs 0.49 AUPRC at α=100 and hurts at every α tested. The cure (heavy smoothing) only "works" because it deletes the signal. Anthony's `cat_fraud_rate` uses only earlier payments in each category, so it avoids that trap. It does treat earlier frauds as already confirmed, which can take weeks in real life. The result does not lean on it: without it, AUPRC was 0.9849 (Phase 5).<br><br>
**Research:** Correa Bahnsen et al. (2016): per-card transaction-aggregation windows; Deotte/NVIDIA (2019) IEEE-CIS Kaggle 1st place: group-aggregation features beat model architecture; Micci-Barreca (2001): invented target encoding (now shown to fail under temporal split); Araujo et al. (CMU SDM 2017) BreachRadar: per-merchant rolling counts.<br><br>
**Best Model So Far:** CatBoost + 22 behavioral features (39 total), temporal split — AUPRC=0.9824, Prec@95Rec=0.9260

</td>
</tr>
</table>

---

### Phase 4: Hyperparameter Tuning + Error Analysis — 2026-04-30

<table>
<tr>
<td valign="top" width="38%">

**Tuning Run (Anthony):** 30-trial Optuna on 39-feature CatBoost: AUPRC went from 0.9824 to 0.9819 (-0.0005). Some labels in the notebook say 100 trials, but the study ran 30. Tuning is counterproductive on a saturated model. Threshold calibration (cost-optimal at 0.04) is the real production lever: catches 98.4% of fraud vs 92.6% at default 0.5. Learning curves show near-saturation (gap=0.016 at 100% data).<br><br>
**Error Analysis:** At the 0.04 threshold the tuned model missed 18 of 1,145 frauds. They were small ($17 median, against $589 for caught fraud) and came with fewer payments in the last 24 hours (2.56 on average, against 4.35). These are "blend-in" transactions that match the card's normal spending pattern.

</td>
<td align="center" width="24%">

<img src="results/phase4_threshold_calibration.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** Both Anthony (-0.0005 on 39f) and Mark (+0.0016 on 53f) independently find that Optuna tuning barely moves this saturated model. The default CatBoost hyperparameters are already at the dataset's information ceiling. The real production lever is threshold calibration: moving from 0.5 to 0.04 catches 6% more fraud at the cost of more analyst reviews.<br><br>
**Surprise:** Cost-optimal threshold (0.04) is far below 0.5, because a missed fraud is counted as 50 times the cost of a false alarm ($500 against $10). Some frauds score above 0.04 but below the default 0.5 cutoff. Operating at 0.04 catches nearly all fraud but requires analyst bandwidth to handle the increased alert volume.<br><br>
**Best Model So Far:** CatBoost + 39 features, temporal split: AUPRC=0.9824 (unchanged from Phase 3). Prec@95Rec was 0.9404 here, against 0.9260 in Phase 3. The model settings are the same, but Phases 4 to 6 rebuild the signals with new code and a few come out different. For example, both place signals there use the cardholder's home, not the shop.

</td>
</tr>
</table>

---

### Phase 5: Advanced Techniques + Explainability — 2026-05-01

<table>
<tr>
<td valign="top" width="38%">

**SHAP + IsoForest (Anthony):** TreeSHAP on CatBoost names `amt_cat_zscore` the #1 feature (|SHAP|=2.86), with velocity at #2 (vel_amt_24h=2.79). Group-level SHAP: Baseline 33.0%, Velocity 32.0%, Amount-Dev 23.0%, Geographic only 0.6%. Isolation Forest standalone AUPRC=0.3429 (2.9× worse than CatBoost); CatBoost+IsoForest hybrid finds optimal weight at 0.0, so unsupervised anomaly detection adds zero signal on labeled data. Per-category optimal thresholds vary from 0.11 (entertainment) to 0.78 (food_dining).<br><br>
**Stacking + LLM (Mark):** Group ablation confirms Velocity is load-bearing (-0.052 AUPRC, +$2,777 cost when dropped); Mark's 14 stat add-ons are redundant (+0.001 AUPRC, +$68 cost) — the 53-feat stack can be safely pruned to Anthony's 39-feat set. Simple uniform average of CB+XGB+LGB wins: AUPRC=0.9817, min cost $1,844 — beats every single learner *and* LogReg-stacked meta (which overfits with coefs CB=21.6 / XGB=2.3 / LGB=-2.6). Platt calibration lifts F1@0.5 by +3pp but raises cost by $80. LLM head-to-head on 50 stratified samples: CatBoost F1=1.000, Claude Opus 4.6 F1=0.864, Claude Haiku 4.5 F1=0.485 (codex/GPT-5.4 usage-limited).

</td>
<td align="center" width="24%">

<img src="results/mark_phase5_llm_vs_catboost.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** Three independent angles converge on the same finding: the saturated CatBoost cannot be improved by *any* trainable combiner. Anthony's IsoForest hybrid weight collapsed to 0.0; Mark's LogReg meta over-weighted CatBoost (21.6) and inverted LightGBM (-2.6) without beating a uniform average. The frontier finding: an arithmetic mean of three decorrelated boosters is the only thing that beats single CatBoost, and CatBoost itself perfectly classifies the stratified 50-sample LLM benchmark while Opus misses 24% of the frauds and takes 24.2 s per payment on average.<br><br>
**Surprise:** Calibration *hurts* expected dollar loss. Both isotonic and Platt cut Brier by 35-37% and ECE by 86-89%, and lift F1@0.5 from 0.906 → 0.934 — yet min expected cost rises from $2,192 to $2,272-$2,278. Calibration compresses the high-end of the score distribution, collapsing the cost-optimal threshold from 0.081 to 0.011. Calibration is deployment ergonomics (interpretable posteriors at thr=0.5), not a cost lever.<br><br>
**Research:** Lundberg & Lee (2017, NeurIPS) — TreeSHAP exact Shapley values. Liu et al. (2008, ICDM) — Isolation Forest for unsupervised anomaly. Wolpert (1992) — original stacked generalization. Niculescu-Mizil & Caruana (2005, ICML) — isotonic dominates Platt for trees when N≥1k (we have 125k). Naeini et al. (2015, AAAI) — 20-bin ECE convention.<br><br>
**Best Model So Far:** AUPRC champion: CatBoost + 39 features — AUPRC=0.9824, Prec@95Rec=0.9260. Cost champion (Phase 6 production candidate): simple-average ensemble (CB+XGB+LGB) on 53-feat — AUPRC=0.9817, min expected cost $1,844 (-12.5% vs Phase 4 single CatBoost).

</td>
</tr>
</table>

---

### Phase 6: Deep Explainability & Model Understanding — 2026-05-02

<table>
<tr>
<td valign="top" width="38%">

**Explainability Run (Anthony):** Six diagnostics on a re-run of the 39-feature CatBoost. This re-run scored AUPRC=0.9431, not 0.9824. Its 1 hour to 7 day windows came out 1,000 times too long. This code does that on pandas 3, which stores time in microseconds. Read the numbers from this run as describing that weaker model. (Found in December 2026, after the reports were written.) The six: TreeSHAP interaction values, fraud subtype profiling, LIME case studies, temporal stability, counterfactual analysis, and FN/FP forensics. SHAP interaction matrix (39×39 on 500 stratified samples): `amt_cat_zscore` is a hub node. It appears in ALL top 5 interaction pairs (strongest with `cat_fraud_rate` = 0.422). Counterfactual on 200 TPs: setting just 1 feature to the legitimate median flips 85.5% of fraud predictions below 0.5; 12.5% need 2 features, 2% need 3. Temporal stability: Spearman ρ on per-window SHAP rankings is 0.992 / 0.987 / 0.994 across three monthly windows.

</td>
<td align="center" width="24%">

<img src="results/phase6_anthony_counterfactual.png" width="220">

</td>
<td valign="top" width="38%">

**Combined Insight:** The same `amt_cat_zscore` finding from Phase 5 (top global SHAP) generalizes in two ways: it's the connective tissue of the model's reasoning (hub of all top interactions, dominates every fraud subtype with 1.7× higher reliance on high-amount fraud), AND it's the model's load-bearing weakness (85.5% of caught fraud is one-feature-flippable). The model has converged on a single dominant signal — strong when the signal fires, brittle when an adversary normalizes it.<br><br>
**Surprise:** Missed fraud (FN) has *negative* `amt_cat_zscore` (-0.07) and $49 median amounts, against $733 for caught fraud. The blind spot is small "blend-in" fraud that matches the stolen card's normal spending pattern. Also surprising: SHAP and LIME agree only 20-40% on individual cases despite agreeing globally.<br><br>
**Research:** Kong et al. (2024, CFTNet): counterfactual examples used as extra training data for fraud models. Ostrowski & Hryniewicz (2025, CEUR-WS Vol-4059): how to measure whether feature importance stays stable over time. Lundberg et al. (2020): TreeSHAP exact interaction values. Springer LNCS (2024): SHAP vs LIME on tabular fraud, SHAP global, LIME local.<br><br>
**Best Model So Far:** Unchanged from Phase 5. AUPRC champion: CatBoost + 39 features, AUPRC=0.9824, Prec@95Rec=0.9260. Cost champion: simple-average ensemble (CB+XGB+LGB) on 53-feat, AUPRC=0.9817, min expected cost $1,844. Phase 6 added no model lift. It left two things to check again on a correct run: 1) feature importance barely moved across 3 months (ρ>0.986), 2) changing one feature could hide 85.5% of caught fraud.

</td>
</tr>
</table>

---

### Phase 7: Testing + README + Polish — 2026-05-03

<table>
<tr>
<td valign="top" width="38%">

**Quality Floor Tests (Anthony):** Expanded the test suite from 14 → 46 tests across 4 files. New `test_train_production.py` (21 tests) validates all model artifacts exist, feature columns match the canonical 53-column order, threshold logic is consistent, production metrics meet quality floors (AUPRC≥0.97, AUROC≥0.99, F1≥0.90, all base learners≥0.95), and the ensemble beats every individual learner on expected cost. New `test_inference_e2e.py` (11 tests) covers determinism, batch-vs-single agreement (within 1e-4), alert flag logic, PredictionResult serialization, edge cases (extreme/negative values), and verifies that the ensemble probability is the arithmetic mean of three base learners. Plus README overhaul (architecture diagram, Quick Start, project structure, limitations, 12 references) and `EXPERIMENT_LOG.md` consolidating 31 experiments.<br><br>
**Deployment Surface (Mark):** Added the layer Anthony left for him: 48 more tests across 4 files (94 total in ~6s). `test_latency_regression.py` (12 tests) encodes Phase 6 latency findings as floors: p50<25ms single, p99<150ms, batch ≥30k rows/s, single-vs-batch ≥100× speedup, ≥100× faster than Opus at p99. `test_robustness_regression.py` (12 tests) encodes counterfactual fragility (≤90% one-flippable) and temporal stability (3 monthly windows) as regression tests. `test_app_smoke.py` (10 AST-based tests) catches Streamlit regressions like a removed `@st.cache_resource`. Built `api.py` (FastAPI: `/health`, `/info`, `/predict`, `/predict_batch`) + 14 tests using TestClient + stub-detector pattern, `Dockerfile` + `.dockerignore`, a GitHub Actions workflow, and `final_report.md` (~4500 words, research-paper-style consolidation with negative results section).

</td>
<td align="center" width="24%">

<img src="results/mark_phase6_latency.png" width="220">

**94 tests, 8 files, ~6s**

</td>
<td valign="top" width="38%">

**Combined Insight:** Anthony's metric-floor tests + Mark's latency-floor tests + Mark's robustness-floor tests together form a full regression cage that catches three classes of degradation a single layer would miss: model quality (Anthony's AUPRC/AUROC/F1 floors), serving speed (Mark's p50/p95/p99 floors), and model behaviour under attack/drift (Mark's counterfactual + temporal-stability floors). 45 of the 94 tests check saved files, such as the metrics and the speed results, so they only catch a drop after someone runs the training, the speed test or the Phase 6 notebook again. 17 tests load the trained models, and they are skipped if the model files are missing.<br><br>
**Surprise:** Mark's `test_model_card_exists` fix exposed a real cross-platform bug, not a Windows quirk — `read_text()` without `encoding=` defaults to the system codec (cp1252 on Windows), which can't decode UTF-8 punctuation in the model card. Pinning `encoding="utf-8"` is correct cross-platform behaviour. Also: a Streamlit static AST test costs 10ms per test and catches the kind of regression a unit test would miss (e.g., removing `@st.cache_resource` doesn't break a unit test, but makes the demo unusable).<br><br>
**Research:** Mitchell et al. (2018, FAT*) — *Model Cards for Model Reporting*; the API's `/info` endpoint exposes the same metadata over HTTP that the model card describes in prose. Caruana et al. (2004, ICML) — *Ensemble Selection from Libraries of Models*; the regression tests lock in the simple-average ensemble choice. FastAPI docs (2025) — `TestClient` + `monkeypatch.setattr` stub pattern for testing without loading the booster set.<br><br>
**Final Metrics (Mark's production ensemble, n=209,715 test):**

| Model | AUPRC | AUROC | F1@0.5 | Min Cost |
|-------|------:|------:|-------:|---------:|
| Ensemble (avg) | 0.9840 | 0.9998 | 0.946 | $1,705 |
| XGBoost | 0.9828 | 0.9998 | 0.944 | $1,850 |
| LightGBM | 0.9787 | 0.9994 | 0.941 | $2,948 |
| CatBoost | 0.9781 | 0.9997 | 0.880 | $2,088 |

**Project complete.** 7 phases, 31 logged experiments, 7 key findings, 94 tests across 8 files, two inference surfaces (Streamlit UI + FastAPI), one Dockerfile, one consolidated research report.

</td>
</tr>
</table>

---

## Architecture

```mermaid
graph TD
    subgraph Data Pipeline
        A[Raw HuggingFace Dataset<br/>1.05M transactions] --> B[Temporal Split<br/>80/20 at 2019-12-13]
        B --> C[Feature Engineering<br/>53 features: baseline + velocity + amount-dev + temporal + geographic + category + merchant + interactions + freq]
        C --> D[Frequency Encoding<br/>merchant/state/city counts<br/>fit on train only]
    end

    subgraph Training
        D --> E[CatBoost<br/>600 iter, depth=6, balanced]
        D --> F[XGBoost<br/>400 iter, depth=6, spw=ratio]
        D --> G[LightGBM<br/>400 iter, 63 leaves, spw=ratio]
    end

    subgraph Inference
        E --> H[Simple Average Ensemble<br/>p = mean CB, XGB, LGB]
        F --> H
        G --> H
        H --> I{p >= threshold?}
        I -->|Yes| J[FRAUD ALERT]
        I -->|No| K[LEGIT]
    end

    subgraph Explainability
        E --> L[TreeSHAP in the notebooks<br/>Global + Interaction]
        E --> M[Top-K Features per transaction<br/>CatBoost importance x value]
    end

    style H fill:#2E86AB,color:white
    style J fill:#E63946,color:white
    style K fill:#2A9D8F,color:white
```

---

## Quick Start

```bash
# Clone and setup
git clone https://github.com/anthonyrodrigues443/Fraud-Detection-System.git
cd Fraud-Detection-System
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt "pandas<3"
# pandas stays below 3 because on pandas 3 the time windows come out 1,000 times too long

# Run tests (111 tests, a few seconds, one is skipped without the payment file)
PYTHONPATH=src pytest tests/ -v

# Launch FastAPI service (machines)
uvicorn api:app --host 0.0.0.0 --port 8000

# Container build + run
docker build -t fraud-detection-api:1.0.0 .
docker run --rm -p 8000:8000 fraud-detection-api:1.0.0
curl http://localhost:8000/health   # {"status":"ok",...}
```

The training script, the app and the speed test also need a data file that is not in the repo. To build it, get the zip from [Hugging Face](https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions) and take out the CSV.

```bash
# Build the data file
mkdir -p data/raw data/processed
# save the CSV as data/raw/fraud_transactions.csv, then:
python src/mark_phase3_precompute.py

# Train production ensemble (uses cached models if they exist)
python src/train_production.py

# Launch Streamlit UI (humans)
streamlit run app.py

# Benchmark inference latency
python src/benchmark_latency.py
```

To repeat the December run, and to run the one test that is skipped, put a copy of the CSV in `data/raw/unpacked/`:

```bash
mkdir -p data/raw/unpacked
cp data/raw/fraud_transactions.csv data/raw/unpacked/credit_card_fraud_transactions.csv
pip install optuna
python src/time_ordered_rerun.py build
python src/time_ordered_rerun.py tune
python src/time_ordered_rerun.py train     # 87 runs, 5 hours of computing, 4 runs at a time
python src/time_ordered_rerun.py report
```

---

## Project Structure

```
Fraud-Detection-System/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                              # Streamlit production demo
├── src/
│   ├── mark_phase3_features.py         # Builds the 22 signals and Mark's features, in time order
│   ├── mark_phase3_precompute.py       # Writes the data file that training and the app need
│   ├── time_ordered_signals.py         # The 22 signals from earlier payments only (December run)
│   ├── time_ordered_rerun.py           # Trains and scores the December run
│   ├── data_pipeline.py                # Feature materialization + freq encoding
│   ├── train_production.py             # Train CB + XGB + LGB ensemble
│   ├── predict.py                      # FraudDetector inference wrapper
│   └── benchmark_latency.py            # Latency profiling (p50/p95/p99)
├── models/
│   ├── cb.cbm                          # CatBoost model
│   ├── xgb.json                        # XGBoost model
│   ├── lgb.txt                         # LightGBM model
│   ├── freq_encoders.json              # Frequency encoder maps
│   ├── feature_cols.json               # Canonical 53-column order
│   ├── threshold.json                  # Cost-optimal + default thresholds
│   ├── production_metrics.json         # Full test-set evaluation
│   └── model_card.md                   # Model card (HF/Google format)
├── notebooks/
│   ├── phase1_eda_baseline.ipynb       # Phase 1: EDA + baselines
│   ├── phase2_model_comparison.ipynb   # Phase 2: 7 models + 3 ensembles
│   ├── phase3_feature_engineering.ipynb # Phase 3: 22 behavioral features + ablation
│   ├── phase4_tuning_error_analysis.ipynb  # Phase 4: Optuna + error analysis
│   ├── phase5_advanced_llm.ipynb       # Phase 5: SHAP + IsoForest + single-feature ablation
│   ├── phase6_anthony_explainability.ipynb # Phase 6: Interaction SHAP + counterfactual
│   └── phase1_mark_... to phase5_mark_...  # Mark's notebooks, Phases 1 to 5 (the LLM comparison is in his Phase 5)
├── results/                            # All plots, metrics, experiment artifacts
├── reports/                            # Daily research reports (day1-day7) + final_report.md
├── api.py                              # FastAPI inference service (/health, /info, /predict, /predict_batch)
├── Dockerfile                          # Python 3.11-slim production container
├── .dockerignore
├── .github/workflows/ci.yml            # pytest + Docker-build smoke job
├── tests/
│   ├── test_data_pipeline.py           # 8 tests: feature pipeline + encoders
│   ├── test_time_order.py              # 17 tests: no signal looks ahead
│   ├── test_predict.py                 # 6 tests: FraudDetector predict_one/batch
│   ├── test_train_production.py        # 21 tests: artifacts, metrics floors, thresholds
│   ├── test_inference_e2e.py           # 11 tests: determinism, edge cases, serialization
│   ├── test_latency_regression.py      # 12 tests: p50/p95/p99 + batch + speedup floors
│   ├── test_robustness_regression.py   # 12 tests: counterfactual + temporal-stability + experiment-log invariants
│   ├── test_app_smoke.py               # 10 tests: Streamlit AST static checks
│   └── test_api.py                     # 14 tests: FastAPI with stub detector
└── data/                               # Not in the repo, see Quick Start
    ├── raw/                            # Original HuggingFace download
    └── processed/                      # Feature-engineered parquet
```

---

## Limitations & Future Work

1. **Simulated dataset.** The simulator puts every shop at a random spot near the cardholder's home, so place says nothing about fraud. Fraud and normal payments are both 76 km from home on average. The two place signals got 0.3% of CatBoost's feature importance in Phase 3. Real-world deployment would require re-training on real payments.
2. **Model saturation.** Phase 4 Optuna tuning was counterproductive (-0.0005 AUPRC). The learning curve is almost flat too, so more of the same data would add little. New signals or real payments are the next step.
3. **Single-feature adversarial vulnerability.** In the Phase 6 re-run, 85.5% of caught fraud could be hidden by normalizing one feature to the legitimate median. Production systems should require multi-signal agreement before clearing a transaction.
4. **GPT-5.4 comparison incomplete.** The Phase 5 codex run hit OpenAI usage limits. A re-run would complete the frontier LLM comparison table.
5. **Calibration vs cost trade-off.** Platt/isotonic calibration improves Brier and ECE but raises expected dollar loss by ~$80. The ensemble ships uncalibrated; operators needing interpretable posteriors should apply Platt scaling post-hoc.

---

## References

- Davis & Goadrich (2006) — AUPRC as primary metric for imbalanced classification
- Hayat & Magnier (2025, arXiv:2506.02703): data leakage and missing time splits in fraud papers
- Correa Bahnsen et al. (2016): per-card transaction-aggregation windows for fraud
- Deotte/NVIDIA (2019) IEEE-CIS Kaggle 1st place — feature engineering > model architecture
- Micci-Barreca (2001) — Bayesian target encoding (shown to fail on temporal split)
- Araujo et al. (CMU SDM 2017) BreachRadar — per-merchant rolling counts
- Lundberg & Lee (2017, NeurIPS) — TreeSHAP exact Shapley values
- Liu et al. (2008, ICDM) — Isolation Forest for unsupervised anomaly detection
- Wolpert (1992) — stacked generalization
- Niculescu-Mizil & Caruana (2005, ICML) — isotonic vs Platt calibration for trees
- Kong et al. (2024, CFTNet): counterfactual data augmentation for fraud detection
- Lundberg et al. (2020) — TreeSHAP exact interaction values
