# Model card: electricity theft inspection-priority model

**Intended use:** rank electricity customers by estimated theft risk so a utility can order its inspection visits.
**Not for:** billing, fines, disconnection or any automatic action against a customer. Every flag needs a physical check.

**Models:** feed-forward network (47 → 64 → 32 → 1, dropout 0.3, L2 1e-4, 5,185 parameters); 1-D CNN on raw daily readings
(10,097 parameters); random forest; logistic regression; rank-average ensembles.

**Data:** SGCC electricity theft dataset (Zheng et al., 2018): 42,372 customers, daily kWh from 1 Jan 2014 to 31 Oct 2016, China.
8.53% labelled thieves. Stratified split 70/15/15; all fitting on training data only; thresholds chosen on validation.

**Performance (test set, 6,356 customers, cost = 5 × missed thief + 1 × wasted visit):**

| Model | ROC-AUC (95% CI) | Recall | Precision | Cost (95% CI) |
|---|---|---|---|---|
| Ensemble RF + NN + CNN | 0.830 (0.813–0.847) | 46.9% | 37.5% | 1,864 (1,705–2,037) |
| Feed-forward NN | 0.801 (0.781–0.820) | 47.2% | 31.0% | 1,999 (1,837–2,176) |
| Flag nobody | – | 0% | – | 2,710 |

The riskiest 10% of customers (by the NN) contain 42.4% of thieves, 4.2× the random rate.

**Fairness (NN at threshold 0.615):**
- Honest customers with poor meter data (> 30% missing) are wrongly flagged at 12.8% vs 8.3% for good meter data (the gap is significant).
  Group-specific thresholds reduce the gap to 0.9 points at no extra cost.
- Thieves among the lowest-usage 25% of households are rarely caught (3.0% vs 53.5%).

**Known limits:**
- Collected in China on smart meters; not validated for Pakistan.
- Cannot see hooks that bypass the meter.
- Labels reflect past inspection choices (label bias).
- Outages and load-shedding can look like theft.
- No demographic attributes, so fairness is audited through proxy groups only.

**Required safeguards:** human verification, reasons shown to the inspector and the customer, a right to appeal, monthly
fairness reports, retraining and a pilot on local data, privacy protection for daily usage data.
