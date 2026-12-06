# Assumptions and choices

Every number or rule chosen by me rather than estimated from the data goes here, with the reason.
Rules marked **fixed before results** were written before any model output was looked at.

## Data

- Source: Lending Club accepted loans 2007–2018Q4 (Kaggle, `wordsforthewise/lending-club`), FRED `UNRATE` and `TB3MS`. Licence and download date: see README.
- Snapshot date = the latest payment month in the file. Ages "at the snapshot" are measured to that month.
- Rows without a loan amount are file footers and are dropped.

## Default definition (fixed before results)

- **Default** = loan status `Charged Off`, `Default`, or `Does not meet the credit policy. Status:Charged Off`.
- **Non-default (resolved)** = `Fully Paid` or `Does not meet the credit policy. Status:Fully Paid`.
- **Open** = everything else (`Current`, `In Grace Period`, `Late (16–30 days)`, `Late (31–120 days)`): outcome unknown.
- "Does not meet the credit policy" loans (2007–2010, issued outside the later credit policy) are kept with their underlying outcome and flagged `policy_fail`, because they are real loans with real outcomes. Sensitivity: results are re-run without them where it matters.
- **Default month** = the month after the last payment received (the first missed payment), or month 1 if nothing was ever paid. Lending Club charges a loan off months later; our event date is the first missed payment of a loan that ended in default.

## Two targets

- **Lifetime outcome** (Stages 1–2): default vs fully paid, on resolved loans only. Open loans are dropped, never counted as non-default. For recent issue years this sample over-represents defaults and early payoffs (right-censoring); every recent-year number carries that warning.
- **12-month default** (Stage 3 PD model): default month ≤ 12. Loans that are paid off within 12 months count as **non-defaults** (standard practice: they survived the window). Loans that default after month 12 also count as non-defaults for this target. This outcome is known for any loan at least **18 months old at the snapshot** (12 months plus about 6 months for a missed payment to show up as a charge-off). Open loans that old count as non-defaults at 12 months, which avoids the censoring bias of the lifetime target.

## Time split for the PD model (fixed before results)

- Train: issued 2007–2014.
- Validation: issued 2015.
- Test: issued 2016 onward, and at least 18 months before the snapshot.
- Rows are never shuffled across years. Binning, WoE, hyperparameters and any cutoff are chosen on train and validation only.

## Feature treatment

- Allowed features: origination-time fields only (`loan_features` table). Payments, recoveries, last payment date, outstanding principal, later FICO pulls, hardship and settlement fields are excluded from all models.
- Interest rate, grade and sub-grade are Lending Club's own risk pricing. The scorecard is built **without** them (borrower information only), so it can be compared with Lending Club's grades; a version with grade is reported separately.
- Income ≤ 0, debt-to-income < 0 or > 100, and FICO outside 300–850 are set to missing. Revolving utilisation is capped at 150%.

## Choices made after review (logged, not hidden)

- **Mortgage accounts (`mort_acc`) dropped from the models.** The field was not recorded before 2012 (100% missing for 2007–2011), so its "missing" bin disappears after the training years and its PSI is 1.29: a recording change, not borrower drift. With it, the scorecard's test Gini is 0.2986; without it, 0.2980. Kept as a sensitivity check in `reports/tables/s3_sensitivity_mort_acc.csv`.
- **Gradient boosting benchmark tuned lightly.** Three regularisation settings, each early-stopped on 2015; the pick uses 2015 Gini only. Test Gini is reported for the chosen setting only.
- **Intercept shift (diagnostic only).** A log-odds shift is fitted on 2015 and applied unchanged to 2016–17 to show how much of the calibration gap a simple update closes. The model is never recalibrated on the test years.
- **Realised return sample** includes 60-month loans issued up to 2013; the same tables are repeated for 36-month loans only, to separate term from pricing.

## Stage 4: lifetime default model (fixed before results, 11 Nov 2026)

**Loan-month table**
- One row per loan per month at risk, months 1, 2, … from issue. `event = 1` in the default month (first missed payment of a loan that ended in default), else 0.
- A loan stops contributing after its default month, its payoff month (paid-off loans contribute rows up to and including the payoff month, all with `event = 0`), or the end of the observation window, whichever comes first. Early payoff is **censoring**, not a non-default outcome.
- **Observation window ends September 2018**, six months before the March 2019 snapshot. A payment missed in the last six months may not yet show up as a charge-off, so rows after September 2018 are dropped for every loan, and a default dated after that month is treated as censored.
- **Sample:** loans whose id is divisible by 5 (a fixed 20% sample by loan, all months of each sampled loan kept). The same sample is used for fitting and evaluation.

**Macro series** (FRED, monthly): US unemployment rate `UNRATE` and 3-month Treasury-bill rate `TB3MS`, both in percent, matched to the **calendar month of each row** (same month, no lag). They describe conditions while the loan is alive, not at origination.

**Models** (discrete-time hazard: logistic regression on loan-month rows)
- **Model A, no macro:** loan-age bands (1–3, 4–6, 7–9, 10–12, 13–18, 19–24, 25–36, 37–48, 49–60 months), the same bands up to 36 months for 60-month loans (age × term interaction; bands past 36 months only contain 60-month loans, so they need no interaction), and the nine WoE borrower features of the v1 scorecard (binners refitted on 2007–14 exactly as in v1).
- **Model B, with macro:** Model A plus `UNRATE` and `TB3MS`.
- Same split as v1, by issue year: train 2007–14, validation 2015, test 2016 onward. Nothing is tuned on the test years.

**Evaluation**
- Likelihood-ratio test of B against A on the training rows; out-of-time log-loss on validation and test rows.
- Predicted vs observed defaults, as expected defaults (sum of predicted monthly hazards over the rows at risk) against actual defaults: (1) by issue year in the first 12 months of each loan, comparable with the v1 scorecard's 12-month gap; (2) by calendar year of the row.
- 2008–09 are training years: results for them are in-sample and are labelled that way.

**Stability**
- Refit Model B without the crisis rows (calendar 2008–2010).
- Refit Model B dropping one calendar year of rows at a time.
- Report the macro coefficients with 95% intervals each time. If the effect disappears or changes sign, that is reported as the finding.
- Associations only: a macro coefficient is never described as a causal effect.
- *Added after the first results (logged here, not hidden):* one diagnostic refit of Model B with a linear issue-year trend, because the unemployment coefficient came out negative. It tests whether unemployment is standing in for vintage drift. It is not used for prediction.

## Stage 5: scenario-weighted ECL (fixed before results, 11 Nov 2026)

This illustrates the IFRS 9 method on a US consumer book. It is **not a real provision**: LGD, staging, scenarios and weights are my own stated assumptions.

**Portfolio and date**
- Reporting date: **30 September 2018**, the end of the Stage 4 observation window, so every input is something a lender would have known on that date.
- Portfolio: loans in the Stage 4 sample (20% of loans) still performing at the reporting date (not defaulted, not paid off, before maturity). Totals are for the sample; ECL is reported mainly as a percentage of exposure.

**Formula.** For each loan and each month t after the reporting date, up to maturity: ECL = Σ marginal PD_t × LGD × EAD_t × DF_t.
- Marginal PD_t = h_t × S_(t−1), where h_t is the monthly default hazard and S the probability the loan is still running (neither defaulted nor prepaid): S_t = Π (1 − h_s − q_s).
- **Default hazard h_t:** Stage 4 **model A** (no macro). Model B is not used: its unemployment effect has the wrong sign and stands in for a time trend (Stage 4 finding).
- **Prepayment q_t:** the observed monthly payoff rate by loan-age band and term, measured on loan-months in the 24 months before the reporting date (payoff at maturity excluded). Sensitivity: no prepayment.
- **EAD_t:** the scheduled amortisation balance at the start of month t, from amount, rate and term, assuming payments were made on schedule. Actual balances at the reporting date are not in the data.
- **DF_t:** discounting at the loan's own interest rate, (1 + rate/12)^−t.
- **LGD:** estimated by grade from defaulted loans issued 2007–2014 (time for recoveries to come in): 1 − (recoveries − collection fee) ÷ principal outstanding at default, pooled within grade. Recovery timing is not discounted. Sensitivity: ±10 percentage points.
- 12-month ECL uses t = 1–12; lifetime ECL uses all remaining months.

**Staging (my simplification)**
- Stage 2 if the loan was graded C or worse at origination, **or** its baseline 12-month PD at the reporting date is at least 2 times its 12-month PD at origination (months 1–12, same model and scenario). Otherwise Stage 1.
- Stage 1 carries 12-month ECL, Stage 2 lifetime ECL. No Stage 3: defaulted loans have already left the portfolio.

**Scenarios: multipliers on the model A hazard, not macro paths** (m × h, capped at 1). Each multiplier is an observed ÷ predicted ratio from model A, used as an assumption:
- **Baseline:** observed ÷ predicted defaults on all sampled loan-months in the 12 months before the reporting date (October 2017 – September 2018). It brings the model to the level of recent experience, which a lender knew on the reporting date.
- **Adverse: 1.47**, the worst post-2014 vintage gap (2016 loans, first 12 months).
- **Severe: 1.69**, the 2008 vintage gap (first 12 months; only 498 sampled loans). Sensitivity: 1.55, the 2008 ratio from the v1 scorecard on all 2,393 loans.
- Adverse and severe are levels relative to model A, not applied on top of the baseline. If the measured baseline multiplier came out at or above 1.47, the scenarios would be re-specified before any ECL is reported.
- **Weights: 60 / 30 / 10** (baseline / adverse / severe). Sensitivity table with 100/0/0, 80/15/5 and 40/40/20.
- ECL is computed per scenario and then weighted; PDs are never averaged first, because ECL is non-linear in the hazard (survival and prepayment). Staging is fixed under the baseline scenario.

## Seeds

- Random seed `20261111` everywhere (bootstrap, sampling, gradient boosting).
