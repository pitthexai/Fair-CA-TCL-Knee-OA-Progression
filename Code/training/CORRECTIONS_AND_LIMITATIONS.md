# Scientific corrections (2026-10-26)

Historical notes below are retained. For the completed 2026-10-28 audit, final
implementation, verification limits and Colab commands, see
[CA_TCL_AUDIT_REPORT.md](CA_TCL_AUDIT_REPORT.md). In particular, full CA uses
within-knee consistency, not censored-embedding uniformity or cross-knee overlap.

1. Removed unsupported censored–censored risk ordering. Full CA-TCL now adds **label/time-agnostic censored-embedding uniformity**. This is a proposed regularizer, not proof of ordering or similarity of latent event times. Supervisor approval of this mathematical definition is required before manuscript claims.
2. Final-test calibration plots and CSVs are generated at 24, 48, 72 and 84 months (1-KM in predicted-risk quintiles), based on validation-fitted cumulative-hazard scaling. Horizons must be verified for support; no test-based tuning.
3. Final-test participant-cluster bootstrap 95% percentile confidence intervals for Harrell C-index and paired differences, and descriptive follow-up-duration strata C-index, are generated per seed. These strata are observational and may be selection-biased. No simulated censoring is claimed.
4. Important limitations: 95% CIs currently cover **Harrell C-index only**, not C-td or IBS. No full GPU/image-dataset end-to-end validation has been performed. These are material remaining limitations and this package must not be represented as fully scientifically validated.

5. Updated Full CA-TCL: replaced censored-embedding uniformity with shared event-free overlap-weighted **within-subject** augmentation consistency; no censored-censored risk ranking or cross-subject attraction. See CA_TCL_SCIENTIFIC_DESIGN.md.
