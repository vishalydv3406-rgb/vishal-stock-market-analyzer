# Implementation audit

## Delivered

- [x] Download and audit a pinned FNSPID prefix and NSE partitions, with provider hashes, company dates and missingness.
- [x] Run FinBERT on company text, standardize shocks and review event mentions and issuer links.
- [x] Train price baselines, trees, LSTM, compact TFT, adaptive ensembles and graph convolution for 11 companies.
- [x] Compare chronological splits, expanding-window trees, ablations, block bootstrap intervals and calibrated coverage.
- [x] Provide 16 local views, hybrid retrieval, scenarios, event studies, anomaly detection, explanations, drift checks and a research report.
- [x] Publish the source repository and a separate, aggregate-only hosted results explorer.
- [x] Exercise both markets in Streamlit, browse the running app and verify the public explorer at desktop and mobile widths.

## Open work and boundaries

- [ ] Obtain authoritative publication timestamps, independent NLP annotations and timestamped Indian news with verified rights. The Indian cohort uses sparse corporate actions.
- [ ] Reconcile source adjustments, official NSE downloads and RBI or FRED vintages. Additional variables such as institutional flows, inflation and supplier links require verified records.
- [ ] Compare rolling ensemble refits. ARIMA, GRU and graph GRU have been evaluated separately. No claim of independent state-of-the-art validation.
- [ ] Expand FiQA and independent citation evaluation. Headline polarity by aspect is approximate. The assistant uses extractive answers.
- [ ] Verify private mounted data in Docker. CI checks lightweight container startup. Full Streamlit cloud hosting requires permitted storage for private inputs. The public site intentionally excludes them.
