# AI-Based Stock Market Sentiment Analysis and Price Forecasting Using NLP and Deep Learning

## Research objective

Can financial text and macroeconomic features improve a regime-adaptive forecast? Compare the full system against a numerical ensemble and the simple assumption that the next return will be zero. All figures below come from the [chronological holdouts](results/summary.csv). See [paired error intervals](results/comparisons.csv) for each comparison.

**Conclusion.** The multimodal model often reduced error relative to a numerical ensemble. Persistence remained difficult to beat. The results do not support deploying these models for financial decisions.

## Data audit

| Market | Companies | Text | Study period |
|---|---|---|---|
| US | Agilent, Alcoa, American Airlines, Apple, Advance Auto Parts | 2,087 Nasdaq headlines from FNSPID | 2020–2023 with issuer-specific start dates |
| India | Reliance Industries, TCS, Infosys, HDFC Bank, ICICI Bank, ITC | 52 corporate actions | 2022–2025 |

The first 130 million bytes of the [FNSPID Nasdaq partition](https://huggingface.co/datasets/Zihan1004/FNSPID) supplied a convenience sample. The parser skips malformed rows, including a possible truncated final record. A ticker match plus a name or ticker mention and a Nasdaq HTTPS link are required. Agilent and Alcoa require name matches. Keep unique titles and links, capped at two per issuer and UTC day to bound compute. This cap biases counts and can hide genuine news bursts. The study does not establish liquidity or population representativeness.

US daily bars use the Yahoo Finance close excluding dividends. The Indian cohort uses [Indian Markets](https://huggingface.co/datasets/tejhq/indian-markets) NSE adjusted partitions and action records. Indian OHLC uses each day's adjustment factor divided by the initial factor. The resulting index preserves adjusted returns. The overview uses the actual spot close. A forecast applied to spot is an illustrative value and cannot anticipate a future corporate action. Provider adjustments and revisions have not been independently reconciled. Annual files, raw input hashes and per-issuer manifests are recorded under [results](results).

Each company has its own observed sessions and model. News enters on the first session strictly after its UTC date. Date-only corporate actions enter after ex-date. That date cannot establish actual publication time. Source ingestion times are unknown. Download times refer to local snapshots. The archive does not support intraday conclusions. Missing news enters as zero with an explicit availability mask. Dates before archive coverage can affect early trailing baselines.

Direct NSE requests timed out. FRED and SEC download requests returned HTTP 403. Indic-Finance lacked verified reuse terms and includes future-return labels, so it was excluded. Neither RBI vintages nor independently released inflation and institutional flow data enter this study. Price-based macro proxies include the US ten-year Treasury yield, crude oil, INR per USD, VIX and the relevant market index, lagged one observed session. The current historical snapshots offer no vintage guarantees. Financial PhraseBank may overlap FinBERT training and cannot provide an independent test here. FiQA retrieval labels are unsuitable for direct sentiment scoring.

## Architecture

```mermaid
flowchart LR
    P[OHLCV and lagged proxies] --> F[As-of features]
    N[Financial text] --> B[FinBERT and event mentions] --> F
    F --> M[Tree, LSTM and TFT]
    F --> H[Filtered HMM]
    H --> W[Context weights]
    M --> W
    W --> C[Calibration] --> D[Replay dashboard]
    M --> S[TreeSHAP] --> D
    N --> R[Date filter and retrieval] --> D
    P --> G[Market-specific stock graph] --> E[Model comparison] --> D
```

### Multimodal learning and sentiment shocks

[FinBERT](https://huggingface.co/ProsusAI/finbert) supplies positive, negative and neutral probabilities. Tone equals positive minus negative probability. The daily feature set includes tone dispersion, five-session tone, article counts, freshness, keyword event mentions and an availability mask. Price features include RSI, MACD, average true range, moving average gaps, volatility and drawdown. Standardization uses training rows only, with clipping at eight standard deviations.

Shock z equals current daily tone minus its prior 60-session mean, divided by prior standard deviation floored at 0.1. At least 20 prior observations are required. Scores clip at ±10. Flag news sessions with absolute z of at least two. The shock group adds count, event and disagreement deviations, plus a price interaction. An event mention or a co-movement cannot establish causality. The event study computes pre- and post-window returns, event-day excess return and the sum of daily stock minus index returns over complete windows.

The exploratory issuer linker matches company names and ticker forms. Rule-based patterns expose the supporting phrases for each event and attach the headline tone to each aspect. The [12 development checks](results/nlp_checks.csv) agreed with the selected sentiment label in 12 cases and the event criterion in 11. The examples are author-selected and the labels are model-authored. They cannot replace independent annotation. Corpus-level topic clusters serve only retrospective exploration.

### Multi-horizon transformer

Following [Lim et al.](https://arxiv.org/abs/1912.09363), this compact single-series Temporal Fusion Transformer uses gated residual variable selection, recurrent processing and causal attention. Each issuer has its own model, so the network omits static context. The decoder sees learned horizon positions only. For h in {1,3,5}, the target is 100 × (close[t+h] / close[t] − 1). For residual e and quantile τ, pinball loss equals max(τe,(τ−1)e). Sorted outputs estimate 0.05, 0.50 and 0.95 quantiles. The ensemble uses the median. Neural models train for eight epochs with Adam and seed 42. Separate logistic and tree models estimate direction probability and the square root of summed squared future percentage returns.

```mermaid
flowchart LR
    X[Input sequence] --> V[Variable selection] --> L[Encoder LSTM]
    L --> D[Decoder LSTM]
    K[Horizon embeddings] --> D
    L --> G[Gated skip and enrichment]
    D --> G
    G --> A[Causal attention] --> Q[Quantiles by horizon]
```

### Regime-adaptive ensemble

A three-state hidden Markov model uses fixed Gaussian mixture emissions. Six training-only forward-backward iterations refine its transition matrix. Only forward probabilities enter forecasts. The full state vector uses volatility, trend, drawdown, market return and sentiment volatility. Relative training volatility identifies quiet, moderate and volatile regimes.

Weights depend on validation errors for XGBoost, LSTM and TFT. For each origin, combine state probability similarity, exponential recency and a Gaussian kernel over context, including the TFT spread. Shrink weighted absolute errors toward the validation mean with four pseudo-observations. Softmax of negative six times the scaled errors produces a nonnegative simplex. Numerical and multimodal versions use different context. Static weights use pooled validation error. No test outcomes update the weighting model. This study uses one held-out validation block for weights. Expanding-window XGBoost provides a separate three-fold comparison.

The graph comparator computes same-market trailing correlations using 60 sessions and at least 30 shared observations. Positive edges and self-loops form a row-normalized adjacency matrix. Two graph convolutions operate on five lagged returns per node. Each fit targets a single stock. This standalone comparator does not establish supply-chain transmission.

### Explanations and calibration

TreeSHAP attributes the XGBoost forecast relative to its base value. Weighted model contributions explain the ensemble sum. Holdout permutation diagnostics measure changes in MAE and never feed training. The scenario tool perturbs selected inputs to the tree while holding other inputs constant.

Following [split conformal prediction](https://arxiv.org/abs/2107.07511), sort n absolute calibration residuals and take rank ceil(0.9 × (n+1)) for the symmetric radius per horizon. TFT quantiles remain separate. Withhold directional calls when the calibrated band contains zero. Overlap, drift and dependence can invalidate exchangeability.

### Evidence retrieval

The local index includes company text, 472 passages from [Apple’s 2022 annual filing](https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/0000320193-22-000108-index.html), eight Apple quarterly release excerpts and ten Federal Reserve paragraphs. Each query filters by date, company, document type and optional event. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) mean-pooled normalized vectors support FAISS cosine search. Ranking combines 65% semantic similarity and 35% normalized BM25 score, with a 0.30 cosine threshold. The fallback uses BM25 and character TF-IDF. Extractive output links to sources and treats document text as inert data. [Four development lookups](retrieval.csv) ranked their single target first. Recall@3, MRR and nDCG@3 were each 1.00. These hand-selected tests do not establish independent answer quality.

## Experimental design and measured results

Each company uses three lookbacks (20, 30 and 60 sessions) and three horizons. Split origins chronologically at 55%, 70% and 85% into fit, weighting, calibration and test. Remove five origins at each boundary. Different lookbacks change the eligible dates. All model comparisons within a setting share test origins. The 99 settings overlap. Treat them as sensitivity checks, not independent replications.

| Full model has lower MAE than | US out of 45 | India out of 54 |
|---|---:|---:|
| Zero-return persistence | 15 | 6 |
| Numerical adaptive ensemble | 35 | 29 |
| Static ensemble | 28 | 27 |
| TFT | 27 | 25 |

A paired circular block bootstrap uses 2,000 samples with ten-origin blocks. Against persistence, 95% intervals favored the full ensemble in seven US settings and none in India. They favored persistence in three US and 17 Indian settings. Other intervals included zero. These exploratory comparisons have no multiplicity correction. Mean 90% interval coverage across settings reached 87.6% for the US and 97.2% for India. Mean widths were 11.99 and 7.66 percentage points. Minimum US coverage was 55.3%. High coverage alone cannot establish useful precision.

**One-session return forecast with 20 sessions of history.** MAE is in percentage points. Company test dates are available in the evaluation CSV.

| Stock | Origins | Persistence | TFT | Full | Coverage |
|---|---:|---:|---:|---:|---:|
| A | 44 | 1.499 | 1.598 | 1.515 | 79.5% |
| AA | 123 | 2.300 | 2.411 | 2.335 | 87.8% |
| AAL | 146 | 1.520 | 1.819 | 1.599 | 93.2% |
| AAPL | 38 | 0.891 | 0.844 | 0.840 | 97.4% |
| AAP | 146 | 2.322 | 2.354 | 2.342 | 74.0% |
| RELIANCE | 134 | 0.745 | 0.769 | 0.769 | 97.8% |
| TCS | 134 | 0.815 | 0.902 | 0.912 | 93.3% |
| INFY | 134 | 1.002 | 1.025 | 1.001 | 97.0% |
| HDFCBANK | 134 | 0.586 | 0.594 | 0.585 | 98.5% |
| ICICIBANK | 134 | 0.620 | 0.683 | 0.674 | 97.0% |
| ITC | 134 | 0.585 | 0.646 | 0.608 | 98.5% |

**Ablations.** A–E add technical, sentiment, event and macro features to otherwise matched XGBoost models. C improved on B in 23 US and 27 Indian settings. Adding shocks to E reduced MAE in 24 US and six Indian settings. F–H compare ensembles. I tests graph convolution. A changed error when adding a feature group does not establish its causal effect. Sparse Indian text and the daily cap on US headlines limit interpretation.

## Further work

Use independently timestamped disclosures, official vintage data and additional held-out periods. Compare alternative retraining schedules, annotated event extraction and independently reviewed retrieval questions. The application is a historical teaching and research system. No forecast is a recommendation to trade.

## Supplementary models and temporal sensitivity

The [supplementary study](results/supplement.csv) adds ARIMA(1,1,0) with drift on log closes, a GRU and a graph-augmented GRU. ARIMA coefficients use conditional least squares on the fitting period. Each future increment is predicted recursively. The graph GRU concatenates five peer-return features computed from a row-normalized correlation graph, including self-loops. Training uses the same seed, number of epochs, targets and splits as the plain GRU. It improved on the plain GRU in 18 of 45 US and 23 of 54 Indian settings. These results provide little support for a broad graph advantage. This extension leaves the original three-model weights unchanged.

The explanation view reports session sensitivity for the TFT median as the sum of absolute gradient times standardized input over features. The sensitivity calculation verifies the restored model against its stored forecasts. It measures local model response, not causal importance.
