# Vishal Stock Market Analyzer

[Launch FinSight on Streamlit](https://vishal-finsight.streamlit.app/) · [NSE data and methods](nse_study/README.md) · [Reproduction run](https://github.com/vishalydv3406-rgb/vishal-stock-market-analyzer/actions/runs/52224369060)

## NSE sentiment study

Select **NSE sentiment** to replay historical forecasts for TCS, Infosys, Reliance Industries, ICICI Bank, HDFC Bank and ITC. FinBERT scored 12,862 unique headlines. After excluding stories with no subsequent eligible cutoff, 12,854 unique headlines yielded 14,346 issuer matches. Only 303 matches have clock times. The remaining stories enter on the next observed trading date.

The matched comparison covers 392 held-out targets per issuer from 2 September 2024 to 30 March 2026. All three LSTM variants use the same initialization, windows and training schedule over three seeds each. The table averages return MAE equally over six companies. Smaller values are better.

| Method | MAE in percentage points |
|---|---:|
| Unchanged close | 0.92188 |
| LSTM with market inputs | 0.93748 |
| LSTM with market inputs and news count | 0.93680 |
| LSTM with market inputs, count and tone | 0.93878 |
| Random forest | 0.94705 |

The full LSTM improved on the market-only model for TCS and HDFC Bank. Both paired 95% intervals cross zero. Against the count-only control, adding tone reduced error only for ITC. The unchanged-close baseline beat the full LSTM for every issuer. This experiment does not establish a consistent improvement from sentiment. Count, tone and timing coverage vary by company.

Recompute the table with `python nse_study/report.py` and check the Streamlit views with `python cloud/check_nse.py`. See [test predictions](cloud/nse) for each origin, target, error inputs and model outputs.

## Original historical study

[Open the interactive results](https://vishalydv3406-rgb.github.io/vishal-stock-market-analyzer/) · [Read the research study](REPORT.md)

This historical dashboard covers five US stocks and six NSE stocks. The hosted explorer compares 21 methods across 99 settings. The local application adds 16 interactive views including forecast replay, cited retrieval, model sensitivity, graph analysis and drift monitoring. The [study report](REPORT.md) explains the six contributions and negative findings. See the [evaluation matrix](results/summary.csv), [bootstrap results](results/comparisons.csv) and [retrieval checks](retrieval.csv).

The repository excludes source text, full price histories, learned weights and private screenshots. The NSE experiment includes observed test closes for comparison. The online results explorer works without those assets.

## Run the prepared workspace

Open this directory in VS Code and select .venv/Scripts/python.exe. In the integrated PowerShell terminal run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open http://127.0.0.1:8502 if the browser does not open. A separate launch.ps1 uses port 8501. The local demo uses cached historical forecasts. It requires neither a trading account nor an API key.

## Rebuild on a clean machine

Use 64-bit Python 3.14. Source access and internet are required for model and source downloads. Check current model and data terms before downloading. Keep a copy of the local study before refreshing because provider history may change.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r research.txt
.\.venv\Scripts\python download.py
.\.venv\Scripts\python sources.py
.\.venv\Scripts\python expand.py
.\.venv\Scripts\python embedding_download.py
.\.venv\Scripts\python documents.py
.\.venv\Scripts\python annual.py
.\.venv\Scripts\python indexer.py
.\.venv\Scripts\python study.py --resume
.\.venv\Scripts\python supplement.py
.\.venv\Scripts\python summarize.py
.\.venv\Scripts\python public_demo.py
.\.venv\Scripts\python language.py
.\.venv\Scripts\python evaluate_rag.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Run `python study.py --resume` to finish interrupted training. Stop the local server before replacing artifacts. Run `python public_demo.py` to regenerate the derived results after summarization. If a provider rejects a request, respect its terms. The indexed documents are optional. Research runs require the price and text snapshots. The optional smoke.py requires Playwright and Edge, and tests the running port 8502. The main tests also cover the app without a browser. The direct dependency files target Python 3.14. The optional `requirements.lock` resolves transitive packages for Windows. Other platforms should use `research.txt`. See the [model and dataset cards](CARDS.md) and [implementation audit](PLAN.md).

## Local deployment

The CPU frontend replays return estimates from Parquet and reads JSON, NPY and CSV files. The full installation loads a pinned SafeTensors MiniLM model for query encoding and local XGBoost JSON for scenarios. The lightweight Docker build uses lexical retrieval and excludes live scenario inference. The training job accepts the legacy FinBERT checkpoint only after a pinned SHA-256 check and uses a restricted pickle reader. The .pt and XGBoost files are training outputs. The dashboard replays precomputed predictions only.

For Docker, build with `docker build -t vishal-analyzer .` and use the following from PowerShell after training.

```powershell
docker run --rm -p 127.0.0.1:8510:8501 -v "${PWD}/data:/app/data:ro" -v "${PWD}/artifacts:/app/artifacts:ro" vishal-analyzer
```

The Docker daemon was unavailable during local testing. The public site uses GitHub Pages from main/docs and displays only derived statistics. Streamlit Community Cloud would require a private, permitted source for the research cache. A clean checkout shows setup guidance until rebuilt. Do not publish raw news, downloaded model weights, identifying student details or licensed outputs without permission.

## Faculty demonstration

1. Select Agilent, 20 sessions and five days. Show the wide return interval and the direction abstention. Move the date back and note that realized returns disappear near the origin.
2. Open Explainable AI. Sum the three weighted contributions. Compare the static forecast difference with the component-specific TreeSHAP bars.
3. Open Sentiment intelligence. Find a large bar and read the dated headline. Check for multiple headlines on that session.
4. Ask the Research assistant about the Q3 earnings conference call. Follow the Nasdaq citation. Search for an unrelated term to show abstention.
5. Switch to India and select Infosys. Inspect Model comparison. Compare persistence, static, numerical and multimodal forecasts at each horizon. Discuss coverage alongside interval width.

## Viva questions

**Why use a five-session gap?** The longest label requires five later closes. The gap keeps all fitted labels strictly earlier than the next stage.

**What does a negative TreeSHAP value mean?** The tree attribution pushes the prediction below its reference value, conditional on the tree model. It cannot establish causation.

**Why can 90% calibration miss?** Market observations overlap and the error distribution can change. A past empirical quantile need not remain accurate.

**Does retrieval establish that a headline is true?** It identifies the source of the excerpt. Readers must verify the underlying claim separately.

**Did regime adaptation win?** Results varied. The adaptive model beat persistence in 15 of 45 US settings and 6 of 54 Indian settings. There is no general superiority claim.

## FinSight research lab

[Open the browser lab](https://vishalydv3406-rgb.github.io/vishal-stock-market-analyzer/lab.html) or run `python -m http.server 8000 --directory docs` and visit http://localhost:8000/lab.html. Run `node --test lab.test.mjs` with Node 22+. The Vercel configuration serves docs at the repository root URL with the lab as landing page. The original results explorer remains at /index.html.

* Compare 21 methods, inspect paired intervals and screen issuers using the published aggregate results. Coverage refers to the adaptive model's nominal 90% interval.
* Import 100–10,000 aligned, ascending rows of adjusted prices in one currency as simple unquoted CSV with Date,TICKER1,TICKER2 headers. The starter data are deterministic synthetic examples. All analysis uses only rows through the selected cutoff.
* Compare standardized nearest-neighbor patterns with ridge regression and persistence over five chronological tests. Ridge uses 30 coordinate descent sweeps and a penalty of 0.15 times training count. Overlapping training targets are dependent. Five test outcomes do not establish out-of-sample reliability.
* Explore daily rebalanced portfolios, inverse volatility, concentration, correlations, stress shocks, tail losses and seeded bootstrap scenarios. Sampling assumes independent sessions. Fees, taxes and liquidity constraints are excluded.
* Compare TXT or Markdown reports and transcripts using BM25, keyword flags, frequency-based extractive highlights and passage references. Exact wording comparison can flag paraphrases. Passage matches do not verify a claim. No LLM, remote processing or API key is involved.
* Export a plain text snapshot of the active analysis. Files are held in tab memory. Exported briefs may contain private excerpts. Reload to discard imports.

The lab is independent of the Python training pipeline. The sample is not market data. These experimental outputs are for education only.

## Streamlit Community Cloud

Use branch `main`, entry point `cloud/streamlit_app.py` and Python 3.12. Locally install `pip install -r cloud/requirements.txt` in a separate environment, run `python cloud/check_lab.py`, then `streamlit run cloud/streamlit_app.py`. No keys or private artifacts are required. Keep the original app.py for offline research with trained weights.

The Research lab runs its calculations in the browser. The ML experiments workspace processes uploaded public prices in server memory and fits fresh models. The default experiment uses synthetic prices. Switching workspaces resets the embedded browser lab. Export results before switching. The reported uncertainty bands are empirical diagnostics with no guarantee of future coverage.
