"""Community Cloud entry point for the public, artifact-free app."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from engine import demo, evaluate, read_prices

DOCS = Path(__file__).resolve().parents[1] / "docs"
SITE = "https://vishalydv3406-rgb.github.io/vishal-stock-market-analyzer/"
st.set_page_config(page_title="FinSight | Stock research", layout="wide")


def lab():
    # Inline only public assets from this commit so everything runs on this host.
    read = lambda path: (DOCS / path).read_text(encoding="utf-8")
    page = read("lab.html")
    logic = read("desk.mjs").split("\n", 1)[1]
    results = read("results.json")
    assert len(json.loads(results)) > 0
    logic = logic.replace("try{rows=await (await fetch('./results.json')).json()}catch{}",
                          "rows=" + results.replace("<", r"\u003c") + ";")
    logic = logic.replace('href="results.json"', 'target="_blank" href="' + SITE + 'results.json"')
    code = read("quant.mjs") + "\n" + logic
    page = page.replace('href="index.html"', 'target="_blank" href="' + SITE + '"')
    page = page.replace('<link rel="stylesheet" href="desk.css">', '<style>'+read("desk.css")+'</style>')
    page = page.replace('<script type="module" src="desk.mjs"></script>',
                        '<script type="module">'+code+'</script>')
    components.html(page, height=900, scrolling=True)


def experiment():
    st.title("Walk-forward experiments")
    st.caption("Train five chronological folds on one adjusted-close series. Historical research only.")
    upload = st.file_uploader("CSV with Date (YYYY-MM-DD) and 1–12 adjusted price columns · 400–10,000 rows", type="csv")
    if upload is None:
        p = demo()
        st.info("Synthetic demonstration • Import a price history to test a real series.")
    else:
        if upload.size > 3_000_000:
            st.error("Please use a CSV under 3 MB.")
            return
        try:
            prices = read_prices(upload)
        except (ValueError, TypeError, OverflowError):
            st.error("Check dates, row count and prices. Use ascending unique dates and positive numbers without gaps.")
            return
        p = prices[st.selectbox("Price series", prices.columns)]
    a, b = st.columns(2)
    h = a.selectbox("Forecast horizon in sessions", [1, 3, 5], index=2)
    cutoff = b.selectbox("Use data through", p.index[399:], index=len(p)-400,
                         format_func=lambda d: str(pd.Timestamp(d).date()))
    out, importance = evaluate(p.loc[:cutoff], h)
    errors = out[["Forest", "Ridge", "Zero"]].sub(out.Actual, axis=0)
    mae = errors.abs().mean()
    for col, key in zip(st.columns(3), mae.index):
        col.metric(key + " MAE", f"{mae[key]:.3f} pp")
    st.write(f"{len(out)} non-overlapping test returns · {mae.idxmin()} had the lowest observed mean absolute error.")
    st.line_chart(out[["Actual", "Forest", "Ridge", "Lower", "Upper"]], y_label="Return (%)")
    st.caption(f"Forest intervals target 90% coverage. Observed coverage {out.Covered.mean():.1%} · mean width {(out.Upper-out.Lower).mean():.2f} pp. Dependence and volatility changes can invalidate nominal coverage.")
    left, right = st.columns(2)
    left.subheader("Forest feature importance")
    left.bar_chart(importance, horizontal=True)
    left.caption("Average impurity reduction across folds. Correlated inputs may share importance. This is not causal attribution.")
    right.subheader("Model diagnostics")
    right.dataframe(pd.DataFrame({"MAE": mae, "RMSE": errors.pow(2).mean().pow(.5)}))
    right.write("MAE by volatility regime")
    right.dataframe(errors.abs().groupby(out.Regime).mean().assign(Count=out.groupby("Regime").size()))
    st.subheader("Error by test fold")
    st.bar_chart(errors.abs().groupby(out.Fold).mean(), stack=False)
    with st.expander("Method and leakage checks"):
        st.write("Each fold fits a 64-tree forest and standardized ridge on an expanding window. The next 15 disjoint outcomes calibrate the forest's absolute-error band. All labels mature before or at the first test origin. High volatility means trailing 10-session volatility above the training median. Zero predicts unchanged price. No trading costs or execution assumptions are modeled.")
        st.dataframe(out)
    st.download_button("Download predictions and audit dates", out.to_csv(), "walk-forward.csv", "text/csv")


mode = st.radio("Workspace", ["Research lab", "ML experiments", "NSE sentiment"], horizontal=True, label_visibility="collapsed")
if mode == "Research lab":
    lab()
elif mode == "NSE sentiment":
    from sentiment_view import show
    show()
else:
    st.caption("This workspace processes CSV data on the Streamlit server in memory. Use public price histories only.")
    experiment()
