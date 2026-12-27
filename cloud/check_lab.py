"""Run with python cloud/check_lab.py from the repository root."""
from io import StringIO
from streamlit.testing.v1 import AppTest
from engine import demo, evaluate, read_prices

p = demo().iloc[:400]
assert read_prices(StringIO(p.to_csv(index_label="Date"))).shape == (400, 1)
for h in (1, 3, 5):
    out, importance = evaluate(p, h)
    assert out["Outcome date"].max() == p.index[-1]
    assert (out["Train labels through"] < out.index).all()
    assert out.notna().all().all()
    assert (out.Lower <= out.Upper).all()
    changed = p.copy()
    changed.iloc[-1] *= 2
    rerun, _ = evaluate(changed, h)
    assert out[["Forest", "Ridge", "Lower", "Upper"]].equals(rerun[["Forest", "Ridge", "Lower", "Upper"]])
app = AppTest.from_file("cloud/streamlit_app.py", default_timeout=30).run()
assert not app.exception
src = app.get("iframe")[0].proto.srcdoc
assert "rows=[{" in src and "fetch('./results.json')" not in src
app.radio[0].set_value("ML experiments").run()
assert not app.exception and len(app.metric) == 3
print("All cutoffs, horizons and both Streamlit workspaces passed.")
