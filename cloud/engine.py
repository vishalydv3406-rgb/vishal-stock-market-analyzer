"""Chronological forecast experiments. No network or server-side file writes."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def demo():
    rng = np.random.default_rng(73)
    sigma = np.repeat([.012, .03, .009, .017], 200)
    r = rng.normal(.0001, sigma)
    return pd.Series(100 * np.exp(r.cumsum()),
                     index=pd.bdate_range("2022-01-03", periods=len(r)), name="DEMO")


def read_prices(file):
    frame = pd.read_csv(file, nrows=10001)
    if not 400 <= len(frame) <= 10000 or not 2 <= len(frame.columns) <= 13:
        raise ValueError("Use 400–10,000 rows and 1–12 price columns.")
    if frame.columns[0].lower() != "date":
        raise ValueError("First column must be Date.")
    dates = pd.to_datetime(frame.iloc[:, 0], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Provide unique dates in ascending order.")
    prices = frame.iloc[:, 1:].astype(float).set_axis(dates)
    if not np.isfinite(prices).all().all() or not prices.ge(1e-8).all().all() or not prices.le(1e12).all().all():
        raise ValueError("Use finite positive closes without missing rows.")
    return prices


def features(price):
    ret = price.pct_change()
    return pd.DataFrame({
        "Last return": ret,
        "Momentum 5": price.pct_change(5),
        "Momentum 20": price.pct_change(20),
        "Volatility 10": ret.rolling(10).std(),
        "Volatility 40": ret.rolling(40).std(),
        "Trend gap": price / price.rolling(30).mean() - 1,
        "Drawdown 60": price / price.rolling(60).max() - 1,
    }).dropna()


def evaluate(price, horizon):
    x = features(price)
    y = (price.shift(-horizon) / price - 1).loc[x.index] * 100
    # Space test origins by the target horizon. All training labels must
    # mature by the first origin in each fold. Calibration is held apart.
    origins = np.arange(len(x)-1-horizon, len(x)//2-1, -horizon)[::-1][-160:]
    records, weights = [], []
    for fold, test in enumerate(np.array_split(origins, 5), 1):
        cal = test[0] - horizon * np.arange(15, 0, -1)
        stop = cal[0] - horizon + 1
        assert stop > 0 and stop-1+horizon <= cal[0] and cal[-1]+horizon <= test[0]
        forest = RandomForestRegressor(n_estimators=64, max_depth=6,
                                       min_samples_leaf=6, random_state=42, n_jobs=1)
        linear = make_pipeline(StandardScaler(), Ridge(alpha=10))
        for model in (forest, linear):
            model.fit(x.iloc[:stop], y.iloc[:stop])
        residuals = abs(y.iloc[cal].values - forest.predict(x.iloc[cal]))
        radius = np.sort(residuals)[int(np.ceil(.90*(len(cal)+1)))-1]
        threshold = x.iloc[:stop]["Volatility 10"].median()
        pred = forest.predict(x.iloc[test])
        records.append(pd.DataFrame({
            "Actual": y.iloc[test], "Forest": pred, "Ridge": linear.predict(x.iloc[test]),
            "Zero": 0., "Lower": pred-radius, "Upper": pred+radius,
            "Regime": np.where(x.iloc[test]["Volatility 10"] > threshold, "High", "Low"),
            "Fold": fold, "Train labels through": x.index[stop-1+horizon],
            "Outcome date": x.index[test+horizon],
        }, index=x.index[test]))
        weights.append(forest.feature_importances_)
    out = pd.concat(records)
    out.index.name = "Origin"
    out["Covered"] = out.Actual.between(out.Lower, out.Upper)
    importance = pd.Series(np.mean(weights, axis=0), index=x.columns, name="Importance")
    return out, importance.sort_values()
