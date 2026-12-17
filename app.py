import json
import time
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")

st.set_page_config(page_title="FMCG Input Cost Index & Revenue Defense", page_icon="📊", layout="wide")

with open("model.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

TICKERS = CONFIG["tickers"]
WEIGHTS = CONFIG["weights"]
HORIZON = int(CONFIG["horizon"])
BACKTEST_ORIGINS = int(CONFIG["backtest_origins"])
TRIGGER_PCT = float(CONFIG["trigger_pct"])
MATERIAL_COST_SHARE = float(CONFIG["material_cost_share"])
INDEX_COVERAGE = float(CONFIG["index_coverage"])
MODELS = [
    "Naive (last value)",
    "4-Week Moving Avg",
    "Holt (damped trend)",
    "Holt-Winters (damped + add. seasonal)",
    "Holt-Winters (mult. seasonal)",
    "ARIMA(1,1,1)",
]

PLAYBOOK = {
    "SQUEEZE": {
        "status": "MARGIN SQUEEZE ALERT (COST SPIKE)",
        "consumer": "Pause deep price-offs; move to extra grammage or bundle-led value.",
        "trade": "Tighten distributor schemes; shift push to high-margin SKUs.",
        "pricing": "Prepare a calibrated price increase or grammage reduction on low-elasticity packs.",
        "procurement": "Lock forward contracts and review USD exposure for the next buying cycle.",
    },
    "RELIEF": {
        "status": "COST RELIEF OPPORTUNITY",
        "consumer": "Reinvest part of the margin gain in consumer price-offs to defend share.",
        "trade": "Launch regional trade schemes and fill-up incentives before competitors react.",
        "pricing": "Hold list prices; use reversible promotions rather than permanent price cuts.",
        "procurement": "Build buffer inventory of key inputs at lower prices where practical.",
    },
    "STABLE": {
        "status": "STABLE INPUT COSTS",
        "consumer": "Run the planned promo calendar.",
        "trade": "Maintain current trade schemes; review weekly.",
        "pricing": "No change.",
        "procurement": "Normal buying; monitor crude, wheat and USD/INR weekly.",
    },
}

def load_weekly(symbol, period="5y", retries=3):
    last_error = None
    for _ in range(retries):
        try:
            hist = yf.Ticker(symbol).history(period=period, interval="1wk", auto_adjust=False)
            if not hist.empty and "Close" in hist:
                series = hist["Close"].copy()
                series.index = pd.to_datetime(series.index).tz_localize(None)
                return series.resample("W-FRI").last().rename(symbol)
        except Exception as exc:
            last_error = exc
        time.sleep(1)
    raise RuntimeError(f"Could not download {symbol}. {last_error or 'No data returned.'}")

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data():
    pieces = {}
    for name, ticker in TICKERS.items():
        pieces[name] = load_weekly(ticker)
    raw = pd.concat(pieces, axis=1)
    gaps_filled = int(raw.isna().sum().sum())
    df = raw.ffill().dropna().copy()
    if len(df) < 110:
        raise ValueError("At least 110 weekly observations are needed for the seasonal forecasting models.")
    df["Crude_INR"] = df["Crude_USD"] * df["USD_INR"]
    df["Wheat_INR"] = df["Wheat_USD"] * df["USD_INR"]
    df["Crude_Index"] = 100 * df["Crude_INR"] / df["Crude_INR"].iloc[0]
    df["Wheat_Index"] = 100 * df["Wheat_INR"] / df["Wheat_INR"].iloc[0]
    df["FX_Index"] = 100 * df["USD_INR"] / df["USD_INR"].iloc[0]
    df["Cost_Index"] = WEIGHTS["Crude"] * df["Crude_Index"] + WEIGHTS["Wheat"] * df["Wheat_Index"]
    return df, gaps_filled

def fit_forecast(name, y, horizon):
    if name == "Naive (last value)":
        return np.repeat(float(y.iloc[-1]), horizon)
    if name == "4-Week Moving Avg":
        return np.repeat(float(y.iloc[-4:].mean()), horizon)
    if name == "Holt (damped trend)":
        return np.asarray(ExponentialSmoothing(y, trend="add", damped_trend=True).fit(optimized=True).forecast(horizon))
    if name == "Holt-Winters (damped + add. seasonal)":
        return np.asarray(ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                               seasonal_periods=52).fit(optimized=True).forecast(horizon))
    if name == "Holt-Winters (mult. seasonal)":
        safe_y = y.clip(lower=0.01)
        return np.asarray(ExponentialSmoothing(safe_y, trend="add", damped_trend=True, seasonal="mul",
                                               seasonal_periods=52).fit(optimized=True).forecast(horizon))
    if name == "ARIMA(1,1,1)":
        return np.asarray(SARIMAX(y, order=(1, 1, 1), enforce_stationarity=False,
                                  enforce_invertibility=False).fit(disp=False).forecast(horizon))
    raise ValueError(name)

def signal(change_pct):
    return "SQUEEZE" if change_pct > TRIGGER_PCT else "RELIEF" if change_pct < -TRIGGER_PCT else "STABLE"

def run_analysis(df):
    ts = df["Cost_Index"].asfreq("W-FRI").ffill()
    cur = float(ts.iloc[-1])
    change = lambda weeks: (cur / float(ts.iloc[-1-weeks]) - 1) * 100
    pctile = float((ts <= cur).mean() * 100)
    z52 = float((cur - ts.iloc[-52:].mean()) / ts.iloc[-52:].std())
    vol12 = float(ts.pct_change().iloc[-12:].std() * np.sqrt(52) * 100)
    p25, p75 = float(ts.quantile(.25)), float(ts.quantile(.75))
    regime = "HIGH-COST REGIME (top quartile)" if cur >= p75 else (
        "LOW-COST REGIME (bottom quartile)" if cur <= p25 else "NORMAL REGIME")

    # Attribute the last 12-week move to USD commodity prices and the rupee.
    t0, t1 = df.iloc[-13], df.iloc[-1]
    fx_ratio = float(t1["USD_INR"] / t0["USD_INR"])
    attribution = {}
    fx_points = 0.0
    for component in ("Crude", "Wheat"):
        weight = WEIGHTS[component]
        index_start = float(t0[f"{component}_Index"])
        usd_ratio = float(t1[f"{component}_USD"] / t0[f"{component}_USD"])
        attribution[f"{component} price (USD)"] = weight * index_start * (usd_ratio - 1)
        fx_points += weight * index_start * usd_ratio * (fx_ratio - 1)
    attribution["USD/INR (rupee)"] = fx_points
    attr_df = pd.DataFrame({"Index points": attribution})
    total_move = float(attr_df["Index points"].sum())
    attr_df["Share of move (%)"] = attr_df["Index points"] / total_move * 100 if abs(total_move) > 1e-9 else np.nan
    main_driver = attr_df["Index points"].abs().idxmax()

    origins = [len(ts) - HORIZON - k for k in range(BACKTEST_ORIGINS)][::-1]
    rows = []
    for origin in origins:
        train = ts.iloc[:origin]
        actual = ts.iloc[origin:origin + HORIZON].values
        if len(actual) != HORIZON:
            continue
        last = float(train.iloc[-1])
        actual_change = (float(np.mean(actual)) / last - 1) * 100
        for model_name in MODELS:
            try:
                pred = fit_forecast(model_name, train, HORIZON)
                pred_change = (float(np.mean(pred)) / last - 1) * 100
                for h in range(HORIZON):
                    rows.append({
                        "Model": model_name, "origin": ts.index[origin-1], "h": h+1,
                        "pred": float(pred[h]), "actual": float(actual[h]),
                        "err": float(pred[h] - actual[h]),
                        "pred_chg": pred_change, "act_chg": actual_change
                    })
            except Exception:
                continue
    bt = pd.DataFrame(rows)
    if bt.empty or bt["Model"].nunique() == 0:
        raise RuntimeError("The forecasting backtest could not fit any models. Try refreshing market data.")
    def summarise(group):
        one = group[group["h"] == 1]
        direction_hit = (np.sign(one["pred_chg"]) == np.sign(one["act_chg"])).mean()
        return pd.Series({
            "MAE": group["err"].abs().mean(),
            "RMSE": np.sqrt((group["err"] ** 2).mean()),
            "MAPE": (group["err"].abs() / group["actual"].replace(0, np.nan)).mean() * 100,
            "Direction hit %": np.nan if one.empty else direction_hit * 100,
            "Signal hit %": (one["pred_chg"].map(signal) == one["act_chg"].map(signal)).mean() * 100 if not one.empty else np.nan
        })
    leaderboard = bt.groupby("Model").apply(summarise).sort_values("MAPE")
    naive_mae = leaderboard.loc["Naive (last value)", "MAE"] if "Naive (last value)" in leaderboard.index else np.nan
    leaderboard["Skill vs Naive (%)"] = (1 - leaderboard["MAE"] / naive_mae) * 100 if naive_mae and np.isfinite(naive_mae) else np.nan
    best_model = leaderboard.index[0]
    rmse_by_h = bt[bt["Model"] == best_model].groupby("h")["err"].apply(lambda x: np.sqrt(np.mean(x**2))).reindex(range(1, HORIZON+1)).bfill().ffill()

    forecast_values = fit_forecast(best_model, ts, HORIZON)
    forecast_dates = pd.date_range(ts.index[-1] + pd.Timedelta(weeks=1), periods=HORIZON, freq="W-FRI")
    future = pd.Series(forecast_values, index=forecast_dates)
    bands = 1.96 * rmse_by_h.values
    low, high = future.values - bands, future.values + bands
    forecast_avg = float(future.mean())
    forward_change = (forecast_avg / cur - 1) * 100
    realised_change = (cur / float(ts.iloc[-12:].mean()) - 1) * 100

    selected = bt[(bt["Model"] == best_model) & (bt["h"] == 1)]
    error_sd = max(float(np.std(selected["pred_chg"] - selected["act_chg"], ddof=1)) if len(selected) > 1 else 0.5, 0.5)
    p_squeeze = float(1 - norm.cdf(TRIGGER_PCT, forward_change, error_sd))
    p_relief = float(norm.cdf(-TRIGGER_PCT, forward_change, error_sd))
    p_stable = float(max(0, 1 - p_squeeze - p_relief))
    probabilities = {"SQUEEZE": p_squeeze, "STABLE": p_stable, "RELIEF": p_relief}
    state = signal(forward_change)
    confidence = "HIGH" if probabilities[state] >= .70 else "MEDIUM" if probabilities[state] >= .55 else "LOW"
    action = PLAYBOOK[state]

    sensitivity = MATERIAL_COST_SHARE * INDEX_COVERAGE
    gm_bps_forward = -sensitivity * forward_change * 100
    gm_bps_realised = -sensitivity * realised_change * 100
    crore_per_100cr = -sensitivity * forward_change

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_as_of": str(ts.index[-1].date()),
        "domain": "Indian FMCG — Margin & Trade-Promo Defense",
        "index_composition": f"{WEIGHTS['Crude']:.0%} Crude + {WEIGHTS['Wheat']:.0%} Wheat, INR-adjusted",
        "signal": state, "trigger_status": action["status"], "confidence": confidence,
        "signal_probabilities": {k.lower(): round(v, 3) for k, v in probabilities.items()},
        "current_index": round(cur, 2), "index_percentile_5y": round(pctile, 1), "regime": regime,
        "forecast_4w_avg": round(forecast_avg, 2), "forward_change_pct": round(forward_change, 2),
        "realised_change_pct": round(realised_change, 2), "main_driver_12w": main_driver,
        "driver_attribution_12w_pts": {k: round(float(v), 2) for k, v in attribution.items()},
        "spot": {"crude_usd": round(float(t1["Crude_USD"]), 2),
                 "wheat_usd_cents": round(float(t1["Wheat_USD"]), 2), "usd_inr": round(float(t1["USD_INR"]), 2)},
        "gross_margin_impact_bps": round(gm_bps_forward, 0),
        "gp_impact_cr_per_100cr_sales": round(crore_per_100cr, 2),
        "margin_assumptions": {"material_cost_share": MATERIAL_COST_SHARE, "index_coverage": INDEX_COVERAGE},
        "playbook": {k: v for k, v in action.items() if k != "status"},
        "model": {"name": best_model, "backtest_mape_pct": round(float(leaderboard.loc[best_model, "MAPE"]), 2),
                  "backtest_mae_pts": round(float(leaderboard.loc[best_model, "MAE"]), 2),
                  "signal_hit_pct": round(float(leaderboard.loc[best_model, "Signal hit %"]), 1),
                  "skill_vs_naive_pct": round(float(leaderboard.loc[best_model, "Skill vs Naive (%)"]), 1)
                  if pd.notna(leaderboard.loc[best_model, "Skill vs Naive (%)"]) else None},
        "weekly_forecast": [{"week": str(d.date()), "index": round(float(v), 2),
                             "low_95": round(float(l), 2), "high_95": round(float(h), 2)}
                            for d, v, l, h in zip(forecast_dates, future.values, low, high)]
    }
    return {
        "ts": ts, "df": df, "cur": cur, "change4": change(4), "change12": change(12),
        "pctile": pctile, "z52": z52, "vol12": vol12, "regime": regime, "p25": p25, "p75": p75,
        "attr_df": attr_df, "main_driver": main_driver, "bt": bt, "leaderboard": leaderboard,
        "best_model": best_model, "future": future, "low": low, "high": high,
        "forecast_avg": forecast_avg, "forward_change": forward_change, "realised_change": realised_change,
        "probabilities": probabilities, "state": state, "confidence": confidence, "action": action,
        "gm_bps_forward": gm_bps_forward, "gm_bps_realised": gm_bps_realised,
        "crore_per_100cr": crore_per_100cr, "payload": payload, "gaps_filled": int(df.isna().sum().sum())
    }

st.title("FMCG Input Cost Index (INR)")
st.subheader("4-Week Forecast & AI Revenue Defense Agent")
st.caption("FMCG Sales • Trade Marketing • Revenue Growth Management (RGM)")
st.markdown(
    "Monitor crude oil, wheat and USD/INR input-cost movements, forecast the next four weeks, "
    "translate the signal into indicative gross-margin impact, and send an action brief to Make.com."
)

with st.sidebar:
    st.header("Model assumptions")
    st.write(f"Crude weight: **{WEIGHTS['Crude']:.0%}**")
    st.write(f"Wheat weight: **{WEIGHTS['Wheat']:.0%}**")
    st.write(f"Forecast horizon: **{HORIZON} weeks**")
    st.write(f"Backtest origins: **{BACKTEST_ORIGINS}**")
    st.write(f"Signal trigger: **±{TRIGGER_PCT:.1f}%**")
    st.write(f"Material cost share: **{MATERIAL_COST_SHARE:.0%}**")
    st.write(f"Index coverage: **{INDEX_COVERAGE:.0%}**")
    if st.button("Refresh market data"):
        fetch_market_data.clear()
        st.rerun()

try:
    with st.spinner("Downloading weekly market data and running the six-model walk-forward backtest..."):
        market_df, gaps = fetch_market_data()
        result = run_analysis(market_df)
except Exception as exc:
    st.error(f"Analysis could not be completed: {exc}")
    st.info("Check your internet connection and Yahoo Finance data availability, then use Refresh market data.")
    st.stop()

st.caption(f"Data: {result['ts'].index.min().date()} to {result['ts'].index.max().date()} • "
           f"{len(result['ts'])} weekly observations • {gaps} missing cells forward-filled")

a, b, c, d = st.columns(4)
a.metric("Current cost index", f"{result['cur']:.2f}", f"{result['change4']:+.1f}% (4 weeks)")
b.metric("12-week movement", f"{result['change12']:+.1f}%")
c.metric("5-year percentile", f"{result['pctile']:.0f}/100")
d.metric("Annualised volatility", f"{result['vol12']:.1f}%")

st.markdown(f"**Current regime:** {result['regime']}  |  **Main 12-week driver:** {result['main_driver']}")
st.subheader("Input cost index and underlying drivers")
tab1, tab2, tab3 = st.tabs(["Cost index", "Cost drivers", "Driver attribution"])
with tab1:
    st.line_chart(result["ts"].rename("FMCG Input Cost Index"))
with tab2:
    st.line_chart(result["df"][["Crude_Index", "Wheat_Index", "FX_Index"]])
with tab3:
    st.dataframe(result["attr_df"].round(2), use_container_width=True)

st.subheader("Exploratory analysis")
eda_left, eda_right = st.columns(2)
with eda_left:
    yearly_average = result["ts"].groupby(result["ts"].index.year).mean()
    st.markdown("**Average input-cost pressure by year**")
    st.bar_chart(yearly_average.rename("Annual average index"))
with eda_right:
    st.markdown("**Input cost index vs Britannia benchmark**")
    benchmark = result["df"][["Cost_Index", "Britannia_INR"]].dropna()
    st.line_chart(benchmark)

returns = result["df"][["Cost_Index", "Crude_Index", "Wheat_Index", "USD_INR", "Britannia_INR"]].pct_change(4).dropna()
corr = returns.corr()["Cost_Index"].drop("Cost_Index").rename("Correlation with 4-week Cost Index change")
st.markdown("**Four-week return correlations**")
st.dataframe(corr.to_frame().round(3), use_container_width=True)

with st.expander("View 52-week time-series decomposition"):
    try:
        decomposition = seasonal_decompose(result["ts"], model="additive", period=52)
        components = pd.DataFrame({
            "Observed": decomposition.observed,
            "Trend": decomposition.trend,
            "Seasonal": decomposition.seasonal,
            "Residual": decomposition.resid
        })
        st.line_chart(components)
        st.caption("The seasonal component is indicative: the five-year history contains only about five annual cycles.")
    except Exception as exc:
        st.warning(f"Decomposition could not be calculated: {exc}")

st.subheader("Forecast model comparison")
st.dataframe(result["leaderboard"].round(2), use_container_width=True)
st.success(f"Selected model: {result['best_model']} • Backtest MAPE: {result['leaderboard'].loc[result['best_model'], 'MAPE']:.2f}%")

st.subheader("Next four-week forecast")
forecast_df = pd.DataFrame({
    "Week ending": result["future"].index.strftime("%d-%b-%Y"),
    "Forecast": result["future"].values,
    "95% lower band": result["low"],
    "95% upper band": result["high"],
})
st.dataframe(forecast_df.round(2), use_container_width=True)
chart_df = pd.DataFrame({"Actual": result["ts"].tail(52)})
chart_df = chart_df.reindex(chart_df.index.union(result["future"].index))
chart_df.loc[result["future"].index, "Forecast"] = result["future"].values
st.line_chart(chart_df)

st.subheader("Revenue and gross-margin implications")
left, right = st.columns(2)
left.metric("Forecast 4-week average", f"{result['forecast_avg']:.2f}", f"{result['forward_change']:+.2f}% vs today")
right.metric("Indicative gross-margin impact", f"{result['gm_bps_forward']:+.0f} bps",
             f"₹{result['crore_per_100cr']:+.2f} Cr per ₹100 Cr sales")
st.caption(f"Already-realised 12-week movement implies an illustrative {result['gm_bps_realised']:+.0f} bps impact. "
           "These are sensitivity estimates, not company-reported results.")

st.subheader(f"RGM action playbook — {result['action']['status']}")
st.write(f"**Signal:** {result['state']}  |  **Confidence:** {result['confidence']}")
st.write("**Signal probabilities**")
st.bar_chart(pd.Series({k: v * 100 for k, v in result["probabilities"].items()}, name="Probability (%)"))
for label in ("consumer", "trade", "pricing", "procurement"):
    st.markdown(f"**{label.capitalize()}:** {result['action'][label]}")

st.subheader("Make.com AI Revenue Defense Agent")
st.write("Send the latest forecast, signal, margin sensitivity and RGM playbook to your Make.com custom webhook.")
webhook_url = st.secrets.get("MAKE_WEBHOOK_URL", "")
if not webhook_url:
    st.warning("Make.com webhook is not configured. Add MAKE_WEBHOOK_URL under Streamlit app Secrets.")
else:
    st.caption("Webhook configured. It will only be called when you click the button.")
if st.button("Send decision to Make.com", type="primary", disabled=not bool(webhook_url)):
    try:
        response = requests.post(webhook_url, json=result["payload"], timeout=25)
        if response.ok:
            st.success(f"Payload sent to Make.com successfully (HTTP {response.status_code}).")
        else:
            st.error(f"Make.com returned HTTP {response.status_code}: {response.text[:500]}")
    except requests.RequestException as exc:
        st.error(f"Webhook request failed: {exc}")

st.download_button(
    "Download Make.com payload (JSON)",
    data=json.dumps(result["payload"], indent=2, ensure_ascii=False),
    file_name="agent_payload.json",
    mime="application/json",
)
st.download_button(
    "Download weekly cost-index data (CSV)",
    data=result["df"].to_csv().encode("utf-8"),
    file_name="fmcg_cost_index_weekly.csv",
    mime="text/csv",
)
st.caption("Note: Material-cost share and index coverage are illustrative assumptions from the project. "
           "Validate them with company-specific finance/procurement data before making commercial decisions.")
