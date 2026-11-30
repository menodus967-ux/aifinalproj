"""Inventory Agent: forecast tomorrow's demand, recommend a bake quantity, and backtest the idea.

No Streamlit in this file. All numbers here come from Python and scikit-learn, never from the LLM.

HOW IT WORKS (plain English)
 1. Forecast: a gradient-boosting model predicts units_sold for every location x food item from the
    weekday, weather, holiday, and recent sales (yesterday, same weekday last week, 7-day average).
 2. Recommend: bake = forecast + a safety buffer. The buffer is the textbook "newsvendor" rule:
    an unsold item loses its cost; a missed sale loses its margin (price - cost). So we bake to the
    quantile (price - cost) / price of the forecast error. Cheap, high-margin items get a bigger
    buffer (croissant ~74%), pricey-to-make items a smaller one (turkey sandwich ~64%).
 3. Plan style = how much of that buffer to use (STYLES): "Cut waste" (none), "Balanced" (half, the
    default), "Never run out" (full). More buffer means fewer sell-outs but more leftovers.
 4. Backtest: train only on days BEFORE the last 30, then replay those 30 days and compare the
    owner's real production with the recommended production, for every style.

!!! KNOWN LIMITATION: CENSORED DEMAND !!!
 units_sold can never exceed units_produced. When an item sells out, units_sold is only a FLOOR on
 the real demand: customers who arrived after the last item was gone are invisible. In this data about
 60% of food item-days sell out, so a model trained on units_sold alone learns "demand" that is too low.
 What the agent does about it (reduces the problem, does not remove it):
   - sold-out flags from yesterday / last week are model features;
   - USE_CENSORING_FIX: on sold-out days the target is replaced by the estimated real demand (the
     average of a normal curve above the floor), then the model is refit (2 rounds).
 The backtest cannot see hidden demand either, so it reports two views:
   ESTIMATED (headline): hidden demand is drawn from the same model, as a range of plausible values.
   WORST CASE: no hidden demand at all (units_sold is the true demand). Extra bake then counts as waste.
 FORECAST YARDSTICK: scoring the forecast against units_sold flatters "same weekday last week", because on
 sold-out days units_sold equals the owner's own bake, which already follows last week. Compare the two on
 days that did NOT sell out, and judge the plan by the backtest, not by the average miss.
 (When I checked this against the generator's true demand, the ESTIMATED view was within ~10% on waste
 dollars and ~1% on profit. Real shops do not have that answer key, so treat it as an estimate.)
"""
from __future__ import annotations

import time
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from agents.common import load_cache, log_action, save_cache

AGENT = "inventory"
SEED = 42
BACKTEST_DAYS = 30
WEATHERS = ["sunny", "hot", "rainy"]
USE_CENSORING_FIX = True
# How much of the newsvendor buffer each plan style uses (0 = bake to the forecast, 1 = full buffer).
STYLES = {"Cut waste": 0.0, "Balanced": 0.5, "Never run out": 1.0}
DEFAULT_STYLE = "Balanced"
DRAWS = 40                                              # plausible-demand values per sold-out day
EXTRA_HOLIDAYS = ["2026-12-25", "2027-01-01"]          # upcoming holidays that are not in the CSV yet
KEY = ["location", "item"]
ND = NormalDist()

FEATURES = ["dow", "is_weekend", "is_holiday", "rainy", "hot", "beach", "lag1", "lag7", "roll7", "max7",
            "so_lag1", "so_lag7", "so_rate7"] + [f"item_{i}" for i in
            ["croissant", "sourdough loaf", "blueberry muffin", "cinnamon roll", "bagel", "cookie", "turkey sandwich"]]


# ----------------------------------------------------------------------------- features
def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Food items only (latte is made to order, nothing to plan), sorted, with sold-out flag."""
    d = df[df["item"] != "latte"].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(KEY + ["date"]).reset_index(drop=True)
    d["sold_out"] = np.where(d.units_produced.isna(), np.nan, (d.units_sold >= d.units_produced).astype(float))
    return d


def _add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Lag features only look at PREVIOUS days (shift), so tomorrow's row never sees its own answer."""
    d = d.sort_values(KEY + ["date"]).copy()
    g = d.groupby(KEY)["units_sold"]
    d["lag1"], d["lag7"] = g.shift(1), g.shift(7)
    d["roll7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    d["max7"] = g.transform(lambda s: s.shift(1).rolling(7).max())
    s = d.groupby(KEY)["sold_out"]
    d["so_lag1"], d["so_lag7"] = s.shift(1), s.shift(7)
    d["so_rate7"] = s.transform(lambda x: x.shift(1).rolling(7).mean())
    d["dow"] = d.date.dt.dayofweek
    d["is_weekend"] = (d.dow >= 5).astype(int)
    d["rainy"] = (d.weather == "rainy").astype(int)
    d["hot"] = (d.weather == "hot").astype(int)
    d["beach"] = (d.location == "Beach").astype(int)
    for it in d["item"].unique():
        d[f"item_{it}"] = (d["item"] == it).astype(int)
    return d


def _holiday_set(df: pd.DataFrame) -> set:
    return set(pd.to_datetime(df.loc[df.is_holiday == 1, "date"])) | set(pd.to_datetime(EXTRA_HOLIDAYS))


# ----------------------------------------------------------------------------- model
def _truncated_mean(mu: float, sigma: float, floor: float) -> float:
    """Average of a normal(mu, sigma) given that it is AT LEAST `floor`. Used for sold-out days,
    where all we know is demand >= units_sold."""
    sigma = max(sigma, 1e-6)
    z = (floor - mu) / sigma
    tail = max(1 - ND.cdf(z), 1e-6)
    return mu + sigma * ND.pdf(z) / tail


def _new_model() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                                     subsample=0.8, random_state=SEED)


def fit(train: pd.DataFrame, fix_censoring: bool = USE_CENSORING_FIX) -> dict:
    """Train on rows that have all features. Returns {'model', 'sigma', 'n_rows'}.
    sigma[(location, item)] = typical forecast error, estimated from out-of-fold predictions
    (predictions for rows the model did not see, so the error is not flattered)."""
    t = train.dropna(subset=FEATURES + ["units_sold"]).copy()
    X, y = t[FEATURES], t.units_sold.astype(float)
    cv = KFold(5, shuffle=True, random_state=SEED)
    groups = [t.location, t["item"]]
    target = y.copy()
    for _ in range(2 if fix_censoring else 1):
        oof = pd.Series(cross_val_predict(_new_model(), X, target, cv=cv, n_jobs=-1), index=t.index)
        sigma = (target - oof).groupby(groups).std()
        if fix_censoring:                      # sold-out days: swap the capped number for estimated real demand
            cens = t.sold_out == 1
            row_sigma = sigma.reindex(pd.MultiIndex.from_arrays([t.location[cens], t["item"][cens]])).values
            target = y.copy()
            target[cens] = [_truncated_mean(m, sg, f) for m, sg, f in zip(oof[cens], row_sigma, y[cens])]
    model = _new_model().fit(X, target)
    return {"model": model, "sigma": {k: float(v) for k, v in sigma.items()}, "n_rows": int(len(t))}


def buffer_z(price: float, cost: float) -> float:
    """Newsvendor z-score: bake to the (price - cost) / price quantile of the forecast error."""
    return ND.inv_cdf((price - cost) / price)


def recommend_qty(forecast: float, sigma: float, price: float, cost: float, strength: float = 1.0) -> int:
    """forecast + (style strength x newsvendor buffer), rounded to whole units."""
    return int(max(0, round(forecast + strength * buffer_z(price, cost) * sigma)))


def expected_leftover_and_stockout(rec: float, forecast: float, sigma: float) -> tuple[float, float]:
    """If tomorrow's demand ~ Normal(forecast, sigma): expected unsold units and chance of running out."""
    z = (rec - forecast) / max(sigma, 1e-6)
    leftover = sigma * (z * ND.cdf(z) + ND.pdf(z))
    return max(leftover, 0.0), 1 - ND.cdf(z)


# ----------------------------------------------------------------------------- tomorrow's plan
def plan_for(history: pd.DataFrame, bundle: dict, target_date, weather: str, holidays: set) -> pd.DataFrame:
    """Bake plan for one future day: one row per location x food item, with a column per plan style."""
    h = _prepare(history)
    target_date = pd.Timestamp(target_date)
    last = h[h.date == h.date.max()].set_index(KEY)
    fut = last[["unit_price", "unit_cost"]].reset_index()
    fut["date"], fut["weather"] = target_date, weather
    fut["is_holiday"] = int(target_date in holidays)
    fut["units_sold"] = np.nan                       # unknown: this is what we predict
    fut["units_produced"] = np.nan
    fut["sold_out"] = np.nan
    both = _add_features(pd.concat([h, fut], ignore_index=True))
    row = both[both.date == target_date].copy()
    row["forecast"] = bundle["model"].predict(row[FEATURES])
    row["sigma"] = [bundle["sigma"][(l, i)] for l, i in zip(row.location, row["item"])]
    for style, k in STYLES.items():
        row[f"rec_{style}"] = [recommend_qty(f, sg, p, c, k) for f, sg, p, c in
                               zip(row.forecast, row.sigma, row.unit_price, row.unit_cost)]
        lo = [expected_leftover_and_stockout(r, f, sg) for r, f, sg in zip(row[f"rec_{style}"], row.forecast, row.sigma)]
        row[f"leftover_{style}"], row[f"stockout_{style}"] = [x[0] for x in lo], [x[1] for x in lo]
    # Reference: what the owner actually baked on the same weekday last week.
    ref = h[h.date == target_date - pd.Timedelta(days=7)].set_index(KEY).units_produced
    row["owner_last_week"] = [int(ref[(l, i)]) if (l, i) in ref.index else None
                              for l, i in zip(row.location, row["item"])]
    cols = ["location", "item", "forecast", "sigma", "owner_last_week", "unit_price", "unit_cost"]
    cols += [c for st in STYLES for c in (f"rec_{st}", f"leftover_{st}", f"stockout_{st}")]
    return row[cols].reset_index(drop=True)


# ----------------------------------------------------------------------------- backtest
def _demand_draws(test: pd.DataFrame, mu: np.ndarray, sigma: np.ndarray, hidden: bool) -> np.ndarray:
    """rows x DRAWS array of plausible real demand for each replayed item-day.
    Not sold out -> demand is known exactly (= units_sold). Sold out -> demand is somewhere ABOVE units_sold:
    DRAWS evenly spaced points of a normal curve (mean mu, spread sigma) cut off below units_sold.
    hidden=False is the WORST CASE: no hidden demand, demand = units_sold."""
    sold = test.units_sold.values.astype(float)
    D = np.repeat(sold[:, None], DRAWS, axis=1)
    if hidden:
        u = (np.arange(DRAWS) + 0.5) / DRAWS
        for r in np.where((test.sold_out == 1).values)[0]:
            below = min(ND.cdf((sold[r] - mu[r]) / max(sigma[r], 1e-6)), 0.999)   # probability mass under the floor
            D[r] = mu[r] + sigma[r] * np.array([ND.inv_cdf(below + x * (1 - below)) for x in u])
            D[r] = np.maximum(D[r], sold[r])
    return D


def _score(test: pd.DataFrame, rec: np.ndarray, D: np.ndarray) -> pd.DataFrame:
    """Per item-day results for the owner's real bake and for a recommended bake, given demand draws D."""
    o = test.units_produced.values.astype(float)[:, None]
    r = np.asarray(rec, dtype=float)[:, None]
    price, cost = test.unit_price.values, test.unit_cost.values
    sold_o, sold_r = np.minimum(o, D), np.minimum(r, D)
    out = test[["date", "location", "item", "weather"]].copy()
    out["owner_made"], out["rec_made"] = o[:, 0], r[:, 0]
    out["owner_waste_u"], out["rec_waste_u"] = (o - sold_o).mean(1), (r - sold_r).mean(1)
    out["owner_waste_c"], out["rec_waste_c"] = out.owner_waste_u * cost, out.rec_waste_u * cost
    out["owner_sellout"], out["rec_sellout"] = (D >= o).mean(1), (D >= r).mean(1)
    out["owner_lost_u"], out["rec_lost_u"] = (D - sold_o).mean(1), (D - sold_r).mean(1)
    out["owner_profit"] = sold_o.mean(1) * price - o[:, 0] * cost
    out["rec_profit"] = sold_r.mean(1) * price - r[:, 0] * cost
    return out


def _summarize(g: pd.DataFrame) -> dict:
    n = len(g)
    d = {"item_days": int(n),
         "owner_made": int(g.owner_made.sum()), "rec_made": int(g.rec_made.sum()),
         "owner_waste_units": round(g.owner_waste_u.sum(), 1), "rec_waste_units": round(g.rec_waste_u.sum(), 1),
         "owner_waste_pct": round(100 * g.owner_waste_u.sum() / g.owner_made.sum(), 1),
         "rec_waste_pct": round(100 * g.rec_waste_u.sum() / g.rec_made.sum(), 1),
         "owner_waste_cost": round(g.owner_waste_c.sum(), 2), "rec_waste_cost": round(g.rec_waste_c.sum(), 2),
         "owner_sellout_days": round(g.owner_sellout.sum(), 1), "rec_sellout_days": round(g.rec_sellout.sum(), 1),
         "owner_sellout_pct": round(100 * g.owner_sellout.mean(), 1), "rec_sellout_pct": round(100 * g.rec_sellout.mean(), 1),
         "owner_lost_units": round(g.owner_lost_u.sum(), 1), "rec_lost_units": round(g.rec_lost_u.sum(), 1),
         "owner_profit": round(g.owner_profit.sum(), 2), "rec_profit": round(g.rec_profit.sum(), 2)}
    d["waste_cost_saved"] = round(d["owner_waste_cost"] - d["rec_waste_cost"], 2)
    d["profit_change"] = round(d["rec_profit"] - d["owner_profit"], 2)
    return d


def backtest(df: pd.DataFrame, days: int = BACKTEST_DAYS) -> dict:
    """Train before the last `days` days, replay those days, compare owner vs each plan style.
    Scenarios: weather known (perfect forecast) or unknown (plan assumes a sunny day), and the two
    hidden-demand views described at the top of this file. Everything is cut-off safe: the model
    never sees the replay days, and lag features only look at earlier days."""
    d = _add_features(_prepare(df))
    start = d.date.max() - pd.Timedelta(days=days - 1)
    train, test = d[d.date < start], d[d.date >= start].dropna(subset=FEATURES).reset_index(drop=True)
    bundle = fit(train)
    sigma = np.array([bundle["sigma"][(l, i)] for l, i in zip(test.location, test["item"])])
    f_true = bundle["model"].predict(test[FEATURES])              # best guess of demand (uses real weather)
    X_blind = test[FEATURES].copy(); X_blind["rainy"], X_blind["hot"] = 0, 0
    f_blind = bundle["model"].predict(X_blind)                    # plan made without a weather forecast
    views = {"estimated": _demand_draws(test, f_true, sigma, True), "worst_case": _demand_draws(test, f_true, sigma, False)}

    result = {"window": [test.date.min().strftime("%Y-%m-%d"), test.date.max().strftime("%Y-%m-%d")],
              "days": int(test.date.nunique()), "train_rows": bundle["n_rows"], "styles": {}}
    for style, k in STYLES.items():
        block = {}
        for wname, f_plan in (("weather_known", f_true), ("no_weather", f_blind)):
            rec = [recommend_qty(f, sg, p, c, k) for f, sg, p, c in zip(f_plan, sigma, test.unit_price, test.unit_cost)]
            for vname, D in views.items():
                sc = _score(test, rec, D)
                key = f"{wname}/{vname}"
                block[key] = {"overall": _summarize(sc)}
                if wname == "weather_known" and vname == "estimated":      # detail tables for the headline case
                    block[key].update({
                        "by_item": [{"item": a, **_summarize(g)} for a, g in sc.groupby("item")],
                        "by_location": [{"location": a, **_summarize(g)} for a, g in sc.groupby("location")],
                        "by_weather": [{"weather": a, **_summarize(g)} for a, g in sc.groupby("weather")],
                        "daily": [{"date": a.strftime("%Y-%m-%d"), "owner": round(g.owner_waste_c.sum(), 2),
                                   "rec": round(g.rec_waste_c.sum(), 2)} for a, g in sc.groupby("date")]})
        result["styles"][style] = block
    # forecast accuracy against what was OBSERVED (units_sold). Sold-out days are excluded from the clean number.
    un = test.sold_out == 0
    naive = (test.units_sold - test.lag7).abs()
    err = (test.units_sold - f_true).abs()
    result["accuracy"] = {"model_mae": round(float(err.mean()), 2), "same_day_last_week_mae": round(float(naive.mean()), 2),
                          "model_mae_unsold_days": round(float(err[un].mean()), 2),
                          "same_day_last_week_mae_unsold_days": round(float(naive[un].mean()), 2),
                          "share_sold_out_days": round(float(test.sold_out.mean()), 3)}
    return result


# ----------------------------------------------------------------------------- run everything
def run(sales: pd.DataFrame, save: bool = True) -> dict:
    """Train on all data, build tomorrow's plan for each weather, run both backtests, cache the result."""
    t0 = time.time()
    d = _add_features(_prepare(sales))
    bundle = fit(d)
    last_day = d.date.max()
    tomorrow = last_day + pd.Timedelta(days=1)
    holidays = _holiday_set(sales)
    plans = {w: plan_for(sales, bundle, tomorrow, w, holidays) for w in WEATHERS}
    cens = d.dropna(subset=["sold_out"])
    result = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "data_through": last_day.strftime("%Y-%m-%d"),
        "forecast_date": tomorrow.strftime("%Y-%m-%d"),
        "forecast_day_name": tomorrow.strftime("%A"),
        "is_holiday": bool(tomorrow in holidays),
        "model": {"name": "GradientBoostingRegressor", "n_estimators": 200, "max_depth": 3,
                  "learning_rate": 0.05, "censoring_fix": USE_CENSORING_FIX,
                  "trained_on_rows": bundle["n_rows"], "features": FEATURES},
        "censoring": {"share_item_days_sold_out": round(float(cens.sold_out.mean()), 3),
                      "share_last_30_days": round(float(cens[cens.date > last_day - pd.Timedelta(days=BACKTEST_DAYS)].sold_out.mean()), 3)},
        "plans": {w: p.round(2).to_dict("records") for w, p in plans.items()},
        "styles": list(STYLES), "default_style": DEFAULT_STYLE, "style_strength": STYLES,
        "backtest": backtest(sales),
    }
    secs = time.time() - t0
    result["seconds"] = round(secs, 1)
    if save:
        save_cache(AGENT, result)
        o = result["backtest"]["styles"][DEFAULT_STYLE]["weather_known/estimated"]["overall"]
        log_action("Inventory Agent", f"{len(sales)} sales rows through {result['data_through']}",
                   f"bake plan for {result['forecast_date']} (3 weather cases x 3 styles); {DEFAULT_STYLE} backtest "
                   f"waste ${o['owner_waste_cost']:,.0f} -> ${o['rec_waste_cost']:,.0f}",
                   "PLAN_READY", "Python forecast + newsvendor buffer; LLM not used", secs)
    return result


if __name__ == "__main__":                        # python -m agents.inventory
    from tidecrew.data import load_sales
    r = run(load_sales())
    print(f"Inventory Agent finished in {r['seconds']}s -> cache/inventory.json")
    for st in r["styles"]:
        for view in ("weather_known/estimated", "weather_known/worst_case", "no_weather/estimated"):
            o = r["backtest"]["styles"][st][view]["overall"]
            print(f"{st:14s} {view:26s} waste$ {o['owner_waste_cost']:6.0f}->{o['rec_waste_cost']:6.0f} "
                  f"made {o['owner_made']}->{o['rec_made']} sell-out {o['owner_sellout_pct']}%->{o['rec_sellout_pct']}% "
                  f"profit {o['profit_change']:+,.0f}")
