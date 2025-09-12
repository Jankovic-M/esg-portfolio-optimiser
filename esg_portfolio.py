#!/usr/bin/env python3
import os, sys, json, time, argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Optional deps
try:
    import yfinance as yf
except Exception as e:
    raise RuntimeError("yfinance is required.") from e

try:
    import cvxpy as cp
except Exception:
    cp = None

try:
    from pypfopt import EfficientFrontier, objective_functions
except Exception:
    EfficientFrontier = None
    objective_functions = None

LDN = ZoneInfo("Europe/London")
now = lambda: datetime.now(LDN).strftime("%Y-%m-%d %H:%M:%S %Z")

BASE = Path("/content/esg-portfolio-optimiser")
RESULTS = BASE / "results"
PLOTS = BASE / "plots"
for d in (BASE, RESULTS, PLOTS):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = RESULTS / "data_issues.log"
def log_issue(tag, issue, action):
    with open(LOG_PATH, "a") as f:
        f.write(f"{datetime.now(LDN).strftime('%Y-%m-%d %H:%M')} | {tag} | {issue} | {action}\n")

# ---------- Universe ----------
FALLBACK = [
 "AZN.L","SHEL.L","HSBA.L","REL.L","RIO.L","GSK.L","BATS.L","BP.L","GLEN.L","DGE.L","ULVR.L","LSEG.L","LLOY.L","BARC.L",
 "AAL.L","NG.L","SSE.L","CNA.L","IMB.L","BA.L","PRU.L","AV.L","STAN.L","AHT.L","WPP.L","ABF.L","ADM.L","BNZL.L","SVT.L",
 "HLMA.L","HL.L","AUTO.L","FERG.L","UU.L","TSCO.L","SBRY.L","BT-A.L","RR.L","IAG.L","PSON.L","SGE.L","SMT.L","FRES.L","ANTO.L",
 "SMIN.L","SGRO.L","STJ.L","MNG.L","NXT.L","CPG.L","CRDA.L","LGEN.L","HLN.L","PHNX.L","RS1.L","TW.L","WOSG.L","JD.L","PSN.L",
 "BDEV.L","ITV.L","RTO.L","SPX.L","ENT.L","SMDS.L","BLND.L","LAND.L","HIK.L","KGF.L","VOD.L","ABF.L","IMB.L","RKT.L","IHG.L"
]
def get_universe():
    uni_csv = RESULTS / "universe.csv"
    if uni_csv.exists():
        u = pd.read_csv(uni_csv).iloc[:,0].astype(str).tolist()
        u = [t if t.endswith(".L") else (t + ".L") for t in u]
        u = sorted({t for t in u if isinstance(t, str) and t.endswith(".L")})
        if len(u) >= 30:
            print(f"[{now()}] Universe loaded from results/universe.csv ({len(u)} tickers).")
            return u
    print(f"[{now()}] Using static fallback universe ({len(FALLBACK)}).")
    pd.Series(sorted(set(FALLBACK)), name="ticker").to_csv(uni_csv, index=False)
    return sorted(set(FALLBACK))

# ---------- Prices ----------
def _extract_adj_close(df, syms):
    if df is None or len(df)==0:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        top = df.columns.get_level_values(0)
        if "Adj Close" in set(top):
            out = df["Adj Close"].copy()
        elif "Close" in set(top):
            out = df["Close"].copy()
        else:
            return pd.DataFrame()
    else:
        cols = [c.lower() for c in map(str, df.columns)]
        if "adj close" in cols:
            out = df[df.columns[cols.index("adj close")]].to_frame()
        elif "close" in cols:
            out = df[df.columns[cols.index("close")]].to_frame()
        else:
            return pd.DataFrame()
        if len(syms)==1:
            out.columns = [syms[0]]
    return out

def download_prices(tickers, start, end, batch=10, sleep_s=1.0):
    print(f"[{now()}] Downloading prices {start}→{end} in batches of {batch}…")
    frames = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i+batch]
        try:
            raw = yf.download(chunk, start=start, end=end, auto_adjust=False, progress=False, actions=False, threads=True)
            adj = _extract_adj_close(raw, chunk)
            if adj is not None and not adj.empty:
                if adj.shape[1]==1 and len(chunk)==1 and adj.columns[0] != chunk[0]:
                    adj.columns = [chunk[0]]
                frames.append(adj)
            else:
                for t in chunk:
                    try:
                        s = yf.Ticker(t).history(start=start, end=end, auto_adjust=False)["Close"].to_frame(t)
                        frames.append(s)
                    except Exception as e2:
                        log_issue(t, "PRICE_DOWNLOAD_FAIL", type(e2).__name__)
        except Exception as e:
            for t in chunk:
                log_issue(t, "DOWNLOAD_FAIL", type(e).__name__)
        time.sleep(sleep_s)
    if not frames:
        raise RuntimeError("No price data downloaded.")
    prices = pd.concat(frames, axis=1).sort_index()
    miss = prices.isna().mean()
    drop = miss[miss > 0.10].index.tolist()
    if drop:
        log_issue("CLEAN", "DROP_GT10PCT_MISSING", ",".join(drop[:30]))
        prices = prices.drop(columns=drop, errors="ignore")
    before = int(prices.isna().sum().sum())
    prices = prices.ffill(limit=5).bfill(limit=5)
    after  = int(prices.isna().sum().sum())
    if after>0:
        cols = prices.columns[prices.isna().any()].tolist()
        for c in cols: log_issue(c, "REMAINING_NAN", "DROPPED")
        prices = prices.drop(columns=cols, errors="ignore")
    out = RESULTS / "prices.csv"
    prices.to_csv(out)
    print(f"[{now()}] Cleaned prices: {prices.shape}  (filled {before-after} NaNs)  saved → {out}")
    return prices, drop

# ---------- ESG ----------
def _flatten_sustainability(sus_df):
    if sus_df is None or (hasattr(sus_df, "empty") and sus_df.empty):
        return np.nan
    try:
        df = sus_df.copy()
        if isinstance(df, pd.DataFrame):
            if df.shape[1]==1:
                s = df.iloc[:,0]
            else:
                num_cols = df.select_dtypes(include=[np.number]).columns
                s = df[num_cols[0]] if len(num_cols) else df.iloc[:,0]
            lower = [str(i).strip().lower() for i in s.index]
            if "totalesg" in lower:
                return float(pd.to_numeric(s.iloc[lower.index("totalesg")], errors="coerce"))
            vals = pd.to_numeric(s, errors="coerce").dropna().values
            return float(np.nanmean(vals)) if len(vals) else np.nan
        if isinstance(sus_df, pd.Series):
            s = pd.to_numeric(sus_df, errors="coerce")
            lower = [str(i).strip().lower() for i in s.index]
            if "totalesg" in lower:
                return float(s.iloc[lower.index("totalesg")])
            vals = s.dropna().values
            return float(np.nanmean(vals)) if len(vals) else np.nan
    except Exception:
        return np.nan
    return np.nan

def compute_esg(tickers):
    print(f"[{now()}] Computing ESG proxy…")
    esg = {}; pe_vals = {}
    for t in tickers:
        score = np.nan; pe = np.nan
        try:
            tk = yf.Ticker(t)
            try:
                sus = tk.sustainability
                score = _flatten_sustainability(sus)
            except Exception:
                pass
            try:
                fi = getattr(tk, "fast_info", None)
                if fi is not None:
                    pe = getattr(fi, "trailing_pe", np.nan)
                    if isinstance(fi, dict):
                        pe = fi.get("trailing_pe", pe)
            except Exception:
                pass
        except Exception:
            pass
        esg[t] = float(score) if (score is not None and np.isfinite(score)) else np.nan
        pe_vals[t] = float(pe) if (pe is not None and np.isfinite(pe)) else np.nan
        time.sleep(0.05)
    s = pd.Series(esg).reindex(tickers)
    pe = pd.Series(pe_vals).reindex(tickers)

    sus_avail = s.dropna()
    if len(sus_avail) >= 2 and sus_avail.max() > sus_avail.min():
        sus_scaled = 100.0 * (sus_avail - sus_avail.min()) / (sus_avail.max() - sus_avail.min())
    elif len(sus_avail) == 1:
        sus_scaled = pd.Series({sus_avail.index[0]: 100.0})
    else:
        sus_scaled = pd.Series(dtype=float)

    valid_pe = pe[(pe > 0) & np.isfinite(pe)]
    pe_med = float(valid_pe.median()) if not valid_pe.empty else 1.0
    pe_imp = pe.copy()
    pe_imp[~np.isfinite(pe_imp) | (pe_imp <= 0)] = pe_med
    inv = 1.0 / pe_imp
    inv = inv / inv.max() if inv.max() > 0 else inv

    esg_final = pd.Series(index=tickers, dtype=float)
    esg_final.loc[sus_scaled.index] = sus_scaled.values
    esg_final[~esg_final.index.isin(sus_scaled.index)] = (100.0 * inv)[~esg_final.index.isin(sus_scaled.index)]
    esg_final = esg_final.astype(float).round(2)

    pd.DataFrame({"ticker": tickers, "esg_score": esg_final.values}).to_csv(RESULTS/"esg_scores.csv", index=False)
    print(f"[{now()}] ESG saved → {RESULTS/'esg_scores.csv'}  |  median={np.nanmedian(esg_final):.2f}")
    return esg_final

# ---------- Estimates ----------
def monthly_returns(prices):
    mpx = prices.resample("ME").last()
    rets = mpx.pct_change().dropna(how="all")
    rets.to_csv(RESULTS/"monthly_returns.csv")
    return rets

def estimates_from_window(win_rets):
    mu = win_rets.mean(axis=0) * 12.0
    S = win_rets.cov() * 12.0
    S = 0.5*(S+S.T)
    np.fill_diagonal(S.values, np.diag(S) + 1e-6)
    return mu, S

# ---------- Sector map ----------
def build_sector_map(tickers):
    m = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).get_info()
        except Exception:
            info = getattr(yf.Ticker(t), "info", {}) or {}
        sec = info.get("sector")
        if isinstance(sec, str) and sec.strip():
            m[t] = sec.strip()
    return m

# ---------- Optimisers ----------
def optimise_pypfopt(mu, S, esg, per_cap, esg_floor):
    if EfficientFrontier is None:
        raise RuntimeError("PyPortfolioOpt not available.")
    ef = EfficientFrontier(mu, S, weight_bounds=(0.0, per_cap))
    ef.add_objective(objective_functions.L2_reg, gamma=1e-3)
    ef.add_constraint(lambda w: w @ esg.values >= esg_floor)
    ef.max_sharpe()
    w = pd.Series(ef.clean_weights(), dtype=float).reindex(mu.index).fillna(0.0)
    w = w.clip(lower=0.0); w = w / w.sum()
    return w

def _tiered_caps_from_esg(esg_series):
    ranks = esg_series.rank(pct=True, method="first")
    caps = np.where(ranks >= 0.75, 0.065,
            np.where(ranks >= 0.50, 0.055,
            np.where(ranks >= 0.25, 0.045, 0.03)))
    return pd.Series(caps, index=esg_series.index)

def optimise_cvxpy(mu, S, esg, sector_map, *,
                   locks=None, ranges=None, tier_caps=None, sector_cap=0.22,
                   lambda_risk=7.5, lambda_esg=0.015, eta_entropy=0.006,
                   prev_w=None, lambda_track=0.0):
    if cp is None:
        raise RuntimeError("cvxpy not available.")
    names = mu.index.tolist(); n = len(names)
    idx = {t:i for i,t in enumerate(names)}

    esg_arr = esg.values.astype(float)
    esg_floor = float(np.nanmedian(esg_arr))
    z = esg_arr - np.nanmean(esg_arr)
    std = np.nanstd(esg_arr)
    z = z / (std if std > 1e-12 else 1.0)

    if tier_caps is not None:
        ub = tier_caps.reindex(mu.index).fillna(0.05).values.astype(float)
    else:
        ub = (np.ones(n)*0.05)

    w = cp.Variable(n)
    cons = [w >= 0, cp.sum(w) == 1, w @ esg_arr >= esg_floor]
    for i in range(n):
        cons.append(w[i] <= float(ub[i]))

    for t,v in (locks or {}).items():
        if t in idx: cons.append(w[idx[t]] == float(v))
    for t,(lo,hi) in (ranges or {}).items():
        if t in idx:
            cons.append(w[idx[t]] >= float(lo))
            cons.append(w[idx[t]] <= float(hi))

    if sector_map:
        groups = {}
        for t,sec in sector_map.items():
            if t in idx: groups.setdefault(sec, []).append(idx[t])
        if len(groups) >= 2:
            for inds in groups.values():
                cons.append(cp.sum(w[inds]) <= sector_cap)

    S_ = S.values.astype(float)
    obj = mu.values @ w - lambda_risk * cp.quad_form(w, S_)
    if lambda_esg:  obj += lambda_esg * (w @ z)
    if eta_entropy: obj += eta_entropy * cp.sum(cp.log(w + 1e-6))
    if (prev_w is not None) and lambda_track>0:
        prev = np.array(prev_w, dtype=float).reshape(-1)
        prev = np.clip(prev, 0, None)
        prev = prev/prev.sum() if prev.sum()>0 else prev
        if len(prev)==n:
            obj -= lambda_track * cp.norm1(w - prev)

    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.ECOS, max_iters=4000, abstol=1e-8, reltol=1e-8, feastol=1e-8, verbose=False)
        if prob.status not in ("optimal","optimal_inaccurate"):
            prob.solve(solver=cp.SCS, max_iters=100000, eps=1e-5, verbose=False)
    except Exception:
        prob.solve(solver=cp.SCS, max_iters=100000, eps=1e-5, verbose=False)
    if prob.status not in ("optimal","optimal_inaccurate") or w.value is None:
        raise RuntimeError(f"Optimiser infeasible: {prob.status}")

    wv = np.array(w.value).reshape(-1)
    wv = np.clip(wv,0,None)
    wv = wv/wv.sum() if wv.sum()>0 else wv
    return pd.Series(wv, index=names)

# ---------- Backtest ----------
def backtest(solver, prices, esg_series, start_dt, end_dt, lookback_m,
             per_cap, sector_cap, cost_bps, locks, ranges, lambda_to, lambda_track):
    mpx = prices.resample("ME").last()
    rets_m = mpx.pct_change().dropna()
    months = mpx.index.to_period("M").to_timestamp("M")
    months = months[(months >= pd.Timestamp(start_dt)) & (months <= pd.Timestamp(end_dt))]
    results = []
    w_prev = None
    sector_map = build_sector_map(prices.columns.tolist()) if solver=="cvxpy" else {}

    for i in range(lookback_m, len(months)-1):
        end_w = months[i]
        start_w = months[i - lookback_m]
        if end_w < pd.Timestamp(start_dt) or end_w >= pd.Timestamp(end_dt):
            continue
        win = rets_m.loc[(rets_m.index>start_w) & (rets_m.index<=end_w)]
        if win.shape[0] < 6:
            continue
        mu, S = estimates_from_window(win)
        mu = mu.reindex(prices.columns).dropna()
        S  = S.reindex(index=prices.columns, columns=prices.columns).fillna(0.0)
        esg_win = esg_series.reindex(mu.index)

        if solver.lower() == "pypfopt":
            w = optimise_pypfopt(mu, S, esg_win, per_cap, float(np.nanmedian(esg_win.values)))
        else:
            tier_caps = _tiered_caps_from_esg(esg_win)
            w = optimise_cvxpy(mu, S, esg_win, sector_map,
                               locks=locks, ranges=ranges, tier_caps=tier_caps,
                               sector_cap=sector_cap, lambda_risk=7.5, lambda_esg=0.015,
                               eta_entropy=0.006, prev_w=(w_prev.values if w_prev is not None else None),
                               lambda_track=lambda_track)

        next_m = months[i+1]
        r_next = rets_m.loc[rets_m.index==next_m, w.index].squeeze()
        port_ret = float(np.nansum(w.values * r_next.values))
        turnover = float(np.sum(np.abs((w.values - (w_prev.values if w_prev is not None else 0)))))
        cost = (cost_bps/10000.0) * turnover
        results.append({"date": next_m, "port_ret": port_ret - cost, "turnover": turnover,
                        "weights_json": json.dumps({k: float(v) for k,v in w[w>1e-9].items()})})
        w_prev = w
        if (len(results) % 3)==0:
            print(f"[{now()}] Processed up to {next_m.date()} | holdings={int((w>1e-9).sum())} | turnover={turnover:.3f}")

    df = pd.DataFrame(results)
    df.to_csv(RESULTS/"esg_results.csv", index=False)
    return df

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="ESG-Enhanced FTSE100 Optimiser (advanced cvxpy)")
    p.add_argument("--solver", choices=["cvxpy","pypfopt"], default="cvxpy")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2025-08-31")
    p.add_argument("--lookback_months", type=int, default=12)
    p.add_argument("--per_stock_cap_default", type=float, default=0.05)
    p.add_argument("--sector_cap", type=float, default=0.22)
    p.add_argument("--lambda_track", type=float, default=0.005)
    p.add_argument("--cost_bps", type=float, default=10.0)
    p.add_argument("--lock_json", type=str, default=None)
    p.add_argument("--range_json", type=str, default=None)
    p.add_argument("--quick_smoke_test", action="store_true")
    args = p.parse_args()

    if args.quick_smoke_test:
        args.start = "2023-01-01"
        args.end   = "2024-06-30"
        print(f"[{now()}] Quick smoke: {args.start}→{args.end}, solver={args.solver}")

    uni = get_universe()
    print(f"[{now()}] Universe size: {len(uni)}")
    prices, _ = download_prices(uni, args.start, args.end)
    esg = compute_esg(prices.columns.tolist())
    _ = monthly_returns(prices)

    locks  = json.loads(args.lock_json) if args.lock_json else {}
    ranges = json.loads(args.range_json) if args.range_json else {}

    df = backtest(args.solver, prices, esg, args.start, args.end, args.lookback_months,
                  args.per_stock_cap_default, args.sector_cap, args.cost_bps,
                  locks, ranges, lambda_to=0.0, lambda_track=args.lambda_track)
    print(f"[{now()}] Saved backtest to {RESULTS/'esg_results.csv'} | rows={len(df)}")

if __name__ == "__main__":
    main()
