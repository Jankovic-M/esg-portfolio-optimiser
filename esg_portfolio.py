
#!/usr/bin/env python3
import os, sys, json, time, argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Optional deps; fail gracefully where possible
try:
    import yfinance as yf
except Exception as e:
    raise RuntimeError("yfinance is required.") from e

try:
    import cvxpy as cp
except Exception:
    cp = None

try:
    from pypfopt import EfficientFrontier, objective_functions, risk_models
except Exception:
    EfficientFrontier = None
    objective_functions = None
    risk_models = None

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

# ---------- Helpers ----------
def clean_to_yahoo(symbol: str) -> str:
    """Normalise LSE EPIC/ticker to Yahoo .L
    - Replace interior dots with dashes (BT.A -> BT-A)
    - Remove trailing dot (BP. -> BP)
    - Ensure single .L suffix
    """
    if not isinstance(symbol, str):
        return None
    s = symbol.strip().upper()
    if s.endswith(".L"):
        s = s[:-2]
    if s.endswith("."):
        s = s[:-1]
    s = s.replace(" ", "")
    s = s.replace(".", "-")
    if not s:
        return None
    return s + ".L"

# Conservative FTSE-like fallback (from notebook Step 1)
FALLBACK_TICKERS = sorted(set([
    "AZN.L","SHEL.L","HSBA.L","REL.L","RIO.L","GSK.L","BATS.L","BP.L","GLEN.L","DGE.L","ULVR.L","RKT.L","LSEG.L",
    "LLOY.L","BARC.L","AAL.L","NG.L","SSE.L","CNA.L","IMB.L","BA.L","PRU.L","AV.L","STAN.L","AHT.L","WPP.L","ABF.L",
    "ADM.L","BNZL.L","SVT.L","HLMA.L","HL.L","AUTO.L","FERG.L","UU.L","TSCO.L","SBRY.L","BT-A.L","RR.L","IAG.L",
    "EZJ.L","JET.L","FLTR.L","PSON.L","SGE.L","SMT.L","III.L","WTB.L","SMDS.L","SKG.L","STJ.L","LAND.L","BLND.L",
    "TW.L","BDEV.L","PSN.L","LGEN.L","MNG.L","PHNX.L","NXT.L","JD.L","BME.L","BKG.L","BRBY.L","SMIN.L","SPX.L",
    "WEIR.L","HIK.L","INF.L","EXPN.L","ICP.L","DCC.L","ANTO.L","KGF.L","SGRO.L","ABDN.L","HWDN.L","MRO.L","ITV.L",
    "ITRK.L","IHG.L","CCH.L","HBR.L","OCDO.L","CRDA.L","RS1.L","MNDI.L","HLN.L","ENT.L","SN.L","RTO.L","HSX.L",
    "FRES.L","WOSG.L","BT.L"
]))

# ---------- Universe ----------
def get_universe():
    uni_csv = RESULTS / "universe.csv"
    if uni_csv.exists():
        u = pd.read_csv(uni_csv).iloc[:,0].astype(str).tolist()
        u = [clean_to_yahoo(t) for t in u]
        u = sorted(set([t for t in u if isinstance(t, str) and t.endswith(".L")]))
        if len(u) >= 30:
            print(f"[{now()}] Universe loaded from results/universe.csv ({len(u)} tickers).")
            return u
    # Try Wikipedia scrape, fallback to static
    try:
        import requests
        print(f"[{now()}] Scraping FTSE 100 from Wikipedia…")
        url = "https://en.wikipedia.org/wiki/FTSE_100_Index"
        resp = requests.get(url, timeout=20, headers={"User-Agent":"Mozilla/5.0"})
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        tickers = []
        for df in tables:
            cols = [c for c in df.columns if "EPIC" in str(c) or "Ticker" in str(c) or "Symbol" in str(c)]
            if cols:
                col = cols[0]
                tickers += df[col].astype(str).tolist()
        tickers = [clean_to_yahoo(t) for t in tickers]
        tickers = sorted(set([t for t in tickers if t]))
        if len(tickers) >= 30:
            pd.DataFrame({"ticker":tickers}).to_csv(uni_csv, index=False)
            print(f"[{now()}] Scrape ok: {len(tickers)} tickers.")
            return tickers
        else:
            raise RuntimeError("Scrape returned <30 tickers")
    except Exception as e:
        print(f"[{now()}] Scrape failed, using fallback. ({e})")
        u = sorted(set([t for t in FALLBACK_TICKERS if t.endswith(".L")]))
        pd.DataFrame({"ticker":u}).to_csv(uni_csv, index=False)
        return u

# ---------- Prices ----------
def _extract_adj_close(df, batch_syms):
    if df is None or len(df)==0:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        top = df.columns.get_level_values(0)
        if "Adj Close" in set(top):
            out = df["Adj Close"].copy()
        elif "Close" in set(top):
            out = df["Close"].copy()
            for t in batch_syms:
                log_issue(t, "NO_ADJ_CLOSE", "USED_CLOSE")
        else:
            return pd.DataFrame()
    else:
        cols = [str(c).lower() for c in df.columns]
        if "adj close" in cols:
            out = df[df.columns[cols.index("adj close")]].to_frame()
        elif "close" in cols:
            out = df[df.columns[cols.index("close")]].to_frame()
            for t in batch_syms:
                log_issue(t, "NO_ADJ_CLOSE", "USED_CLOSE")
        else:
            return pd.DataFrame()
        if len(batch_syms)==1:
            out.columns = [batch_syms[0]]
    return out

def download_prices(tickers, start, end, batch=10, sleep_s=1.0):
    print(f"[{now()}] Downloading prices {start}→{end} in batches of {batch}…")
    frames = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i+batch]
        try:
            df = yf.download(chunk, start=start, end=end, auto_adjust=False, progress=False, actions=False, threads=True)
            adj = _extract_adj_close(df, chunk)
            if adj is None or adj.empty:
                for t in chunk:
                    try:
                        s = yf.Ticker(t).history(start=start, end=end, auto_adjust=False)["Close"]
                        frames.append(s.to_frame(t))
                        log_issue(t, "SINGLE_DOWNLOAD_USED_CLOSE", "FALLBACK")
                    except Exception as e2:
                        log_issue(t, "PRICE_DOWNLOAD_FAIL", str(e2))
            else:
                if adj.shape[1]==1 and len(chunk)==1 and adj.columns[0] not in chunk:
                    adj.columns = [chunk[0]]
                frames.append(adj)
        except Exception as e:
            for t in chunk:
                try:
                    s = yf.Ticker(t).history(start=start, end=end, auto_adjust=False)["Close"]
                    frames.append(s.to_frame(t))
                    log_issue(t, "BATCH_FAIL_USED_CLOSE", type(e).__name__)
                except Exception as e2:
                    log_issue(t, "PRICE_DOWNLOAD_FAIL", str(e2))
        time.sleep(sleep_s)
    if not frames:
        raise RuntimeError("No price data downloaded.")
    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.loc[:, ~pd.Index(prices.columns).duplicated()]
    prices.index = pd.to_datetime(prices.index)
    prices = prices[(prices.index >= pd.to_datetime(start)) & (prices.index <= pd.to_datetime(end))]
    # Clean
    miss = prices.isna().mean()
    drop = miss[miss > 0.10].index.tolist()
    if drop:
        log_issue("CLEAN", "DROP_GT10PCT_MISSING", ",".join(drop[:20]))
        prices = prices.drop(columns=drop, errors="ignore")
    before = int(prices.isna().sum().sum())
    prices = prices.ffill(limit=5).bfill(limit=5)
    after = int(prices.isna().sum().sum())
    still = prices.columns[prices.isna().any()].tolist()
    for t in still:
        log_issue(t, "REMAINING_NAN", "DROPPED")
    prices = prices.drop(columns=still, errors="ignore")
    out = RESULTS / "prices.csv"
    prices.to_csv(out)
    print(f"[{now()}] Cleaned prices: {prices.shape}  (filled {before-after} NaNs)  saved → {out}")
    return prices

# ---------- ESG ----------
def compute_esg(tickers):
    print(f"[{now()}] Computing ESG proxy…")
    esg = {}
    pe_vals = {}
    for t in tickers:
        score = np.nan
        pe = np.nan
        try:
            tk = yf.Ticker(t)
            sus = getattr(tk, "sustainability", None)
            if sus is not None and hasattr(sus, "empty") and not sus.empty:
                df = sus.copy()
                if isinstance(df, pd.DataFrame):
                    if df.shape[1] == 1:
                        s = df.iloc[:, 0]
                    else:
                        num_cols = df.select_dtypes(include=[np.number]).columns
                        s = df[num_cols[0]] if len(num_cols) else df.iloc[:,0]
                    idx_lower = [str(i).strip().lower() for i in s.index]
                    if "totalesg" in idx_lower:
                        val = float(pd.to_numeric(s.iloc[idx_lower.index("totalesg")], errors="coerce"))
                        if np.isfinite(val): score = val
            fi = getattr(tk, "fast_info", None)
            if fi is not None:
                pe = fi.get("trailing_pe", np.nan) if isinstance(fi, dict) else getattr(fi, "trailing_pe", np.nan)
        except Exception:
            pass
        esg[t] = float(score) if np.isfinite(score) else np.nan
        pe_vals[t] = float(pe) if np.isfinite(pe) and pe>0 else np.nan
        time.sleep(0.03)
    esg_s = pd.Series(esg).reindex(tickers)
    pe_s = pd.Series(pe_vals).reindex(tickers)
    valid_pe = pe_s.dropna()
    if not valid_pe.empty:
        pe_s = pe_s.fillna(valid_pe.median()).clip(lower=3.0, upper=40.0)
    else:
        pe_s = pe_s.fillna(10.0)
    inv = 1.0/pe_s
    inv = inv / (inv.max() if inv.max()>0 else 1.0)
    proxy = (100*inv).round(2)
    # Use sustainability where present; otherwise inverse-PE
    esg_final = esg_s.copy()
    esg_final[~np.isfinite(esg_final)] = proxy[~np.isfinite(esg_final)]
    esg_final = esg_final.reindex(tickers).astype(float).round(2)
    out = RESULTS/"esg_scores.csv"
    pd.DataFrame({"ticker": tickers, "esg_score": esg_final.values}).to_csv(out, index=False)
    print(f"[{now()}] ESG saved → {out}  |  median={float(np.nanmedian(esg_final.values)):.2f}")
    return esg_final

# ---------- Estimates ----------
def monthly_returns(prices):
    mpx = prices.resample("ME").last()
    rets = mpx.pct_change().dropna(how="all")
    (RESULTS/"monthly_returns.csv").write_text(rets.to_csv(index=True))
    return rets

def estimates_from_window(win_rets):
    mu = win_rets.mean(axis=0) * 12.0
    # Prefer Ledoit–Wolf shrinkage like Step 4
    try:
        if risk_models is not None:
            cs = risk_models.CovarianceShrinkage(win_rets, returns_data=True, frequency=12)
            S = cs.ledoit_wolf()
        else:
            raise RuntimeError("risk_models unavailable")
    except Exception:
        S = win_rets.cov() * 12.0
    S = pd.DataFrame(0.5*(S.values + S.values.T), index=win_rets.columns, columns=win_rets.columns)
    S.values[range(S.shape[0]), range(S.shape[0])] += 1e-6
    return mu, S

# ---------- Fallback portfolio (never return zero) ----------
def feasible_esg_equal_weight(names, esg_series, per_cap, esg_floor):
    names = list(names)
    if not names:
        return pd.Series(dtype=float)
    n = len(names)
    cap_eff = per_cap
    if n * cap_eff < 1.0:
        # Relax cap to ensure feasibility; log via caller if needed
        cap_eff = 1.0 / n
    esg_sorted = sorted(names, key=lambda t: float(esg_series.get(t, 0.0)), reverse=True)
    w = pd.Series(0.0, index=names)
    rem = 1.0
    for t in esg_sorted:
        if rem <= 1e-12: break
        alloc = min(cap_eff, rem)
        w[t] = alloc
        rem -= alloc
    if rem > 1e-12:
        # distribute residual uniformly (shouldn't happen if cap_eff >= 1/n)
        w += rem / n
    w = w / w.sum()
    # ESG floor check (should hold if using top ESG names)
    if float(np.dot(w.values, esg_series.reindex(w.index).fillna(0.0).values)) + 1e-8 < float(esg_floor):
        # small n or flat scores: just equal weight
        w[:] = 1.0 / n
    return w

# ---------- Sector map ----------
FALLBACK_SECTORS = {
    "AZN.L":"Healthcare","SHEL.L":"Energy","HSBA.L":"Financial Services","REL.L":"Technology","RIO.L":"Basic Materials",
    "GSK.L":"Healthcare","BATS.L":"Consumer Defensive","BP.L":"Energy","GLEN.L":"Basic Materials","DGE.L":"Consumer Defensive",
    "ULVR.L":"Consumer Defensive","LSEG.L":"Financial Services","LLOY.L":"Financial Services","BARC.L":"Financial Services",
    "AAL.L":"Basic Materials","NG.L":"Utilities","SSE.L":"Utilities","CNA.L":"Utilities","IMB.L":"Consumer Defensive",
    "BA.L":"Industrials","PRU.L":"Financial Services","AV.L":"Financial Services","STAN.L":"Financial Services",
    "AHT.L":"Industrials","WPP.L":"Communication Services","ABF.L":"Consumer Defensive","ADM.L":"Consumer Defensive",
    "BNZL.L":"Industrials","SVT.L":"Utilities","HLMA.L":"Healthcare","HL.L":"Financial Services","AUTO.L":"Consumer Cyclical",
    "FERG.L":"Industrials","UU.L":"Utilities","TSCO.L":"Consumer Defensive","SBRY.L":"Consumer Defensive","BT-A.L":"Communication Services",
    "RR.L":"Industrials","IAG.L":"Industrials","PSON.L":"Communication Services","SGE.L":"Technology","SMT.L":"Financial Services",
}
def build_sector_map(tickers):
    sectors = {}
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            try:
                info = tk.get_info()
            except Exception:
                info = getattr(tk, "info", {}) or {}
            sec = info.get("sector")
            if isinstance(sec, str) and sec.strip():
                sectors[t] = sec.strip()
            else:
                raise ValueError("empty")
        except Exception:
            fb = FALLBACK_SECTORS.get(t)
            if fb:
                sectors[t] = fb
                log_issue(t, "SECTOR_FALLBACK", fb)
            else:
                log_issue(t, "SECTOR_MISSING", "NO_CAP")
        time.sleep(0.01)
    return sectors

# ---------- Optimisers ----------
def optimise_pypfopt(mu, S, esg, per_cap, esg_floor):
    # Try PyPortfolioOpt; if infeasible or returns zero, use fallback
    if EfficientFrontier is None:
        log_issue("PYPOPT", "UNAVAILABLE", "FALLBACK")
        return feasible_esg_equal_weight(mu.index, esg, per_cap, esg_floor)
    try:
        ef = EfficientFrontier(mu, S, weight_bounds=(0.0, 1.0))
        for i in range(len(mu)):
            ef.add_constraint(lambda w, i=i, cap=per_cap: w[i] <= cap)
        ef.add_constraint(lambda w: w @ esg.values >= esg_floor)
        ef.add_objective(objective_functions.L2_reg, gamma=1e-3)
        ef.max_sharpe()
        w = pd.Series(ef.clean_weights(cutoff=1e-6), index=mu.index).fillna(0.0).clip(lower=0.0)
        if w.sum() <= 1e-10 or (w > 0).sum() == 0:
            raise RuntimeError("PYPOPT_ZERO_WEIGHTS")
        return w / w.sum()
    except Exception as e:
        log_issue("PYPOPT", f"FAIL:{type(e).__name__}", "FALLBACK_EQUAL_ESG")
        return feasible_esg_equal_weight(mu.index, esg, per_cap, esg_floor)

def optimise_cvxpy(mu, S, esg, per_cap, esg_floor, sector_map, sector_cap=0.22,
                   locks=None, ranges=None, lambda_risk=7.5, lambda_esg=0.015, eta_entropy=0.006,
                   prev_w=None, lambda_to=0.0):
    if cp is None:
        log_issue("CVXPY", "UNAVAILABLE", "FALLBACK_PYPOPT_OR_EQUAL")
        return optimise_pypfopt(mu, S, esg, per_cap, esg_floor)
    names = mu.index.tolist(); n = len(names); idx = {t:i for i,t in enumerate(names)}
    w = cp.Variable(n)
    cons = [w >= 0, cp.sum(w)==1, w @ esg.values >= esg_floor]
    # If n*per_cap < 1, relax cap minimally to ensure feasibility
    per_cap_eff = per_cap if n*per_cap >= 1.0 else (1.0 / n)
    if per_cap_eff > per_cap:
        log_issue("CAP_RELAX", "PER_NAME", f"{per_cap:.3f}->{per_cap_eff:.3f}")
    for i in range(n):
        cons.append(w[i] <= per_cap_eff)
    if locks:
        for t,v in locks.items():
            if t in idx: cons.append(w[idx[t]] == float(v))
    if ranges:
        for t,(a,b) in ranges.items():
            if t in idx:
                cons.append(w[idx[t]] >= float(a)); cons.append(w[idx[t]] <= float(b))
    # Sector caps (enable only with adequate coverage)
    if sector_map:
        groups = {}
        covered = 0
        for t in names:
            sec = sector_map.get(t)
            if sec:
                covered += 1
                groups.setdefault(sec, []).append(idx[t])
        cov = covered/float(n) if n else 0.0
        if cov >= 0.6 and len(groups) >= 2:
            for inds in groups.values():
                cons.append(cp.sum(w[inds]) <= sector_cap)
        else:
            rsn = []
            if cov < 0.6: rsn.append(f"COVERAGE_LT_60%:{cov:.0%}")
            if len(groups) < 2: rsn.append("SECTORS_LT_2")
            log_issue("SECTOR_CAPS", "DISABLED_IN_WINDOW", ";".join(rsn) if rsn else "INSUFFICIENT_DATA")
    mu_vec = mu.values.astype(float); S_ = S.values.astype(float)
    S_ = 0.5*(S_+S_.T)
    z = (esg.values - esg.values.mean())/(esg.values.std() if esg.values.std()>1e-12 else 1.0)
    obj = mu_vec @ w - lambda_risk * cp.quad_form(w, S_) + lambda_esg * (w @ z) + eta_entropy * cp.sum(cp.log(w + 1e-6))
    if prev_w is not None and lambda_to>0:
        prev = pd.Series(prev_w, index=names).reindex(names).fillna(0.0).values
        obj -= lambda_to * cp.norm1(w - prev)
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.ECOS, max_iters=4000, abstol=1e-8, reltol=1e-8, feastol=1e-8, verbose=False)
        if prob.status not in ("optimal","optimal_inaccurate"):
            raise RuntimeError("ECOS not optimal")
    except Exception:
        prob = cp.Problem(cp.Maximize(obj), cons)
        prob.solve(solver=cp.SCS, max_iters=100000, eps=1e-5, verbose=False)
    if prob.status not in ("optimal","optimal_inaccurate") or w.value is None:
        log_issue("CVXPY", f"INFEASIBLE:{prob.status}", "FALLBACK_PYPOPT_OR_EQUAL")
        return optimise_pypfopt(mu, S, esg, per_cap_eff, esg_floor)
    wv = np.array(w.value).reshape(-1)
    wv = np.clip(wv,0,None)
    if wv.sum() <= 1e-12 or (wv > 0).sum() == 0:
        log_issue("CVXPY", "ZERO_WEIGHTS", "FALLBACK_EQUAL_ESG")
        return feasible_esg_equal_weight(names, esg, per_cap_eff, esg_floor)
    wv = wv/wv.sum()
    return pd.Series(wv, index=names)

# ---------- Backtest ----------
def backtest(solver, prices, esg_series, start_dt, end_dt, lookback_m, per_cap, sector_cap, cost_bps, locks, ranges, lambda_to):
    mpx = prices.resample("ME").last()
    rets_m = mpx.pct_change().dropna()
    months = mpx.index.to_period("M").to_timestamp("M")
    in_range = (months >= pd.Timestamp(start_dt)) & (months <= pd.Timestamp(end_dt))
    months = months[in_range]
    results = []
    w_prev = pd.Series(0.0, index=prices.columns)
    sector_map = build_sector_map(prices.columns.tolist()) if solver=="cvxpy" else {}
    for i in range(lookback_m-1, len(months)-1):
        end_w = months[i]
        win = rets_m.loc[(rets_m.index > months[i - lookback_m]) & (rets_m.index <= end_w)]
        win = win.loc[:, ~win.isna().any()]
        if win.shape[1] < 5:
            log_issue(end_w.strftime("%Y-%m-%d"), "WINDOW_TOO_THIN", f"assets={win.shape[1]}")
            results.append({"date": months[i+1], "port_ret": 0.0, "turnover": 0.0, "weights_json": json.dumps({})})
            w_prev = pd.Series(0.0, index=prices.columns); continue
        mu, S = estimates_from_window(win)
        esg_win = esg_series.reindex(win.columns).astype(float)
        if esg_win.isna().any():
            dropped = esg_win[esg_win.isna()].index.tolist()
            for t in dropped: log_issue(t, "ESG_MISSING_IN_WINDOW", "DROPPED_FROM_WINDOW")
            win = win.drop(columns=dropped); esg_win = esg_win.drop(index=dropped)
        if win.shape[1] < 5:
            log_issue(end_w.strftime("%Y-%m-%d"), "WINDOW_TOO_THIN_AFTER_ESG", f"assets={win.shape[1]}")
            results.append({"date": months[i+1], "port_ret": 0.0, "turnover": 0.0, "weights_json": json.dumps({})})
            w_prev = pd.Series(0.0, index=prices.columns); continue
        esg_floor = float(np.median(esg_win.values))
        try:
            if solver=="cvxpy":
                prev_sub = w_prev.reindex(win.columns).fillna(0.0).values
                w_sub = optimise_cvxpy(mu.reindex(win.columns), S.reindex(win.columns, win.columns), esg_win, per_cap, esg_floor,
                                       sector_map, sector_cap=sector_cap, locks=locks, ranges=ranges, prev_w=prev_sub, lambda_to=lambda_to)
            else:
                w_sub = optimise_pypfopt(mu.reindex(win.columns), S.reindex(win.columns, win.columns), esg_win, per_cap, esg_floor)
        except Exception as e:
            log_issue(end_w.strftime("%Y-%m-%d"), f"SOLVE_FAIL:{type(e).__name__}", "FALLBACK_EQUAL_ESG")
            w_sub = feasible_esg_equal_weight(win.columns, esg_win, per_cap, esg_floor)
        if w_sub.sum() <= 1e-12 or (w_sub>0).sum()==0:
            log_issue(end_w.strftime("%Y-%m-%d"), "SOLVE_ZERO_WEIGHTS", "FALLBACK_EQUAL_ESG")
            w_sub = feasible_esg_equal_weight(win.columns, esg_win, per_cap, esg_floor)
        w_full = pd.Series(0.0, index=prices.columns); w_full.loc[w_sub.index] = w_sub.values
        next_m = months[i+1]
        r_next = rets_m.loc[rets_m.index==next_m, w_full.index].squeeze().fillna(0.0)
        turnover = float(np.abs(w_full.reindex(prices.columns, fill_value=0.0) - w_prev.reindex(prices.columns, fill_value=0.0)).sum())
        cost = (cost_bps/10000.0) * turnover
        gross_ret = float((w_full * r_next).sum())
        net_ret = gross_ret - cost
        results.append({"date": next_m, "port_ret": net_ret, "turnover": turnover,
                        "weights_json": json.dumps({k: float(v) for k,v in w_full[w_full>1e-9].items()})})
        w_prev = w_full.copy()
        if (len(results) % 3) == 0:
            print(f"[{now()}] Processed up to {next_m.date()} | holdings={int((w_full>1e-9).sum())} | turnover={turnover:.3f}")
    df = pd.DataFrame(results)
    out = RESULTS/"esg_results.csv"
    df.to_csv(out, index=False)
    return df

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="ESG-Enhanced FTSE100 Optimiser (Colab CLI)")
    p.add_argument("--solver", choices=["cvxpy","pypfopt"], default="cvxpy")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2025-08-31")
    p.add_argument("--lookback_months", type=int, default=12)
    p.add_argument("--per_stock_cap_default", type=float, default=0.05)
    p.add_argument("--per_stock_caps_json", type=str, default=None)
    p.add_argument("--lock_json", type=str, default=None)
    p.add_argument("--range_json", type=str, default=None)
    p.add_argument("--sector_cap", type=float, default=0.22)
    p.add_argument("--lambda_to", type=float, default=0.0)      # turnover penalty in objective (cvxpy)
    p.add_argument("--cost_bps", type=float, default=10.0)      # out-of-sample slippage per unit turnover
    p.add_argument("--quick_smoke_test", action="store_true")
    args = p.parse_args()

    if args.quick_smoke_test:
        args.start = "2023-01-01"
        args.end   = "2024-06-30"
        args.lookback_months = 12
        # ensure fresh output so the test can't false-pass
        try:
            (RESULTS/"esg_results.csv").unlink(missing_ok=True)
        except Exception:
                pass
        print(f"[{now()}] Quick smoke: {args.start}→{args.end}, solver={args.solver}")

    uni = get_universe()
    print(f"[{now()}] Universe size: {len(uni)}")
    prices = download_prices(uni, args.start, args.end)
    esg = compute_esg(prices.columns.tolist())
    _ = monthly_returns(prices)

    locks = json.loads(args.lock_json) if args.lock_json else {}
    ranges = json.loads(args.range_json) if args.range_json else {}
    per_cap = args.per_stock_cap_default
    if args.per_stock_caps_json:
        try:
            per_caps = json.loads(args.per_stock_caps_json)
            per_cap = max([per_cap] + list(per_caps.values()))
        except Exception as e:
            log_issue("PER_CAPS_JSON", "PARSE_FAIL", str(e))

    df = backtest(args.solver, prices, esg, args.start, args.end, args.lookback_months, per_cap,
                  args.sector_cap, args.cost_bps, locks, ranges, args.lambda_to)
    out = RESULTS/"esg_results.csv"
    print(f"[{now()}] Saved backtest to {out} | rows={len(df)}")
    if not out.exists() or len(df) < 1:
        raise SystemExit("Smoke/backtest produced no rows. Check dates and lookback.")

if __name__ == "__main__":
    main()
