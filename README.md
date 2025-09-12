# ESG-Enhanced FTSE 100 Portfolio Optimiser
Reproducible Colab project that builds a long-only, ESG constrained, Sharpe maximising portfolio on the FTSE 100. Includes a monthly backtest, robust data fallbacks and a one page memo.

## Results snapshot (full window)
| Metric | Portfolio | Benchmark (FTSE) |
|---|---:|---:|
| Annual return | **21.22%** | 7.01% |
| Annual vol | **10.79%** | 9.22% |
| Sharpe | **1.97** | 0.76 |
| Max drawdown | **5.21%** | 7.04% |
| Cum. return | **67.05%** | 19.81% |
| Hit ratio | **68.75%** | 59.38% |

## Results charts

<p align="center">
  <img src="plots/returns.png" alt="Cumulative returns — growth of £1" width="85%">
</p>

<p align="center">
  <img src="plots/weights.png" alt="Top portfolio weights (last rebalance)" width="48%">
  <img src="plots/esg_sharpe.png" alt="ESG vs per-name Sharpe (backtest window)" width="48%">
</p>

<p align="center">
  <img src="plots/efficient_frontier.png" alt="Efficient frontier (last estimation window)" width="62%">
</p>

## Method summary
- Universe: FTSE 100 (Wikipedia scrape with static fallback). Prices via Yahoo Finance
- ESG score: Yahoo sustainability when available, otherwise inverse P/E scaled to 0–100
- Constraints: long-only, sum of weights = 1, per-name cap 5%, ESG floor at median, optional sector caps
- Estimators: monthly returns, annualised μ, Ledoit–Wolf shrinkage Σ, PSD fix + jitter
- Solvers: cvxpy (ESG and entropy tilts, optional turnover term, sector caps) and PyPortfolioOpt (max-Sharpe with ESG floor and per-name caps)

## Reproduce in Colab
!python /content/esg_portfolio.py --solver cvxpy --sector_cap 0.25 --lambda_to 0.005
(Then run Steps 8–10 to build metrics, plots and the PDF memo)

## Project structure

```text
esg-portfolio-optimiser/
├─ esg_portfolio.py
├─ README.md
├─ .gitignore
├─ plots/
│  ├─ efficient_frontier.png
│  ├─ esg_sharpe.png
│  ├─ returns.png
│  └─ weights.png
└─ results/
   ├─ prices.csv
   ├─ monthly_returns.csv
   ├─ estimates_last_window.npz
   ├─ esg_scores.csv
   ├─ esg_results.csv
   ├─ summary_metrics.csv
   ├─ esg_memo.pdf
   └─ package_versions.txt
```

## Notes

### Data
- Yahoo-adjusted prices at month end (Europe/London)
- FTSE 100 universe (Wikipedia with a static fallback), some survivorship bias
- Drop names with >10% missing, fill small gaps (≤5 days) forward/back

### ESG proxy
- Prefer Yahoo sustainability metrics when available, otherwise use inverse trailing P/E
- P/E median attributed if missing, winsorised to [3, 40], then scaled to 0–100
- Portfolio must meet an ESG floor at the median score

### Optimisation (cvxpy)
- Balance **expected return** vs **risk** (variance) with three nudges:
  - Tilt toward higher ESG names
  - Diversification term to reduce concentration
  - Light penalty on month to month turnover
- Long-only, fully invested, tiered per-name caps by ESG quartile, sector cap 22% (relaxable to 27% when coverage allows)
- Two stage solve (Top K support) with small cap relaxations if needed
- PyPortfolioOpt baseline included for comparison

### Backtest
- Rolling 12 month lookback, monthly rebalances, 10 bps turnover cost applied out of sample
- Benchmark: FTSE100 (fallback ISF.L) aligned to the result dates

### Limitations
- Sustainability coverage can be sparse, inverse P/E is a coarse proxy
- No modelling of taxes, stamp duty, borrow costs, liquidity or FX
- Results can change as vendors revise data

### Reproducibility
- All timestamps are Europe/London. Outputs may update as Yahoo data changes
