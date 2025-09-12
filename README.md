# ESG-Enhanced FTSE 100 Portfolio Optimiser
Reproducible Colab project that builds a long-only, ESG-constrained, Sharpe-maximising portfolio on the FTSE 100. Includes a monthly backtest, robust data fallbacks, and a one-page memo.

## Results snapshot (full window)
| Metric | Portfolio | Benchmark (FTSE) |
|---|---:|---:|
| Annual return | **21.22%** | 7.01% |
| Annual vol | **10.79%** | 9.22% |
| Sharpe | **1.97** | 0.76 |
| Max drawdown | **5.21%** | 7.04% |
| Cum. return | **67.05%** | 19.81% |
| Hit ratio | **68.75%** | 59.38% |

## Key chart
![Cumulative returns](plots/returns.png)

## Method summary
- Universe: FTSE 100 (Wikipedia scrape with static fallback). Prices via Yahoo Finance.
- ESG score: Yahoo sustainability when available; otherwise inverse P/E scaled to 0–100.
- Constraints: long-only; sum of weights = 1; per-name cap 5%; ESG floor at median; optional sector caps.
- Estimators: monthly returns → annualised μ; Ledoit–Wolf shrinkage Σ; PSD fix + jitter.
- Solvers: cvxpy (ESG and entropy tilts, optional turnover term, sector caps) and PyPortfolioOpt (max-Sharpe with ESG floor and per-name caps).

## Reproduce in Colab
!python /content/esg_portfolio.py --solver cvxpy --sector_cap 0.25 --lambda_to 0.005
(Then run Steps 8–10 to build metrics, plots and the PDF memo.)

## Project structure

```text
.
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

## Notes
- Yahoo sustainability coverage can be sparse; inverse-P/E works as a proxy.
- Demonstration only; not investment advice.
