# ESG-Integrated FTSE 100 Portfolio Optimiser

A Python portfolio optimisation and backtesting project exploring how ESG inputs can be incorporated into a constrained FTSE 100 equity portfolio.

The strategy combines expected returns and risk with ESG considerations, diversification incentives, sector and single-stock concentration limits, turnover control and transaction costs. Portfolio weights are recalculated monthly using a rolling 12-month estimation window and evaluated out of sample on the following month's returns.

## Performance Summary (Feb 2023–Aug 2025)

| Metric | Portfolio |
|---|---:|
| Annual return | **14.6%** |
| Annual volatility | **11.0%** |
| Sharpe ratio | **1.32** |
| Maximum drawdown | **7.4%** |
| Cumulative return | **42.2%** |
| Hit ratio | **64.5%** |

## Results Chart

<p align="center">
  <img src="plots/returns.png" alt="Cumulative returns — growth of £1" width="85%">
</p>

The portfolio line reflects the current backtest result set. The FTSE benchmark series is retained from the existing reporting output and is shown for visual context rather than used in the headline statistics above.

## Method Summary

- Universe: saved FTSE 100-style constituent universe with a hard-coded fallback
- Prices: historical Yahoo Finance data, resampled to month end
- Estimation window: rolling 12 months of monthly returns
- Expected returns: annualised historical mean returns
- Risk estimation: annualised sample covariance with a small diagonal adjustment
- Optimiser: CVXPY constrained portfolio optimisation
- ESG: Yahoo sustainability data where available, with an inverse trailing P/E fallback
- Constraints: long-only, fully invested, ESG/proxy floor, sector caps and tiered single-stock limits
- Diversification: logarithmic diversification term in the optimisation objective
- Turnover: penalty on changes from previous target weights
- Transaction costs: 10 bps applied to changes in portfolio target weights
- Rebalancing: monthly, with performance evaluated on the following month's realised returns

## Data

- Historical prices are downloaded from Yahoo Finance
- Adjusted close prices are used where available
- Securities with more than 10% missing observations across the downloaded sample are removed
- Limited forward and backward filling is applied to remaining gaps
- Daily prices are resampled to month-end observations
- Monthly security returns are then calculated for portfolio estimation and backtesting

The backtest uses a static constituent universe rather than reconstructing historical FTSE 100 membership at every rebalance date.

## ESG Inputs

Yahoo Finance sustainability data is used where available.

Where sustainability data is unavailable, the model uses an inverse trailing P/E-based proxy:

- missing or non-positive trailing P/E values are replaced using the cross-sectional median
- P/E is inverted
- the resulting values are rescaled to a common range

The ESG/proxy score is incorporated through:

- an ESG component in the optimisation objective
- a minimum portfolio-level score threshold
- score-based single-stock concentration limits

The ESG input is intended as an experimental portfolio-construction signal rather than a complete institutional ESG rating framework.

## Portfolio Optimisation

The default strategy uses CVXPY.

Rather than directly maximising the Sharpe ratio, the optimiser balances:

- expected return
- portfolio variance
- ESG exposure
- diversification
- turnover from the previous target portfolio

The portfolio is long-only and fully invested.

Single-stock limits vary according to ESG/proxy score ranking:

| ESG / Proxy Rank | Maximum Weight |
|---|---:|
| Bottom quartile | 3.0% |
| 25th–50th percentile | 4.5% |
| 50th–75th percentile | 5.5% |
| Top quartile | 6.5% |

Sector exposure is capped at **22%** where sector classifications are available.

The repository also contains a PyPortfolioOpt route as an alternative maximum-Sharpe implementation, but this is not the default methodology.

## Rebalancing and Transaction Costs

The portfolio is rebalanced monthly.

At each rebalance:

1. The preceding 12 months of returns are selected
2. Expected returns and the covariance matrix are estimated
3. New target portfolio weights are generated
4. Turnover and transaction costs are calculated
5. The portfolio is evaluated using the following month's realised returns

The optimisation includes a penalty on changes from the previous target portfolio to discourage unnecessary turnover.

The backtest also applies transaction costs of **10 basis points** to changes in target portfolio weights.

## Limitations

This project is an exploratory investment research exercise rather than a production portfolio management system.

Key limitations include:

- **Static investment universe:** historical FTSE 100 membership is not reconstructed at each rebalance, introducing survivorship and constituent-selection bias
- **ESG data:** sustainability inputs are not historical point-in-time observations and Yahoo coverage is incomplete
- **ESG proxy:** inverse P/E is used when sustainability data is unavailable and is not equivalent to a genuine ESG rating
- **ESG score normalisation:** Yahoo sustainability measures and the valuation-based fallback are not fully standardised in their interpretation or direction, meaning the ESG signal requires further refinement
- **Data preprocessing:** security eligibility is assessed using the downloaded sample and limited backward filling is used, introducing potential look-ahead effects
- **Risk estimation:** covariance is estimated from a relatively short 12-month window of monthly observations and may therefore be noisy for a large equity universe
- **Turnover modelling:** transaction costs are based on changes between successive target portfolios rather than fully modelling drifted pre-trade holdings
- **Benchmark reporting:** the current optimisation script does not independently regenerate the benchmark series or the performance visualisation stored in the repository

## Technologies

- Python
- pandas
- NumPy
- CVXPY
- PyPortfolioOpt
- yfinance

## Future Development

Potential extensions include:

- point-in-time FTSE 100 constituent data
- historical point-in-time ESG data
- corrected and standardised ESG score direction
- improved handling of missing ESG observations
- shrinkage or factor-based covariance estimation
- drift-adjusted turnover calculations
- independently reproducible benchmark reporting
- automated performance visualisation

## Disclaimer

This project was developed for educational and research purposes only. Historical backtest results are sensitive to model assumptions and data quality and are not indicative of future investment performance.
