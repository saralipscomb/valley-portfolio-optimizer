# Valley Portfolio Optimizer — Multi-Asset Allocation & Tax-Aware Rebalancing Tool

**Author:** Sara Elizabeth Lipscomb, M.S. Finance  
**Stack:** Python (`NumPy`, `SciPy` SLSQP, `pandas`, `pytest`) · Portfolio Theory & Tax-Lot Accounting

## Overview

`valley-portfolio-optimizer` implements institutional and private-wealth asset-allocation solvers paired with an automated tax-lot liquidation scheduler:
1. **Turnover-Penalized Constrained Mean-Variance Optimization (MVO):** Maximizes net after-transaction-cost Sharpe ratio subject to full-investment ($\sum w_i = 1$) and asset-class concentration bounds.
2. **Equal Risk Contribution (Risk Parity):** Solves the non-linear variance-decomposition program so each asset class contributes an identical $1/N$ share of total portfolio volatility:
   $$\text{RC}_i(w) = \frac{w_i (\Sigma w)_i}{w^\top \Sigma w} = \frac{1}{N} \quad \forall i \in \{1, \dots, N\}$$
3. **Tax-Lot-Aware Rebalancing Scheduler:** When trimming overweight positions, ranks individual tax lots by marginal after-tax drag—harvesting **short-term and long-term unrealized losses first** (Tax-Loss Harvesting), liquidating **long-term capital gains ($20\%$ rate)** second, and shielding **short-term capital gains ($37\%$ rate)** whenever possible.
4. **Benchmark Attribution:** Evaluates annualized return, volatility, Sharpe ratio, and maximum drawdown against **60/40** and **Equal-Weight ($1/N$)** baselines.

---

## Quick Start & Automated Verification

```bash
git clone [https://github.com/slipscomb-fin/valley-portfolio-optimizer.git](https://github.com/slipscomb-fin/valley-portfolio-optimizer.git)
cd valley-portfolio-optimizer
pip install -r requirements.txt

# Verify Equal-Risk-Contribution & Tax-Loss-Harvesting lot ordering
pytest -v

# Generate benchmark attribution & tax-lot trade schedule in ./output/
python portfolio_optimizer.py
```

### Generated Artifacts (`./output/`)
- `strategy_benchmark_comparison.csv` — Return, volatility, Sharpe ratio, max drawdown, and asset weights across 60/40, Equal-Weight, Constrained Max-Sharpe MVO, and Risk Parity.
- `tax_aware_rebalance_schedule.csv` — Lot-by-lot buy/sell execution tickets with realized gain/loss and estimated tax impact.
- `tax_rebalance_summary.json` — Total portfolio value, one-way turnover ($\%$), harvested losses, net tax credit/liability, and transaction fees.
