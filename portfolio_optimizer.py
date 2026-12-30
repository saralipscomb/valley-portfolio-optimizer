"""
Valley Portfolio Optimizer — Constrained Mean-Variance, Risk-Parity & Tax-Aware Rebalancing Engine
Author: Sara Elizabeth Lipscomb, MSF

Implements:
1. Long-only box-constrained Maximum-Sharpe Mean-Variance optimization (`scipy.optimize.minimize` SLSQP)
   incorporating proportional turnover transaction costs.
2. Equal Risk Contribution (Risk Parity) solver equalizing marginal risk contributions across
   U.S. Large-Cap Equities, Developed International Equities, Ag/Commodity Real Assets,
   Investment-Grade Intermediate Credit, and Short-Duration U.S. Treasuries.
3. Tax-Lot-Aware Rebalancing engine distinguishing Short-Term (37% marginal) vs. Long-Term (20% marginal)
   unrealized capital gains and prioritizing tax-loss harvesting (TLH) lots first when trimming overweight assets.
4. Out-of-sample / historical performance comparison against 60/40 and Equal-Weight (1/N) baselines.
"""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ASSETS = [
    "US_LargeCap_Equity",
    "Intl_Developed_Equity",
    "Commodity_Ag_RealAssets",
    "US_IG_Corporate_Bonds",
    "US_Treasury_Aggregate",
]


@dataclass
class TaxLot:
    lot_id: str
    asset: str
    market_value_usd: float
    cost_basis_usd: float
    holding_days: int

    @property
    def unrealized_gain_usd(self) -> float:
        return self.market_value_usd - self.cost_basis_usd

    @property
    def applicable_tax_rate(self) -> float:
        return 0.20 if self.holding_days >= 365 else 0.37


def simulate_multi_asset_returns(n_months: int = 120, seed: int = 2024) -> pd.DataFrame:
    """Generates a 10-year monthly return matrix calibrated to institutional multi-asset moments."""
    rng = np.random.default_rng(seed)
    ann_mu = np.array([0.092, 0.074, 0.062, 0.048, 0.036])
    ann_vol = np.array([0.158, 0.172, 0.145, 0.068, 0.052])
    corr = np.array(
        [
            [1.00, 0.78, 0.32, 0.28, -0.18],
            [0.78, 1.00, 0.38, 0.25, -0.14],
            [0.32, 0.38, 1.00, 0.08, -0.05],
            [0.28, 0.25, 0.08, 1.00, 0.68],
            [-0.18, -0.14, -0.05, 0.68, 1.00],
        ]
    )
    cov_ann = np.outer(ann_vol, ann_vol) * corr
    monthly_mu = ann_mu / 12.0
    monthly_cov = cov_ann / 12.0

    rets = rng.multivariate_normal(monthly_mu, monthly_cov, size=n_months)
    dates = pd.date_range("2016-01-31", periods=n_months, freq="ME")
    return pd.DataFrame(rets, index=dates, columns=ASSETS)


def solve_max_sharpe_with_turnover_cost(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    current_w: np.ndarray,
    rf: float = 0.038,
    tx_cost_bps: float = 15.0,
    max_weight: float = 0.45,
) -> np.ndarray:
    """Maximizes net after-cost Sharpe ratio subject to full-investment and [0.05, max_weight] bounds."""
    n = len(mu_ann)
    tc_rate = tx_cost_bps / 10_000.0

    def neg_net_sharpe(w: np.ndarray) -> float:
        turnover = np.sum(np.abs(w - current_w))
        net_ret = float(w @ mu_ann) - rf - (tc_rate * turnover)
        vol = float(np.sqrt(max(w @ cov_ann @ w, 1e-10)))
        return -net_ret / vol

    bounds = [(0.05, max_weight) for _ in range(n)]
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(neg_net_sharpe, current_w, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else current_w


def solve_risk_parity(cov_ann: np.ndarray) -> np.ndarray:
    """Solves for Equal Risk Contribution (ERC) weights where each asset contributes 1/N of portfolio variance."""
    n = cov_ann.shape[0]
    w0 = np.ones(n) / n

    def erc_objective(w: np.ndarray) -> float:
        port_var = float(w @ cov_ann @ w)
        if port_var <= 1e-12:
            return 1e6
        mrc = cov_ann @ w
        rc_share = (w * mrc) / port_var
        target = 1.0 / n
        return float(np.sum((rc_share - target) ** 2))

    bounds = [(0.02, 0.65) for _ in range(n)]
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(erc_objective, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12})
    return res.x if res.success else w0


def execute_tax_aware_rebalance(lots: list[TaxLot], target_weights: dict[str, float], tx_bps: float = 12.0) -> tuple[pd.DataFrame, dict]:
    """
    Liquidates overweight asset classes in strict tax-efficiency order:
    1. Unrealized losses first (Tax-Loss Harvesting credit), largest loss ratio first.
    2. Long-term capital gains (20% rate) before Short-term capital gains (37% rate).
    """
    total_port_val = sum(l.market_value_usd for l in lots)
    cur_by_asset: dict[str, float] = {a: 0.0 for a in ASSETS}
    for l in lots:
        cur_by_asset[l.asset] += l.market_value_usd

    trades = []
    realized_net_tax_usd = 0.0
    harvested_losses_usd = 0.0
    total_turnover_usd = 0.0

    for asset in ASSETS:
        target_usd = target_weights[asset] * total_port_val
        delta_usd = target_usd - cur_by_asset[asset]

        if delta_usd >= 0:
            if delta_usd > 1.0:
                trades.append(
                    {
                        "asset": asset,
                        "action": "BUY",
                        "lot_id": "NEW_ALLOCATION",
                        "trade_amount_usd": round(delta_usd, 2),
                        "realized_gain_loss_usd": 0.0,
                        "estimated_tax_impact_usd": 0.0,
                    }
                )
                total_turnover_usd += delta_usd
            continue

        # Need to sell |delta_usd| across existing tax lots sorted by effective tax drag per dollar sold
        sell_needed = abs(delta_usd)
        asset_lots = [l for l in lots if l.asset == asset]
        asset_lots.sort(key=lambda l: (l.unrealized_gain_usd / max(l.market_value_usd, 1.0)) * l.applicable_tax_rate)

        for lot in asset_lots:
            if sell_needed <= 1.0:
                break
            sell_amt = min(sell_needed, lot.market_value_usd)
            frac = sell_amt / lot.market_value_usd
            realized_gl = lot.unrealized_gain_usd * frac
            tax_impact = realized_gl * lot.applicable_tax_rate

            if realized_gl < 0:
                harvested_losses_usd += abs(realized_gl)
            realized_net_tax_usd += tax_impact
            total_turnover_usd += sell_amt
            sell_needed -= sell_amt

            trades.append(
                {
                    "asset": asset,
                    "action": "SELL_TAX_OPTIMIZED",
                    "lot_id": lot.lot_id,
                    "trade_amount_usd": round(sell_amt, 2),
                    "realized_gain_loss_usd": round(realized_gl, 2),
                    "estimated_tax_impact_usd": round(tax_impact, 2),
                }
            )

    tx_fees_usd = (total_turnover_usd * 0.5) * (tx_bps / 10_000.0)
    summary = {
        "Portfolio_Market_Value_USD": round(total_port_val, 2),
        "OneWay_Turnover_Pct": round((0.5 * total_turnover_usd / total_port_val) * 100.0, 2),
        "Harvested_Tax_Losses_USD": round(harvested_losses_usd, 2),
        "Net_Tax_Liability_Or_Credit_USD": round(realized_net_tax_usd, 2),
        "Estimated_Execution_Costs_USD": round(tx_fees_usd, 2),
    }
    return pd.DataFrame(trades), summary


def evaluate_strategies(rets_df: pd.DataFrame, rf: float = 0.038) -> pd.DataFrame:
    mu_ann = rets_df.mean().to_numpy() * 12.0
    cov_ann = rets_df.cov().to_numpy() * 12.0

    w_60_40 = np.array([0.45, 0.15, 0.00, 0.20, 0.20])
    w_equal = np.ones(len(ASSETS)) / len(ASSETS)
    w_mvo = solve_max_sharpe_with_turnover_cost(mu_ann, cov_ann, w_60_40, rf=rf)
    w_rp = solve_risk_parity(cov_ann)

    strategies = {
        "60_40_Institutional_Baseline": w_60_40,
        "Equal_Weight_1_over_N": w_equal,
        "Constrained_MaxSharpe_MVO": w_mvo,
        "Equal_Risk_Contribution_Parity": w_rp,
    }

    rows = []
    for name, w in strategies.items():
        m_series = rets_df.to_numpy() @ w
        ann_ret = float(np.mean(m_series) * 12.0)
        ann_vol = float(np.std(m_series, ddof=1) * np.sqrt(12.0))
        sharpe = (ann_ret - rf) / ann_vol
        cum = np.cumprod(1.0 + m_series)
        max_dd = float(np.min((cum / np.maximum.accumulate(cum)) - 1.0))

        row = {
            "Strategy": name,
            "Ann_Return_Pct": round(ann_ret * 100, 2),
            "Ann_Volatility_Pct": round(ann_vol * 100, 2),
            "Sharpe_Ratio": round(sharpe, 3),
            "Max_Drawdown_Pct": round(max_dd * 100, 2),
        }
        for idx, asset in enumerate(ASSETS):
            row[f"Weight_{asset}_Pct"] = round(float(w[idx]) * 100, 2)
        rows.append(row)

    return pd.DataFrame(rows)


def sample_household_tax_lots() -> list[TaxLot]:
    return [
        TaxLot("LOT-EQ-101", "US_LargeCap_Equity", 240_000, 165_000, 820),     # LTCG
        TaxLot("LOT-EQ-102", "US_LargeCap_Equity", 95_000, 108_000, 190),      # ST Loss -> harvest first!
        TaxLot("LOT-EQ-103", "US_LargeCap_Equity", 85_000, 72_000, 140),       # STCG -> avoid selling
        TaxLot("LOT-IN-201", "Intl_Developed_Equity", 150_000, 158_500, 410),  # LT Loss
        TaxLot("LOT-AG-301", "Commodity_Ag_RealAssets", 60_000, 56_000, 500),
        TaxLot("LOT-IG-401", "US_IG_Corporate_Bonds", 180_000, 184_000, 600),
        TaxLot("LOT-TR-501", "US_Treasury_Aggregate", 190_000, 188_000, 430),
    ]


def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    rets = simulate_multi_asset_returns()
    perf_df = evaluate_strategies(rets)
    perf_df.to_csv(out_dir / "strategy_benchmark_comparison.csv", index=False)

    rp_row = perf_df[perf_df["Strategy"] == "Constrained_MaxSharpe_MVO"].iloc[0]
    target_w = {a: float(rp_row[f"Weight_{a}_Pct"]) / 100.0 for a in ASSETS}

    trades_df, tax_summary = execute_tax_aware_rebalance(sample_household_tax_lots(), target_w)
    trades_df.to_csv(out_dir / "tax_aware_rebalance_schedule.csv", index=False)
    with open(out_dir / "tax_rebalance_summary.json", "w", encoding="utf-8") as f:
        json.dump(tax_summary, f, indent=2)

    print("=== Strategy Comparison vs. 60/40 & Equal-Weight Baselines ===")
    print(perf_df[["Strategy", "Ann_Return_Pct", "Ann_Volatility_Pct", "Sharpe_Ratio", "Max_Drawdown_Pct"]].to_string(index=False))
    print("\n=== Tax-Aware Rebalancing Summary ===")
    print(json.dumps(tax_summary, indent=2))


if __name__ == "__main__":
    main()
