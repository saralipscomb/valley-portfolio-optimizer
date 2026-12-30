import numpy as np
from portfolio_optimizer import (
    ASSETS,
    simulate_multi_asset_returns,
    solve_risk_parity,
    sample_household_tax_lots,
    execute_tax_aware_rebalance,
)


def test_risk_parity_equalizes_risk_contributions():
    rets = simulate_multi_asset_returns(n_months=96)
    cov = rets.cov().to_numpy() * 12.0
    w = solve_risk_parity(cov)

    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    port_var = float(w @ cov @ w)
    rc_shares = (w * (cov @ w)) / port_var
    assert np.allclose(rc_shares, np.ones(len(ASSETS)) / len(ASSETS), atol=1e-2)


def test_tax_loss_lot_liquidated_before_short_term_gain_lot():
    lots = sample_household_tax_lots()
    # Force trim of US_LargeCap_Equity (currently $420k of $1.0M = 42% -> target 30%)
    target = {
        "US_LargeCap_Equity": 0.30,
        "Intl_Developed_Equity": 0.15,
        "Commodity_Ag_RealAssets": 0.10,
        "US_IG_Corporate_Bonds": 0.22,
        "US_Treasury_Aggregate": 0.23,
    }
    trades, summary = execute_tax_aware_rebalance(lots, target)
    eq_sells = trades[trades["asset"] == "US_LargeCap_Equity"]["lot_id"].tolist()

    # LOT-EQ-102 has a -$13k unrealized loss and must be sold first; LOT-EQ-103 (STCG 37%) must not be touched
    assert eq_sells[0] == "LOT-EQ-102"
    assert "LOT-EQ-103" not in eq_sells
    assert summary["Harvested_Tax_Losses_USD"] >= 12_000
