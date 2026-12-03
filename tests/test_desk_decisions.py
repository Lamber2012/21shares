"""Check that illustrative decision reviews cannot use later outcomes."""

import numpy as np
import pandas as pd

from desk import decision_case_table


def case_inputs():
    """Make one clock-selected case with different capacity and risk forecasts."""
    ready = pd.Timestamp("2026-10-05 14:00", tz="UTC")
    states = pd.DataFrame({"horizon_minutes": [5, 15, 30, 60],
                           "primary_completion_probability": [.3, .85, .9, .95],
                           "buy_mae_q95_bps": [10, 25, 35, 50],
                           "sell_mae_q95_bps": [40, 45, 60, 70],
                           "buy_mae_bps": [5, 12, 40, 80],
                           "sell_mae_bps": [4, 9, 30, 45],
                           "state": ["High capacity / Low risk"] * 4,
                           "last_close": [100000] * 4,
                           "capacity_forecast_usdt": [1e7, 2.5e7, 4e7, 7e7],
                           "turnover_usdt": [1e7, 1.5e7, 5e7, 8e7],
                           "primary_completed": [False, False, True, True]}, index=[ready] * 4)
    settings = {"decision_case_times": [ready.isoformat()], "holdout_case_times": [],
                "primary_order_notional_usdt": 1e6, "primary_participation_rate": .05,
                "decision_min_completion_probability": .8, "decision_max_adverse_bps": 30}
    return states, settings


def test_case_uses_first_horizon_passing_both_forecast_limits():
    """A longer deadline can have sufficient capacity but excessive waiting risk."""
    states, settings = case_inputs()
    table = decision_case_table(states, settings)
    buy = table[table.side == "buy"]
    assert buy.first_acceptable_horizon_minutes.eq(15).all()
    assert table[table.side == "sell"].first_acceptable_horizon_minutes.isna().all()
    assert buy.loc[buy.horizon_minutes == 15, "review_action"].iloc[0] == "Both review limits passed"
    assert table.required_market_turnover_usdt.eq(20e6).all()


def test_changed_future_outcomes_cannot_change_review_actions():
    """Keep the proposed deadline unchanged after reversing every realised outcome."""
    states, settings = case_inputs()
    before = decision_case_table(states, settings)
    changed = states.copy()
    changed["buy_mae_bps"] *= 100
    changed["sell_mae_bps"] *= 100
    changed["turnover_usdt"] *= .01
    changed["primary_completed"] = ~changed["primary_completed"]
    after = decision_case_table(changed, settings)
    fields = ["ready_at", "side", "horizon_minutes", "review_action", "first_acceptable_horizon_minutes"]
    pd.testing.assert_frame_equal(before[fields], after[fields])


def test_missing_forecast_never_passes_limit_and_clock_selection_is_fixed():
    """Do not substitute another attractive date or accept undefined risk."""
    states, settings = case_inputs()
    states["buy_mae_q95_bps"] = np.nan
    table = decision_case_table(states, settings)
    assert not table[table.side == "buy"].risk_limit_passed.any()
    assert decision_case_table(states, settings, holdout=True).empty
    settings["decision_case_times"] = ["2026-10-06T14:00:00Z"]
    assert decision_case_table(states, settings).empty
