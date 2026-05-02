# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd


def american_odds_to_implied_prob(odds):
    if pd.isna(odds):
        return np.nan

    odds = float(odds)

    if odds > 0:
        return 100.0 / (odds + 100.0)

    return abs(odds) / (abs(odds) + 100.0)


def american_odds_to_decimal(odds):
    if pd.isna(odds):
        return np.nan

    odds = float(odds)

    if odds > 0:
        return 1.0 + (odds / 100.0)

    return 1.0 + (100.0 / abs(odds))


def expected_value(prob_win, american_odds, stake=1.0):
    decimal_odds = american_odds_to_decimal(american_odds)

    if pd.isna(decimal_odds):
        return np.nan

    win_profit = stake * (decimal_odds - 1.0)
    lose_amount = stake

    ev = (prob_win * win_profit) - ((1.0 - prob_win) * lose_amount)
    return ev


def edge(model_prob, implied_prob):
    if pd.isna(model_prob) or pd.isna(implied_prob):
        return np.nan

    return model_prob - implied_prob