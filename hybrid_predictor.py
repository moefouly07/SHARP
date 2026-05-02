# -*- coding: utf-8 -*-
"""
NBA Hybrid Predictor
D:/sharp/hybrid_predictor.py

Combines historical ML model with live market odds using dynamic weighting.

Layer 1 - Historical baseline from nba_model.pkl
Layer 2 - Live market signal from The Odds API
Layer 3 - Dynamic weighting based on edge, ELO, form, injury, lineup
Layer 4 - Final probability, EV, Kelly sizing, and recommendation

Usage:
    python hybrid_predictor.py
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

import config
from ev_tools import american_odds_to_implied_prob, expected_value
from odds_fetcher import OddsFetcher, _normalize_match_key
from predictor import LivePredictor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_EDGE_THRESHOLD   = 0.10   # minimum edge to consider a bet
MAX_KELLY_FRACTION   = 0.06   # hard cap on Kelly output (6% of bankroll)
FRACTIONAL_KELLY     = 0.25   # use quarter-Kelly for safety
WEIGHT_HIST_MIN      = 0.20   # historical model weight floor
WEIGHT_HIST_MAX      = 0.80   # historical model weight ceiling
WEIGHT_HIST_BASE     = 0.50   # starting weight before adjustments

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _american_to_decimal(odds: float) -> float:
    """Convert American moneyline to decimal odds."""
    if pd.isna(odds):
        return np.nan
    odds = float(odds)
    if odds > 0:
        return 1.0 + odds / 100.0
    return 1.0 + 100.0 / abs(odds)


def _kelly(win_prob: float, moneyline: float) -> float:
    """
    Quarter-Kelly criterion capped at MAX_KELLY_FRACTION.
    Returns fraction of bankroll to wager.
    Returns 0.0 if the bet has no positive expectation.
    """
    if moneyline is None or pd.isna(moneyline):
        return 0.0

    dec  = _american_to_decimal(moneyline)
    if pd.isna(dec) or dec <= 1.0:
        return 0.0

    b    = dec - 1.0
    q    = 1.0 - win_prob
    full = (win_prob * b - q) / b

    if full <= 0:
        return 0.0

    return round(min(full * FRACTIONAL_KELLY, MAX_KELLY_FRACTION), 4)

# ---------------------------------------------------------------------------
# Dynamic weight engine
# ---------------------------------------------------------------------------

def _compute_weights(features: dict,
                     baseline_prob: float,
                     implied_prob: float) -> tuple[float, float]:
    """
    Return (w_historical, w_market) that sum to 1.0.

    Historical model gets more weight when:
      - edge is large
      - ELO difference is significant
      - form variance is low
      - lineup stability is high

    Market gets more weight when:
      - edge is small
      - back-to-back context exists
      - injury uncertainty is high
      - lineup stability is weak
    """
    w = WEIGHT_HIST_BASE

    # --- edge signal ---
    abs_edge = abs(baseline_prob - implied_prob)
    if abs_edge > 0.15:
        w += 0.20
    elif abs_edge > 0.10:
        w += 0.12
    elif abs_edge > 0.05:
        w += 0.05
    else:
        w -= 0.05

    # --- ELO signal ---
    elo_diff = abs(features.get("ELO_DIFF", 0))
    if elo_diff > 200:
        w += 0.12
    elif elo_diff > 100:
        w += 0.07
    elif elo_diff > 50:
        w += 0.03

    # --- form consistency ---
    mom_var   = abs(features.get("MOMENTUM_HOME",   0.5) -
                    features.get("MOMENTUM_AWAY",   0.5))
    psych_var = abs(features.get("PSYCHOLOGY_HOME", 0.5) -
                    features.get("PSYCHOLOGY_AWAY", 0.5))
    if mom_var < 0.10 and psych_var < 0.10:
        w += 0.08

    # --- lineup stability ---
    stability = min(
        features.get("LINEUP_STABILITY_HOME", 0.8),
        features.get("LINEUP_STABILITY_AWAY", 0.8),
    )
    if stability > 0.85:
        w += 0.05
    elif stability < 0.65:
        w -= 0.10

    # --- injury uncertainty ---
    injury_max = max(
        features.get("INJURY_IMPACT_HOME", 1.0),
        features.get("INJURY_IMPACT_AWAY", 1.0),
    )
    if injury_max > 1.2:
        w -= 0.12

    # --- back-to-back penalty ---
    if features.get("BACK_TO_BACK_HOME", 0) or features.get("BACK_TO_BACK_AWAY", 0):
        w -= 0.10

    # clamp
    w_hist   = float(np.clip(w, WEIGHT_HIST_MIN, WEIGHT_HIST_MAX))
    w_market = round(1.0 - w_hist, 6)

    return w_hist, w_market

# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class HybridPredictor(LivePredictor):
    """
    Extends LivePredictor with dynamic market-blending and Kelly sizing.
    Does not modify predictor.py.
    """

    def __init__(self, model_path):
        super().__init__(model_path)
        logger.debug("HybridPredictor initialised")
        logger.debug(f"  min_edge_threshold : {MIN_EDGE_THRESHOLD}")
        logger.debug(f"  fractional_kelly   : {FRACTIONAL_KELLY}")
        logger.debug(f"  kelly_cap          : {MAX_KELLY_FRACTION}")

    # ------------------------------------------------------------------
    # Odds resolution
    # ------------------------------------------------------------------

    def _resolve_odds_for_game(self,
                               home_team: str,
                               away_team: str,
                               odds_df: pd.DataFrame) -> dict:
        """
        Find the moneyline row in odds_df that matches this matchup.
        Returns dict with HOME_MONEYLINE and AWAY_MONEYLINE, or None values.
        """
        empty = {"HOME_MONEYLINE": None, "AWAY_MONEYLINE": None}

        if odds_df is None or odds_df.empty:
            return empty

        home_norm = _normalize_match_key(home_team)
        away_norm = _normalize_match_key(away_team)

        for _, row in odds_df.iterrows():
            rh = _normalize_match_key(str(row.get("HOME_TEAM", "")))
            ra = _normalize_match_key(str(row.get("AWAY_TEAM", "")))

            if rh == home_norm and ra == away_norm:
                return {
                    "HOME_MONEYLINE": row.get("HOME_MONEYLINE"),
                    "AWAY_MONEYLINE": row.get("AWAY_MONEYLINE"),
                }

        logger.warning(f"No odds match found for {away_team} @ {home_team}")
        return empty

    # ------------------------------------------------------------------
    # Single game hybrid prediction
    # ------------------------------------------------------------------

    def hybrid_predict_game(self,
                            home_team: str,
                            away_team: str,
                            odds_df: pd.DataFrame) -> dict | None:
        """
        Full 4-layer hybrid prediction for one game.

        Layer 1 - baseline probability from historical model
        Layer 2 - implied probability from live market odds
        Layer 3 - dynamic weighting
        Layer 4 - final prob, edge, EV, Kelly, recommendation
        """
        logger.debug(f"Processing {away_team} @ {home_team}")

        # --- Layer 1: historical baseline ---
        hist_pred = self.predict_game(home_team, away_team)
        if hist_pred is None:
            logger.error(f"Historical prediction failed for {home_team} vs {away_team}")
            return None

        features = self.create_matchup_features(home_team, away_team)
        if features is None:
            logger.error(f"Feature creation failed for {home_team} vs {away_team}")
            return None

        baseline_home = float(hist_pred["home_win_prob"])
        baseline_away = float(hist_pred["away_win_prob"])

        # --- Layer 2: live market signal ---
        odds = self._resolve_odds_for_game(home_team, away_team, odds_df)
        home_ml = odds["HOME_MONEYLINE"]
        away_ml = odds["AWAY_MONEYLINE"]

        has_odds = home_ml is not None and not pd.isna(home_ml)

        if has_odds:
            implied_home = float(american_odds_to_implied_prob(home_ml))
            implied_away = float(american_odds_to_implied_prob(away_ml))
        else:
            logger.warning(f"No live odds for {away_team} @ {home_team} — market weight zeroed")
            implied_home = baseline_home
            implied_away = baseline_away

        # --- Layer 3: dynamic weighting (computed per side) ---
        w_hist_h, w_mkt_h = _compute_weights(features, baseline_home, implied_home)
        w_hist_a, w_mkt_a = _compute_weights(features, baseline_away, implied_away)

        # --- Layer 4: final probability ---
        raw_home = w_hist_h * baseline_home + w_mkt_h * implied_home
        raw_away = w_hist_a * baseline_away + w_mkt_a * implied_away

        # normalise so home + away = 1.0
        total       = raw_home + raw_away
        final_home  = float(np.clip(raw_home / total, 0.01, 0.99))
        final_away  = float(np.clip(raw_away / total, 0.01, 0.99))

        # edge and EV
        edge_home = final_home - implied_home if has_odds else np.nan
        edge_away = final_away - implied_away if has_odds else np.nan

        ev_home = expected_value(final_home, home_ml) if has_odds else np.nan
        ev_away = expected_value(final_away, away_ml) if has_odds else np.nan

        # Kelly sizing
        kelly_home = _kelly(final_home, home_ml) if has_odds else 0.0
        kelly_away = _kelly(final_away, away_ml) if has_odds else 0.0

        # recommendation — both edge AND EV must clear threshold
        # MARKET EXTREME FILTER: when opposing moneyline exceeds ±500,
        # the market has strong information the model cannot capture.
        def _recommend(edge, ev, kelly, opposing_ml=None):
            if pd.isna(edge) or pd.isna(ev):
                return "PASS"
            if opposing_ml is not None and not pd.isna(opposing_ml):
                if abs(float(opposing_ml)) >= 500:
                    return "PASS"
            if edge >= MIN_EDGE_THRESHOLD and ev > 0 and kelly > 0:
                return "BET"
            return "PASS"

        rec_home = _recommend(edge_home, ev_home, kelly_home, opposing_ml=away_ml)
        rec_away = _recommend(edge_away, ev_away, kelly_away, opposing_ml=home_ml)

        result = {
            # identity
            "home_team"              : home_team,
            "away_team"              : away_team,
            # Layer 1
            "baseline_home"          : round(baseline_home, 4),
            "baseline_away"          : round(baseline_away, 4),
            # Layer 2
            "implied_home"           : round(implied_home,  4),
            "implied_away"           : round(implied_away,  4),
            "home_moneyline"         : home_ml,
            "away_moneyline"         : away_ml,
            # Layer 3
            "w_hist_home"            : round(w_hist_h, 3),
            "w_mkt_home"             : round(w_mkt_h,  3),
            "w_hist_away"            : round(w_hist_a, 3),
            "w_mkt_away"             : round(w_mkt_a,  3),
            # Layer 4
            "final_home"             : round(final_home,  4),
            "final_away"             : round(final_away,  4),
            "edge_home"              : round(edge_home,   4) if not pd.isna(edge_home) else np.nan,
            "edge_away"              : round(edge_away,   4) if not pd.isna(edge_away) else np.nan,
            "ev_home"                : round(ev_home,     4) if not pd.isna(ev_home)   else np.nan,
            "ev_away"                : round(ev_away,     4) if not pd.isna(ev_away)   else np.nan,
            "kelly_home"             : kelly_home,
            "kelly_away"             : kelly_away,
            "recommendation_home"    : rec_home,
            "recommendation_away"    : rec_away,
            "predicted_winner"       : home_team if final_home >= 0.5 else away_team,
            "confidence"             : round(max(final_home, final_away), 4),
        }

        logger.debug(
            f"  Baseline  : home={baseline_home:.3f}  away={baseline_away:.3f}"
        )
        logger.debug(
            f"  Market    : home={implied_home:.3f}  away={implied_away:.3f}"
        )
        logger.debug(
            f"  Weights   : hist={w_hist_h:.2f} / mkt={w_mkt_h:.2f}"
        )
        logger.debug(
            f"  Final     : home={final_home:.3f}  away={final_away:.3f}"
        )
        logger.debug(
            f"  Edge      : home={edge_home:+.3f}  away={edge_away:+.3f}"
        )
        logger.debug(
            f"  EV        : home={ev_home:+.3f}  away={ev_away:+.3f}"
        )
        logger.debug(
            f"  Kelly     : home={kelly_home:.4f}  away={kelly_away:.4f}"
        )
        logger.debug(
            f"  Rec       : home={rec_home}  away={rec_away}"
        )

        return result

    # ------------------------------------------------------------------
    # Batch — all today's games
    # ------------------------------------------------------------------

    def hybrid_predict_today(self) -> pd.DataFrame:
        """
        Run hybrid predictions for every game scheduled today.
        Returns a DataFrame with one row per game.
        """
        games = self.get_todays_games()
        if not games:
            logger.warning("No games found for today")
            return pd.DataFrame()

        logger.debug(f"Found {len(games)} game(s) today — fetching live odds")

        try:
            odds_df = self.odds_fetcher.fetch_live_odds()
        except Exception as exc:
            logger.error(f"Odds fetch failed: {exc}")
            odds_df = pd.DataFrame()

        rows = []
        for game in games:
            result = self.hybrid_predict_game(
                home_team=game["home_team"],
                away_team=game["away_team"],
                odds_df=odds_df,
            )
            if result is None:
                continue

            result["game_id"]          = game.get("game_id", "")
            result["game_time"]        = game.get("game_time", "")
            result["schedule_date_et"] = game.get("schedule_date_et", "")
            rows.append(result)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Summary printer
    # ------------------------------------------------------------------

    @staticmethod
    def print_summary(df: pd.DataFrame) -> None:
        """Print a clean console summary and highlight all BET recommendations."""

        sep = "=" * 72

        print(f"\n{sep}")
        print("  NBA HYBRID PREDICTOR — DAILY SUMMARY")
        print(sep)

        if df.empty:
            print("  No predictions generated.")
            print(sep)
            return

        for _, row in df.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            print(f"\n  {away} @ {home}")
            print(f"  {'─' * 50}")
            print(f"  Predicted winner : {row['predicted_winner']}  ({row['confidence']:.1%})")
            print(f"  Baseline         : home={row['baseline_home']:.3f}  away={row['baseline_away']:.3f}")
            print(f"  Market implied   : home={row['implied_home']:.3f}  away={row['implied_away']:.3f}")
            print(f"  Weights (hist)   : home={row['w_hist_home']:.2f}   away={row['w_hist_away']:.2f}")
            print(f"  Final prob       : home={row['final_home']:.3f}  away={row['final_away']:.3f}")
            print(f"  Edge             : home={row['edge_home']:+.3f}  away={row['edge_away']:+.3f}")
            print(f"  EV               : home={row['ev_home']:+.3f}  away={row['ev_away']:+.3f}")
            print(f"  Kelly            : home={row['kelly_home']:.4f}  away={row['kelly_away']:.4f}")
            print(f"  Moneyline        : home={row['home_moneyline']}  away={row['away_moneyline']}")
            print(f"  Recommendation   : home={row['recommendation_home']}  away={row['recommendation_away']}")

        # betting opportunities block
        bets = df[
            (df["recommendation_home"] == "BET") |
            (df["recommendation_away"] == "BET")
        ]

        print(f"\n{sep}")
        print(f"  BETTING OPPORTUNITIES  ({len(bets)} game(s))")
        print(sep)

        if bets.empty:
            print("  No edges above threshold today.")
        else:
            for _, row in bets.iterrows():
                home = row["home_team"]
                away = row["away_team"]

                if row["recommendation_home"] == "BET":
                    print(
                        f"  BET {home} (HOME)  |  "
                        f"ML {row['home_moneyline']:+.0f}  |  "
                        f"Edge {row['edge_home']:+.3f}  |  "
                        f"EV {row['ev_home']:+.3f}  |  "
                        f"Kelly {row['kelly_home']:.4f}"
                    )

                if row["recommendation_away"] == "BET":
                    print(
                        f"  BET {away} (AWAY)  |  "
                        f"ML {row['away_moneyline']:+.0f}  |  "
                        f"Edge {row['edge_away']:+.3f}  |  "
                        f"EV {row['ev_away']:+.3f}  |  "
                        f"Kelly {row['kelly_away']:.4f}"
                    )

        print(f"\n{sep}\n")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    model_file = config.MODELS_DIR / "nba_model.pkl"

    if not model_file.exists():
        logger.error(f"Model file not found: {model_file}")
        return

    logger.debug("Starting NBA Hybrid Predictor")

    predictor = HybridPredictor(model_file)
    results   = predictor.hybrid_predict_today()

    if results.empty:
        logger.warning("No results generated — exiting")
        return

    HybridPredictor.print_summary(results)

    # save outputs
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    predictions_file = config.RESULTS_DIR / "hybrid_predictions.csv"
    results.to_csv(predictions_file, index=False)
    logger.debug(f"Predictions saved to {predictions_file}")

    et_now = datetime.now(ZoneInfo("America/New_York"))

    summary_file = config.RESULTS_DIR / "hybrid_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as fh:
        fh.write("NBA Hybrid Predictor — Daily Summary\n")
        fh.write("=" * 50 + "\n")
        fh.write(f"Generated : {et_now.strftime('%Y-%m-%d %H:%M:%S ET')}\n")
        fh.write(f"Games     : {len(results)}\n\n")

        for _, row in results.iterrows():
            fh.write(f"{row['away_team']} @ {row['home_team']}\n")
            fh.write(f"  Winner   : {row['predicted_winner']} ({row['confidence']:.1%})\n")
            fh.write(f"  Final    : home={row['final_home']:.3f}  away={row['final_away']:.3f}\n")
            fh.write(f"  Edge     : home={row['edge_home']:+.3f}  away={row['edge_away']:+.3f}\n")
            fh.write(f"  EV       : home={row['ev_home']:+.3f}  away={row['ev_away']:+.3f}\n")
            fh.write(f"  Kelly    : home={row['kelly_home']:.4f}  away={row['kelly_away']:.4f}\n")
            fh.write(f"  Rec      : home={row['recommendation_home']}  away={row['recommendation_away']}\n\n")

    logger.debug(f"Summary saved to {summary_file}")

    # --- Paper trade log ---
    _append_paper_trade_log(results, et_now)


# ---------------------------------------------------------------------------
# Paper trade CSV logger
# ---------------------------------------------------------------------------

_PAPER_TRADE_COLS = [
    "date", "matchup", "side", "pick", "moneyline",
    "edge", "ev", "kelly", "outcome", "pnl",
]


def _append_paper_trade_log(results: pd.DataFrame, run_time: datetime) -> None:
    """Append one row per BET recommendation to paper_trade_log.csv."""
    log_path = config.RESULTS_DIR / "paper_trade_log.csv"
    date_str = run_time.strftime("%Y-%m-%d")

    rows = []
    for _, row in results.iterrows():
        matchup = f"{row['away_team']} @ {row['home_team']}"

        if row["recommendation_home"] == "BET":
            rows.append({
                "date"     : date_str,
                "matchup"  : matchup,
                "side"     : "HOME",
                "pick"     : row["home_team"],
                "moneyline": row["home_moneyline"],
                "edge"     : round(row["edge_home"], 4),
                "ev"       : round(row["ev_home"], 4),
                "kelly"    : row["kelly_home"],
                "outcome"  : "",
                "pnl"      : "",
            })

        if row["recommendation_away"] == "BET":
            rows.append({
                "date"     : date_str,
                "matchup"  : matchup,
                "side"     : "AWAY",
                "pick"     : row["away_team"],
                "moneyline": row["away_moneyline"],
                "edge"     : round(row["edge_away"], 4),
                "ev"       : round(row["ev_away"], 4),
                "kelly"    : row["kelly_away"],
                "outcome"  : "",
                "pnl"      : "",
            })

    if not rows:
        logger.debug("No BET recommendations — nothing appended to paper trade log")
        return

    new_df = pd.DataFrame(rows, columns=_PAPER_TRADE_COLS)

    write_header = not log_path.exists()
    new_df.to_csv(log_path, mode="a", header=write_header, index=False)

    total = 0
    if log_path.exists():
        total = sum(1 for _ in open(log_path, encoding="utf-8")) - 1

    print(f"\n  Paper trade: {len(rows)} BET(s) logged  (total: {total})")
    print(f"  Log file: {log_path}\n")


if __name__ == "__main__":
    main()