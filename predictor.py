# predictor.py
"""
Live Game Predictions
---------------------
Runtime: Instant
Inputs: models/nba_model.pkl + game data
Outputs: Win probabilities, live odds, EV, and recommendations
"""

import os
import time
from datetime import timedelta
from difflib import get_close_matches
from zoneinfo import ZoneInfo
from datetime import datetime

import numpy as np
import pandas as pd

from nba_api.live.nba.endpoints import scoreboard
from nba_api.stats.endpoints import ScoreboardV3
from nba_api.stats.static import teams

import config
from ev_tools import american_odds_to_implied_prob, expected_value
from feature_engineer import FeatureEngineer
from model import NBAPredictor
from odds_fetcher import OddsFetcher, _normalize_match_key


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _commence_time_to_et_date(iso_str):
    """Parse Odds API commence_time (ISO-8601) → YYYY-MM-DD in America/New_York."""
    if iso_str is None or (isinstance(iso_str, float) and pd.isna(iso_str)):
        return None
    try:
        s = str(iso_str).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        return dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OSError):
        return None


# ---------------------------------------------------------------------------
# LivePredictor
# ---------------------------------------------------------------------------

class LivePredictor:
    """Predict live NBA game outcomes with odds and EV."""

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    def __init__(self, model_path):
        self.model    = NBAPredictor.load_model(model_path)
        self.engineer = FeatureEngineer()
        self.teams    = {t["abbreviation"]: t for t in teams.get_teams()}
        self.odds_fetcher = OddsFetcher(api_key=os.getenv("ODDS_API_KEY"))

        # Full-name → tricode lookup
        self._norm_full_to_abbr = {
            _normalize_match_key(t["full_name"]): t["abbreviation"]
            for t in self.teams.values()
        }
        self._norm_full_keys = list(self._norm_full_to_abbr.keys())

        # Nickname → tricode lookup
        self._norm_nickname_to_abbr = {}
        for t in self.teams.values():
            nick = t.get("nickname")
            if not nick:
                continue
            nk = _normalize_match_key(nick)
            if nk and nk not in self._norm_nickname_to_abbr:
                self._norm_nickname_to_abbr[nk] = t["abbreviation"]

        # Edge-case overrides
        self._odds_extra_norm_to_abbr = {
            _normalize_match_key("Philadelphia Sixers"): "PHI",
            _normalize_match_key("LA Clippers"):         "LAC",
        }


        # Historical data — with staleness check
        features_file = config.DATA_DIR / "features.csv"
        if features_file.exists():
            self.historical_data = pd.read_csv(features_file)
            self.historical_data["GAME_DATE"] = pd.to_datetime(
                self.historical_data["GAME_DATE"]
            )

            # Staleness warning
            last_game = self.historical_data["GAME_DATE"].max()
            age_days = (pd.Timestamp.now(tz=None) - last_game).days
            if age_days > 3:
                print(
                    f"[WARN] features.csv is {age_days} days old "
                    f"(last game: {last_game.strftime('%Y-%m-%d')}). "
                    f"Run feature_engineer.py to refresh."
                )

            non_text = [
                c for c in self.historical_data.columns
                if c not in {"GAME_DATE", "TEAM_HOME", "TEAM_AWAY", "GAME_ID", "SEASON"}
            ]
            self.historical_data[non_text] = self.historical_data[non_text].apply(
                pd.to_numeric, errors="coerce"
            )
        else:
            self.historical_data = None
            print("[ERR] No historical data available")

    # ------------------------------------------------------------------
    # Feature alignment
    # ------------------------------------------------------------------

    def align_features_with_model(self, features_df):
        """Align prediction DataFrame to exactly match training columns."""
        expected = self.model.feature_names
        if expected is None:
            return features_df
        for col in expected:
            if col not in features_df.columns:
                features_df[col] = 1 if col == "HOME_COURT" else 0
        return features_df[expected]

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    def get_todays_games(self):
        """
        Return today's NBA games using America/New_York calendar date.
        Falls back to the live scoreboard if ScoreboardV3 fails.
        """
        et        = ZoneInfo("America/New_York")
        game_date = datetime.now(et).date().strftime("%Y-%m-%d")

        try:
            sb      = ScoreboardV3(game_date=game_date)
            payload = sb.nba_response.get_dict()
            board   = payload.get("scoreboard") or {}
            raw     = board.get("games") or []
            if not raw:
                return []

            game_list = []
            for g in raw:
                home = g.get("homeTeam") or {}
                away = g.get("awayTeam") or {}
                ht   = home.get("teamTricode")
                at   = away.get("teamTricode")
                if not ht or not at:
                    continue
                gid = g.get("gameId")
                game_list.append({
                    "game_id"          : str(gid) if gid is not None else "",
                    "home_team"        : ht,
                    "away_team"        : at,
                    "game_time"        : g.get("gameTimeUTC"),
                    "status"           : g.get("gameStatus"),
                    "schedule_date_et" : game_date,
                })
            return game_list

        except Exception as e:
            print(f"Error fetching NBA schedule ({game_date} ET): {e}")
            return self._games_from_live_scoreboard_fallback()

    def _games_from_live_scoreboard_fallback(self):
        """Last-resort fallback using the live scoreboard endpoint."""
        try:
            board = scoreboard.ScoreBoard()
            games = board.games.get_dict()
            if not games:
                return []

            et            = ZoneInfo("America/New_York")
            fallback_date = datetime.now(et).date().strftime("%Y-%m-%d")
            return [
                {
                    "game_id"          : g["gameId"],
                    "home_team"        : g["homeTeam"]["teamTricode"],
                    "away_team"        : g["awayTeam"]["teamTricode"],
                    "game_time"        : g["gameTimeUTC"],
                    "status"           : g["gameStatus"],
                    "schedule_date_et" : fallback_date,
                }
                for g in games
            ]
        except Exception as e:
            print(f"Live scoreboard fallback failed: {e}")
            return []

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_team_recent_stats(self, team_abbr, days_back=60):
        """Return a stat dict for team_abbr covering the last days_back days."""
        if self.historical_data is None:
            return None

        # pd.Timestamp keeps dtype consistent with GAME_DATE (timezone-naive)
        cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(days=days_back)

        home_games = self.historical_data[
            (self.historical_data["TEAM_HOME"] == team_abbr) &
            (self.historical_data["GAME_DATE"] >= cutoff)
        ].copy()

        away_games = self.historical_data[
            (self.historical_data["TEAM_AWAY"] == team_abbr) &
            (self.historical_data["GAME_DATE"] >= cutoff)
        ].copy()

        if home_games.empty and away_games.empty:
            return None

        # Calculate actual rest days from the most recent game
        all_dates = []
        if not home_games.empty:
            all_dates.append(home_games["GAME_DATE"].max())
        if not away_games.empty:
            all_dates.append(away_games["GAME_DATE"].max())

        if all_dates:
            last_game_date = max(all_dates)
            days_rest = (pd.Timestamp.now(tz=None) - last_game_date).days
            days_rest = max(days_rest, 1)  # floor at 1
        else:
            days_rest = 3  # fallback — same as feature_engineer default

        stats = {
            "games_played": len(home_games) + len(away_games),
            "elo_rating"  : self.engineer.elo_ratings.get(
                team_abbr, config.ELO_INITIAL
            ),
            "days_rest"   : days_rest,
            "back_to_back": int(days_rest <= 1),
        }

        # Rolling features — prefer the most recent home row, fill from away
        if not home_games.empty:
            last_home = home_games.iloc[-1]
            for w in config.ROLLING_WINDOWS:
                for stat in config.ROLLING_FEATURES:
                    col = f"{stat}_ROLL_{w}_HOME"
                    if col in last_home.index:
                        stats[f"{stat}_ROLL_{w}"] = last_home[col]

        if not away_games.empty:
            last_away = away_games.iloc[-1]
            for w in config.ROLLING_WINDOWS:
                for stat in config.ROLLING_FEATURES:
                    col = f"{stat}_ROLL_{w}_AWAY"
                    if col in last_away.index:
                        key = f"{stat}_ROLL_{w}"
                        if key not in stats:
                            stats[key] = last_away[col]

        # Aggregate features — momentum, psychology, injury, lineup stability
        def _agg(col_home, col_away, default):
            h = (
                home_games[col_home].dropna()
                if not home_games.empty and col_home in home_games.columns
                else pd.Series(dtype=float)
            )
            a = (
                away_games[col_away].dropna()
                if not away_games.empty and col_away in away_games.columns
                else pd.Series(dtype=float)
            )
            combined = pd.concat([h, a])
            return combined.mean() if not combined.empty else default

        stats["MOMENTUM"]         = _agg("MOMENTUM_HOME",         "MOMENTUM_AWAY",         0.5)
        stats["PSYCHOLOGY"]       = _agg("PSYCHOLOGY_HOME",       "PSYCHOLOGY_AWAY",       0.5)
        stats["INJURY_IMPACT"]    = _agg("INJURY_IMPACT_HOME",    "INJURY_IMPACT_AWAY",    1.0)
        stats["LINEUP_STABILITY"] = _agg("LINEUP_STABILITY_HOME", "LINEUP_STABILITY_AWAY", 0.8)

        return stats

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def create_matchup_features(self, home_team, away_team):
        """Build the full feature dict for one matchup."""
        home_stats = self.get_team_recent_stats(home_team)
        away_stats = self.get_team_recent_stats(away_team)

        if home_stats is None or away_stats is None:
            print(f"Insufficient data for {home_team} vs {away_team}")
            return None

        features = {}

        # Elo
        features["ELO_HOME"] = home_stats.get("elo_rating", config.ELO_INITIAL)
        features["ELO_AWAY"] = away_stats.get("elo_rating", config.ELO_INITIAL)
        features["ELO_DIFF"] = features["ELO_HOME"] - features["ELO_AWAY"]

        # Context — use actual rest days from historical data
        features["HOME_COURT"]        = 1
        features["DAYS_REST_HOME"]     = home_stats.get("days_rest", 2)
        features["DAYS_REST_AWAY"]     = away_stats.get("days_rest", 2)
        features["BACK_TO_BACK_HOME"]  = home_stats.get("back_to_back", 0)
        features["BACK_TO_BACK_AWAY"]  = away_stats.get("back_to_back", 0)

        # Rolling
        for w in config.ROLLING_WINDOWS:
            for stat in config.ROLLING_FEATURES:
                key = f"{stat}_ROLL_{w}"
                features[f"{key}_HOME"] = home_stats.get(key, 0)
                features[f"{key}_AWAY"] = away_stats.get(key, 0)

        # Aggregate
        features["MOMENTUM_HOME"]          = home_stats.get("MOMENTUM",         0.5)
        features["MOMENTUM_AWAY"]          = away_stats.get("MOMENTUM",         0.5)
        features["PSYCHOLOGY_HOME"]        = home_stats.get("PSYCHOLOGY",       0.5)
        features["PSYCHOLOGY_AWAY"]        = away_stats.get("PSYCHOLOGY",       0.5)
        features["INJURY_IMPACT_HOME"]     = home_stats.get("INJURY_IMPACT",    1.0)
        features["INJURY_IMPACT_AWAY"]     = away_stats.get("INJURY_IMPACT",    1.0)
        features["LINEUP_STABILITY_HOME"]  = home_stats.get("LINEUP_STABILITY", 0.8)
        features["LINEUP_STABILITY_AWAY"]  = away_stats.get("LINEUP_STABILITY", 0.8)

        return features

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_game(self, home_team, away_team):
        """Predict a single game and return a result dict."""

        features = self.create_matchup_features(home_team, away_team)
        if features is None:
            return None

        features_df = pd.DataFrame([features])
        features_df = self.align_features_with_model(features_df)

        try:
            home_win_prob = self.model.predict_proba(features_df)[0]
            away_win_prob = 1 - home_win_prob
            spread        = self._prob_to_spread(home_win_prob)

            prediction = {
                "home_team"       : home_team,
                "away_team"       : away_team,
                "home_win_prob"   : home_win_prob,
                "away_win_prob"   : away_win_prob,
                "predicted_winner": home_team if home_win_prob > 0.5 else away_team,
                "confidence"      : max(home_win_prob, away_win_prob),
                "predicted_spread": spread,
            }

            return prediction

        except Exception as e:
            print(f"[ERR] Error during prediction: {e}")
            return None

    def _prob_to_spread(self, win_prob):
        """
        Convert win probability to point spread.
        Range: [-30, +30] — fully utilises the clip boundary.
        """
        if win_prob >= 0.5:
            spread = -30.0 * (win_prob - 0.5) * 2
        else:
            spread = 30.0 * (0.5 - win_prob) * 2
        return float(np.clip(spread, -30, 30))

    # ------------------------------------------------------------------
    # Batch prediction
    # ------------------------------------------------------------------

    def predict_all_today(self):
        """Predict all games scheduled for today."""
        games = self.get_todays_games()

        if not games:
            print("\nNo games today - Using sample matchups\n")
            sample = [("LAL", "GSW"), ("BOS", "MIA"), ("MIL", "PHI")]
            predictions = []
            for home, away in sample:
                pred = self.predict_game(home, away)
                if pred:
                    predictions.append(pred)
                time.sleep(1)
            return predictions

        predictions = []
        for game in games:
            pred = self.predict_game(game["home_team"], game["away_team"])
            if pred:
                pred["game_id"]           = game["game_id"]
                pred["game_time"]         = game["game_time"]
                pred["schedule_date_et"]  = game.get("schedule_date_et")
                predictions.append(pred)
            time.sleep(1)

        return predictions

    # ------------------------------------------------------------------
    # Odds & EV
    # ------------------------------------------------------------------

    def _odds_display_name_to_abbr(self, name):
        """Resolve a bookmaker team name to an NBA tricode."""
        if name is None or (isinstance(name, float) and pd.isna(name)):
            return None
        raw = str(name).strip()
        if not raw:
            return None

        up = raw.upper()
        if up in self.teams:
            return up

        n = _normalize_match_key(name)
        if not n:
            return None

        abbr = (
            self._norm_full_to_abbr.get(n)
            or self._norm_nickname_to_abbr.get(n)
            or self._odds_extra_norm_to_abbr.get(n)
        )
        if abbr:
            return abbr

        close = get_close_matches(n, self._norm_full_keys, n=1, cutoff=0.84)
        return self._norm_full_to_abbr[close[0]] if close else None

    def add_live_odds_and_ev(self, pred_df):
        """Fetch live moneylines, merge onto predictions, compute implied prob, edge, and EV."""
        pred_df = pred_df.copy()
        if pred_df.empty:
            return pred_df

        try:
            odds_df = self.odds_fetcher.fetch_live_odds(
                team_name_resolver=self._odds_display_name_to_abbr
            )
            if odds_df is None:
                odds_df = pd.DataFrame()
        except Exception as e:
            print(f"[WARN] Could not fetch live odds: {e}")
            odds_df = pd.DataFrame()


        nan_cols = [
            "HOME_MONEYLINE", "AWAY_MONEYLINE",
            "HOME_IMPLIED_PROB", "AWAY_IMPLIED_PROB",
            "HOME_EDGE", "AWAY_EDGE",
            "HOME_EV", "AWAY_EV",
        ]
        if odds_df.empty:
            print("[WARN] No odds data available; EV columns set to NaN")
            for col in nan_cols:
                pred_df[col] = np.nan
            return pred_df

        # Map full names → tricodes
        odds_use = odds_df.copy()
        odds_use["HOME_ABBR"] = odds_use["HOME_TEAM"].map(self._odds_display_name_to_abbr)
        odds_use["AWAY_ABBR"] = odds_use["AWAY_TEAM"].map(self._odds_display_name_to_abbr)

        bad = odds_use["HOME_ABBR"].isna() | odds_use["AWAY_ABBR"].isna()
        if bad.any():
            sample = odds_use.loc[bad, ["HOME_TEAM", "AWAY_TEAM"]].drop_duplicates().head(5)
            print(
                f"[WARN] {int(bad.sum())} odds row(s) could not be mapped to NBA tricodes "
                f"(sample: {sample.to_dict('records')})"
            )

        odds_use = (
            odds_use
            .dropna(subset=["HOME_ABBR", "AWAY_ABBR"])
            .drop_duplicates(subset=["HOME_ABBR", "AWAY_ABBR"], keep="first")
        )

        # Filter odds to today's ET date only
        if "schedule_date_et" in pred_df.columns and "COMMENCE_TIME" in odds_use.columns:
            allowed = set(pred_df["schedule_date_et"].dropna().astype(str))
            if allowed:
                et_days  = odds_use["COMMENCE_TIME"].map(_commence_time_to_et_date)
                filtered = odds_use.loc[et_days.isin(allowed)]
                if not filtered.empty:
                    odds_use = filtered
                else:
                    print(
                        f"[WARN] No odds on NBA ET date(s) {allowed}; "
                        "using full odds board for merge"
                    )

        # Normalise merge keys
        pred_merge = pred_df.copy()
        pred_merge["_merge_home"] = pred_merge["home_team"].astype(str).str.strip().str.upper()
        pred_merge["_merge_away"] = pred_merge["away_team"].astype(str).str.strip().str.upper()
        odds_use["HOME_ABBR"]     = odds_use["HOME_ABBR"].astype(str).str.strip().str.upper()
        odds_use["AWAY_ABBR"]     = odds_use["AWAY_ABBR"].astype(str).str.strip().str.upper()

        print("\n[odds merge] Predictions (left) before merge:")
        print(f"  columns={list(pred_merge.columns)}")
        show_pred_cols = [
            c for c in
            ["away_team", "home_team", "_merge_home", "_merge_away",
             "home_win_prob", "schedule_date_et"]
            if c in pred_merge.columns
        ]
        print(pred_merge[show_pred_cols].head(10).to_string())

        print("\n[odds merge] Odds (right) before merge:")
        print(f"  columns={list(odds_use.columns)}")
        show_odds_cols = [
            c for c in
            ["AWAY_ABBR", "HOME_ABBR", "HOME_MONEYLINE", "AWAY_MONEYLINE", "COMMENCE_TIME"]
            if c in odds_use.columns
        ]
        print(odds_use[show_odds_cols].head(10).to_string())

        # Merge
        merged = pred_merge.merge(
            odds_use[["HOME_ABBR", "AWAY_ABBR", "HOME_MONEYLINE", "AWAY_MONEYLINE"]],
            left_on=["_merge_home", "_merge_away"],
            right_on=["HOME_ABBR", "AWAY_ABBR"],
            how="left",
        )
        merged.drop(
            columns=["_merge_home", "_merge_away", "HOME_ABBR", "AWAY_ABBR"],
            inplace=True,
            errors="ignore",
        )

        # Implied probability, edge, EV
        merged["HOME_IMPLIED_PROB"] = merged["HOME_MONEYLINE"].apply(american_odds_to_implied_prob)
        merged["AWAY_IMPLIED_PROB"] = merged["AWAY_MONEYLINE"].apply(american_odds_to_implied_prob)
        merged["HOME_EDGE"]         = merged["home_win_prob"] - merged["HOME_IMPLIED_PROB"]
        merged["AWAY_EDGE"]         = merged["away_win_prob"] - merged["AWAY_IMPLIED_PROB"]
        merged["HOME_EV"]           = merged.apply(
            lambda r: expected_value(r["home_win_prob"], r["HOME_MONEYLINE"]), axis=1
        )
        merged["AWAY_EV"]           = merged.apply(
            lambda r: expected_value(r["away_win_prob"], r["AWAY_MONEYLINE"]), axis=1
        )

        n_ok = int(merged["HOME_MONEYLINE"].notna().sum())
        print(f"Odds/EV: matched moneylines for {n_ok} of {len(merged)} prediction row(s)")
        if n_ok < len(merged):
            print(
                "[WARN] NaN odds usually mean this matchup is not on the current odds feed "
                "(e.g. sample LAL/GSW when those teams are not playing today)."
            )

        return merged

    # ------------------------------------------------------------------
    # Betting recommendations
    # ------------------------------------------------------------------

    def generate_betting_recommendations(self, predictions, min_edge=0.10):
        """
        Generate betting recommendations from live implied probabilities.

        Accepts either a list of prediction dicts (no odds) or a DataFrame
        that already contains HOME_IMPLIED_PROB / AWAY_IMPLIED_PROB columns
        produced by add_live_odds_and_ev.
        """
        print("\n" + "=" * 60)
        print(" Betting Recommendations")
        print("=" * 60)

        recommendations = []

        is_df = isinstance(predictions, pd.DataFrame)
        rows  = predictions.itertuples(index=False) if is_df else predictions

        for pred in rows:

            def _get(key):
                if isinstance(pred, dict):
                    return pred.get(key)
                return getattr(pred, key, None)

            home_prob  = _get("home_win_prob")
            away_prob  = _get("away_win_prob")
            home_imp   = _get("HOME_IMPLIED_PROB")
            away_imp   = _get("AWAY_IMPLIED_PROB")
            home_ev    = _get("HOME_EV")
            away_ev    = _get("AWAY_EV")
            home_team  = _get("home_team")
            away_team  = _get("away_team")
            confidence = _get("confidence")

            # Skip rows without live odds
            if home_imp is None or (isinstance(home_imp, float) and pd.isna(home_imp)):
                continue

            home_edge = home_prob - home_imp
            away_edge = (
                away_prob - away_imp
                if away_prob is not None and away_imp is not None
                and not (isinstance(away_imp, float) and pd.isna(away_imp))
                else None
            )

            for side, edge, ev, pick in [
                ("HOME", home_edge, home_ev, home_team),
                ("AWAY", away_edge, away_ev, away_team),
            ]:
                if edge is None or (isinstance(edge, float) and pd.isna(edge)):
                    continue
                if edge >= min_edge:
                    recommendations.append({
                        "matchup"       : f"{away_team} @ {home_team}",
                        "pick"          : pick,
                        "side"          : side,
                        "edge"          : edge,
                        "ev"            : ev,
                        "confidence"    : confidence,
                        "recommendation": "Strong" if edge >= 0.15 else "Potential",
                    })

        if recommendations:
            print(f"\nFound {len(recommendations)} opportunities:\n")
            for i, rec in enumerate(recommendations, 1):
                ev_str = (
                    f"{rec['ev']:.3f}"
                    if rec["ev"] is not None
                    and not (isinstance(rec["ev"], float) and pd.isna(rec["ev"]))
                    else "N/A"
                )
                print(f"{i}. {rec['matchup']} — {rec['side']}")
                print(f"   Pick       : {rec['pick']}")
                print(f"   Edge       : {rec['edge']:.1%}")
                print(f"   EV         : {ev_str}")
                print(f"   Confidence : {rec['confidence']:.1%}")
                print(f"   {rec['recommendation']}")
                print()
        else:
            print("\nNo valuable betting opportunities today")

        return recommendations


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Live Prediction Engine")

    model_file = config.MODELS_DIR / "nba_model.pkl"

    if not model_file.exists():
        print("Model file not found")
        exit(1)

    predictor   = LivePredictor(model_file)
    predictions = predictor.predict_all_today()

    if predictions:
        pred_df = pd.DataFrame(predictions)
        pred_df = predictor.add_live_odds_and_ev(pred_df)

        print("\nPredictions with Live Odds and EV\n")
        print(
            pred_df[[
                "away_team", "home_team",
                "home_win_prob", "away_win_prob",
                "HOME_MONEYLINE", "AWAY_MONEYLINE",
                "HOME_IMPLIED_PROB", "AWAY_IMPLIED_PROB",
                "HOME_EDGE", "AWAY_EDGE",
                "HOME_EV", "AWAY_EV",
            ]].to_string(index=False)
        )

        # Pass pred_df so recommendations use live implied probabilities
        predictor.generate_betting_recommendations(pred_df, min_edge=0.10)

        output_file = config.RESULTS_DIR / "predictions_with_ev.csv"
        pred_df.to_csv(output_file, index=False)
        print(f"\nSaved to {output_file}")

    else:
        print("No predictions generated")