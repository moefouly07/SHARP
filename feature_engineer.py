# feature_engineer.py (FIXED v3 - Zero Leakage)
"""
Feature Engineering — AUDITED & LEAKAGE-FREE VERSION (v3)
----------------------------------------------------------
Fixes from v2:
    - league_averages now computed from training portion only
    - Accepts train_size parameter to prevent test leakage
    
Runtime: 3-7 minutes
Inputs : data/raw_games.csv
Outputs: data/features.csv
"""

import pandas as pd
import numpy as np
import logging
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Create features from raw NBA game data — zero data leakage."""

    def __init__(self):
        self.elo_ratings = {}

    def convert_numeric_columns(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Cast known numeric columns from object/string to float."""
        print("Converting numeric columns to proper types...")

        numeric_columns = [
            'PTS_HOME', 'PTS_AWAY',
            'FG_PCT_HOME', 'FG_PCT_AWAY',
            'FG3_PCT_HOME', 'FG3_PCT_AWAY',
            'FT_PCT_HOME', 'FT_PCT_AWAY',
            'REB_HOME', 'REB_AWAY',
            'AST_HOME', 'AST_AWAY',
            'STL_HOME', 'STL_AWAY',
            'BLK_HOME', 'BLK_AWAY',
            'TOV_HOME', 'TOV_AWAY',
            'PLUS_MINUS_HOME', 'PLUS_MINUS_AWAY',
            'DAYS_REST_HOME', 'DAYS_REST_AWAY',
        ]

        existing = [c for c in numeric_columns if c in games_df.columns]
        for col in existing:
            games_df[col] = pd.to_numeric(games_df[col], errors='coerce')

        missing_stat_cols = [
            'STL_HOME', 'STL_AWAY', 'BLK_HOME', 'BLK_AWAY',
            'OREB_HOME', 'OREB_AWAY', 'DREB_HOME', 'DREB_AWAY'
        ]
        for col in missing_stat_cols:
            if col not in games_df.columns:
                games_df[col] = np.nan

        print("\n Data Types After Conversion:")
        print(games_df[existing].dtypes)
        print()
        return games_df

    def calculate_rest_days(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate days rest and back-to-back flag for each team."""
        print("Calculating rest days...")

        games_df = games_df.sort_values('GAME_DATE').copy()

        all_team_games = []
        for team_col, team_id_col in [
            ('TEAM_HOME', 'TEAM_ID_HOME'),
            ('TEAM_AWAY', 'TEAM_ID_AWAY'),
        ]:
            tg = games_df[['GAME_ID', 'GAME_DATE', team_col, team_id_col]].copy()
            tg.columns = ['GAME_ID', 'GAME_DATE', 'TEAM', 'TEAM_ID']
            all_team_games.append(tg)

        team_schedule = (
            pd.concat(all_team_games)
            .sort_values(['TEAM_ID', 'GAME_DATE'])
        )

        team_schedule['DAYS_REST'] = (
            team_schedule.groupby('TEAM_ID')['GAME_DATE']
            .diff()
            .dt.days
            .fillna(3)
        )
        team_schedule['BACK_TO_BACK'] = (
            team_schedule['DAYS_REST'] <= 1
        ).astype(int)

        games_df = games_df.merge(
            team_schedule[['GAME_ID', 'TEAM', 'DAYS_REST', 'BACK_TO_BACK']],
            left_on=['GAME_ID', 'TEAM_HOME'],
            right_on=['GAME_ID', 'TEAM'],
            how='left',
        ).drop('TEAM', axis=1)
        games_df = games_df.rename(columns={
            'DAYS_REST': 'DAYS_REST_HOME',
            'BACK_TO_BACK': 'BACK_TO_BACK_HOME',
        })

        games_df = games_df.merge(
            team_schedule[['GAME_ID', 'TEAM', 'DAYS_REST', 'BACK_TO_BACK']],
            left_on=['GAME_ID', 'TEAM_AWAY'],
            right_on=['GAME_ID', 'TEAM'],
            how='left',
        ).drop('TEAM', axis=1)
        games_df = games_df.rename(columns={
            'DAYS_REST': 'DAYS_REST_AWAY',
            'BACK_TO_BACK': 'BACK_TO_BACK_AWAY',
        })

        return games_df

    def calculate_rolling_averages(
        self,
        games_df: pd.DataFrame,
        windows: list = None,
        train_size: int = None,
    ) -> pd.DataFrame:
        """
        Compute rolling averages using ONLY completed past games.
        
        CRITICAL FIX:
            - league_averages computed from training portion only (train_size)
            - If train_size is None, uses all data (for final training)
        """
        if windows is None:
            windows = config.ROLLING_WINDOWS

        print(f"Calculating rolling averages (windows: {windows}) — leakage-free mode...")

        games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True).copy()

        available_stats = []
        for stat in config.ROLLING_FEATURES:
            if f'{stat}_HOME' in games_df.columns and f'{stat}_AWAY' in games_df.columns:
                available_stats.append(stat)
            else:
                logger.warning(f"Stat '{stat}' not found in data — skipping rolling features for it.")

        if len(available_stats) == 0:
            logger.error("No rolling stats available! Check config.ROLLING_FEATURES vs data columns.")
            return games_df

        print(f"  → Using {len(available_stats)} stats: {available_stats}")

        roll_col_names = []
        for stat in available_stats:
            for w in windows:
                roll_col_names.append(f'{stat}_ROLL_{w}_HOME')
                roll_col_names.append(f'{stat}_ROLL_{w}_AWAY')

        for col in roll_col_names:
            games_df[col] = np.nan

        # CRITICAL FIX: Compute league averages from TRAINING portion only
        league_averages = {}
        for stat in available_stats:
            home_col = f'{stat}_HOME'
            away_col = f'{stat}_AWAY'
            
            if train_size is not None:
                # Use only training games
                train_df = games_df.iloc[:train_size]
                all_vals = pd.concat([train_df[home_col], train_df[away_col]]).dropna()
            else:
                # Final training mode - use all available data up to current point
                all_vals = pd.concat([games_df[home_col], games_df[away_col]]).dropna()
            
            league_averages[stat] = float(all_vals.mean()) if len(all_vals) > 0 else 0.0
            logger.info(f"  → League avg for {stat}: {league_averages[stat]:.4f}")

        team_history: dict[str, list] = {}

        for idx, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            for team, suffix in [(home_team, 'HOME'), (away_team, 'AWAY')]:
                history = team_history.get(team, [])
                n_past = len(history)

                for stat in available_stats:
                    for w in windows:
                        col_name = f'{stat}_ROLL_{w}_{suffix}'
                        if n_past == 0:
                            games_df.at[idx, col_name] = league_averages[stat]
                        else:
                            window_slice = history[-w:]
                            vals = [g[stat] for g in window_slice
                                    if g.get(stat) is not None
                                    and not np.isnan(g[stat])]
                            if len(vals) == 0:
                                games_df.at[idx, col_name] = league_averages[stat]
                            else:
                                games_df.at[idx, col_name] = float(np.mean(vals))

            for team, suffix in [(home_team, 'HOME'), (away_team, 'AWAY')]:
                game_record = {}
                for stat in available_stats:
                    val = row.get(f'{stat}_{suffix}', np.nan)
                    game_record[stat] = val if pd.notna(val) else league_averages[stat]

                if team not in team_history:
                    team_history[team] = []
                team_history[team].append(game_record)

        logger.info("Rolling averages complete — %d new columns added.", len(roll_col_names))
        return games_df

    def calculate_elo_ratings(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Compute ELO ratings chronologically."""
        print("Calculating Elo ratings...")

        games_df = games_df.sort_values('GAME_DATE').copy()

        all_teams = (
            set(games_df['TEAM_HOME'].unique())
            | set(games_df['TEAM_AWAY'].unique())
        )
        self.elo_ratings = {t: config.ELO_INITIAL for t in all_teams}

        elo_home_list = []
        elo_away_list = []

        for _, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            elo_home = self.elo_ratings[home_team]
            elo_away = self.elo_ratings[away_team]
            elo_home_list.append(elo_home)
            elo_away_list.append(elo_away)

            elo_diff = elo_home + config.HOME_COURT_ADVANTAGE - elo_away
            expected_home = 1 / (1 + 10 ** (-elo_diff / 400))

            actual_home = 1 if row['PTS_HOME'] > row['PTS_AWAY'] else 0

            point_diff = abs(row['PTS_HOME'] - row['PTS_AWAY'])
            multiplier = (
                np.log(point_diff + 1) * 2.2
                / (abs(elo_diff) * 0.001 + 2.2)
            )
            k = config.ELO_K_FACTOR * multiplier

            self.elo_ratings[home_team] += k * (actual_home - expected_home)
            self.elo_ratings[away_team] += k * (
                (1 - actual_home) - (1 - expected_home)
            )

        games_df['ELO_HOME'] = elo_home_list
        games_df['ELO_AWAY'] = elo_away_list
        games_df['ELO_DIFF'] = games_df['ELO_HOME'] - games_df['ELO_AWAY']

        return games_df

    def calculate_lineup_stability(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Estimate lineup stability from FG% variance."""
        print("Calculating lineup stability...")

        games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True).copy()

        games_df['LINEUP_STABILITY_HOME'] = 1.0
        games_df['LINEUP_STABILITY_AWAY'] = 1.0

        team_fg_history: dict[str, list] = {}

        STABILITY_WINDOW = 5

        for idx, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            for team, suffix, result_col in [
                (home_team, 'HOME', 'LINEUP_STABILITY_HOME'),
                (away_team, 'AWAY', 'LINEUP_STABILITY_AWAY'),
            ]:
                history = team_fg_history.get(team, [])
                window = history[-STABILITY_WINDOW:]

                if len(window) < 2:
                    stability = 1.0
                else:
                    std_fg = float(np.std(window, ddof=1))
                    stability = float(np.clip(1.0 - (std_fg / 0.05), 0.0, 1.0))

                games_df.at[idx, result_col] = stability

            home_fg = row.get('FG_PCT_HOME', np.nan)
            away_fg = row.get('FG_PCT_AWAY', np.nan)

            if team_fg_history.get(home_team) is None:
                team_fg_history[home_team] = []
            if pd.notna(home_fg):
                team_fg_history[home_team].append(float(home_fg))

            if team_fg_history.get(away_team) is None:
                team_fg_history[away_team] = []
            if pd.notna(away_fg):
                team_fg_history[away_team].append(float(away_fg))

        logger.info("Lineup stability complete.")
        return games_df

    def calculate_team_momentum(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Compute win-rate momentum over past 5 games."""
        print("Calculating team momentum...")

        games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True).copy()

        games_df['MOMENTUM_HOME'] = 0.5
        games_df['MOMENTUM_AWAY'] = 0.5

        team_win_history: dict[str, list] = {}

        MOMENTUM_WINDOW = 5

        for idx, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            for team, result_col in [
                (home_team, 'MOMENTUM_HOME'),
                (away_team, 'MOMENTUM_AWAY'),
            ]:
                history = team_win_history.get(team, [])
                window = history[-MOMENTUM_WINDOW:]

                if len(window) == 0:
                    momentum = 0.5
                else:
                    momentum = float(np.mean(window))

                games_df.at[idx, result_col] = momentum

            home_won = int(row['PTS_HOME'] > row['PTS_AWAY'])

            if home_team not in team_win_history:
                team_win_history[home_team] = []
            if away_team not in team_win_history:
                team_win_history[away_team] = []

            team_win_history[home_team].append(home_won)
            team_win_history[away_team].append(1 - home_won)

        print("Momentum factors added")
        print(f"Columns after step: {len(games_df.columns)}")
        return games_df

    def calculate_psychological_factors(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Compute motivation score from win-rate over last 10 games."""
        print("Calculating psychological factors...")

        games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True).copy()

        games_df['PSYCHOLOGY_HOME'] = 1.0
        games_df['PSYCHOLOGY_AWAY'] = 1.0

        team_win_history: dict[str, list] = {}

        PSYCH_WINDOW = 10

        for idx, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            for team, result_col in [
                (home_team, 'PSYCHOLOGY_HOME'),
                (away_team, 'PSYCHOLOGY_AWAY'),
            ]:
                history = team_win_history.get(team, [])
                window = history[-PSYCH_WINDOW:]

                if len(window) == 0:
                    win_rate = 0.5
                else:
                    win_rate = float(np.mean(window))

                motivation = 0.85 + (win_rate * 0.30)
                games_df.at[idx, result_col] = motivation

            home_won = int(row['PTS_HOME'] > row['PTS_AWAY'])

            if home_team not in team_win_history:
                team_win_history[home_team] = []
            if away_team not in team_win_history:
                team_win_history[away_team] = []

            team_win_history[home_team].append(home_won)
            team_win_history[away_team].append(1 - home_won)

        print("Psychology factors added")
        print(f"Columns after step: {len(games_df.columns)}")
        return games_df

    def calculate_injury_impact(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Estimate injury impact from scoring-drop in recent games."""
        print("Calculating injury impact factors...")

        games_df = games_df.sort_values('GAME_DATE').reset_index(drop=True).copy()

        games_df['INJURY_IMPACT_HOME'] = 1.0
        games_df['INJURY_IMPACT_AWAY'] = 1.0

        team_pts_history: dict[str, list] = {}

        for idx, row in games_df.iterrows():
            home_team = row['TEAM_HOME']
            away_team = row['TEAM_AWAY']

            for team, pts_suffix, result_col in [
                (home_team, 'PTS_HOME', 'INJURY_IMPACT_HOME'),
                (away_team, 'PTS_AWAY', 'INJURY_IMPACT_AWAY'),
            ]:
                history = team_pts_history.get(team, [])

                if len(history) < 4:
                    injury_factor = 1.0
                else:
                    recent_avg = float(np.mean(history[-2:]))
                    prior_avg = float(np.mean(history[-4:-2]))

                    if prior_avg > 0:
                        drop_rate = 1.0 - (recent_avg / prior_avg)
                        injury_factor = float(np.clip(
                            1.0 - (drop_rate * 0.3), 0.70, 1.0
                        ))
                    else:
                        injury_factor = 1.0

                games_df.at[idx, result_col] = injury_factor

            home_pts = row.get('PTS_HOME', np.nan)
            away_pts = row.get('PTS_AWAY', np.nan)

            if home_team not in team_pts_history:
                team_pts_history[home_team] = []
            if pd.notna(home_pts):
                team_pts_history[home_team].append(float(home_pts))

            if away_team not in team_pts_history:
                team_pts_history[away_team] = []
            if pd.notna(away_pts):
                team_pts_history[away_team].append(float(away_pts))

        print("Injury impact factors added")
        print(f"Columns after step: {len(games_df.columns)}")
        return games_df

    def add_home_court_advantage(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Add constant home court feature."""
        games_df['HOME_COURT'] = 1
        return games_df

    def create_features(
        self, 
        games_df: pd.DataFrame,
        train_size: int = None
    ) -> pd.DataFrame:
        """
        Run the full leakage-free feature engineering pipeline.
        
        Parameters:
        -----------
        games_df: Raw game data
        train_size: Number of games in training set (for preventing test leakage)
                   If None, treats all data as training (final model training)
        """
        print("\n Starting feature engineering...\n")

        games_df = self.convert_numeric_columns(games_df)

        games_df = self.calculate_rest_days(games_df)
        print(f"Columns after rest days: {len(games_df.columns)}")

        # CRITICAL: Pass train_size to rolling averages
        games_df = self.calculate_rolling_averages(
            games_df, 
            train_size=train_size
        )
        print(f"Columns after rolling averages: {len(games_df.columns)}")

        games_df = self.calculate_elo_ratings(games_df)
        print(f"Columns after Elo ratings: {len(games_df.columns)}")

        games_df = self.calculate_lineup_stability(games_df)
        print(f"Columns after lineup stability: {len(games_df.columns)}")

        print("Calculating team momentum and psychological factors...")
        print(f"Columns before step: {len(games_df.columns)}")
        games_df = self.calculate_team_momentum(games_df)
        games_df = self.calculate_psychological_factors(games_df)

        games_df = self.calculate_injury_impact(games_df)

        games_df = self.add_home_court_advantage(games_df)

        initial_rows = len(games_df)
        
        if 'HOME_WIN' in games_df.columns:
            games_df = games_df.dropna(subset=['HOME_WIN'])
        
        dropped = initial_rows - len(games_df)
        if dropped > 0:
            print(f"[WARN] Dropped {dropped} rows with missing HOME_WIN target")
        else:
            print(f"[OK] No rows dropped — all {initial_rows} games retained")

        print(f"\n[OK] Feature engineering completed — Final rows: {len(games_df)}")

        enforce_numeric = [
            'ELO_HOME', 'ELO_AWAY', 'ELO_DIFF',
            'LINEUP_STABILITY_HOME', 'LINEUP_STABILITY_AWAY',
            'MOMENTUM_HOME', 'MOMENTUM_AWAY',
            'PSYCHOLOGY_HOME', 'PSYCHOLOGY_AWAY',
            'INJURY_IMPACT_HOME', 'INJURY_IMPACT_AWAY',
            'BACK_TO_BACK_HOME', 'BACK_TO_BACK_AWAY',
            'DAYS_REST_HOME', 'DAYS_REST_AWAY',
            'HOME_COURT',
        ]
        for col in enforce_numeric:
            if col in games_df.columns:
                games_df[col] = pd.to_numeric(games_df[col], errors='coerce')

        roll_cols = [c for c in games_df.columns if 'ROLL' in c]
        for col in roll_cols:
            games_df[col] = pd.to_numeric(games_df[col], errors='coerce')

        print("\n[OK] Final dtypes check:")
        print(games_df.dtypes)

        return games_df


if __name__ == "__main__":
    print(" Starting data processing...\n")

    raw_file = config.DATA_DIR / 'raw_games.csv'

    if not raw_file.exists():
        print(f"[ERR] File {raw_file} not found!")
        print("[WARN] Must run data_fetcher.py first")
        exit(1)

    games_df = pd.read_csv(raw_file)
    games_df['GAME_DATE'] = pd.to_datetime(games_df['GAME_DATE'])
    print(f" Loaded {len(games_df)} games\n")

    engineer = FeatureEngineer()
    
    # Final training mode - no train_size limit
    featured_df = engineer.create_features(games_df, train_size=None)

    output_file = config.DATA_DIR / 'features.csv'
    featured_df.to_csv(output_file, index=False)

    print(f"\n Features saved to {output_file}")
    print("\n Sample Features:")
    print(featured_df[[
        'GAME_DATE', 'TEAM_HOME', 'TEAM_AWAY',
        'ELO_HOME', 'ELO_AWAY',
        'DAYS_REST_HOME', 'DAYS_REST_AWAY',
        'HOME_WIN',
    ]].head(10))