# data_fetcher.py
"""
Fetch NBA data from NBA API
--------------------------
⏱️ Runtime: 10-30 minutes depending on number of seasons
📦 Outputs: CSV files in data/ folder

Usage:
    python data_fetcher.py
"""

import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from nba_api.stats.endpoints import leaguegamefinder
from nba_api.stats.static import teams
from tenacity import retry, wait_exponential, stop_after_attempt
import config

class NBADataFetcher:
    """Fetch game data from NBA API"""
    
    def __init__(self):
        self.delay = config.NBA_API_DELAY
        self.last_request = datetime.now() - timedelta(seconds=self.delay)
        self.teams = teams.get_teams()
        self.team_id_to_abbr = {t['id']: t['abbreviation'] for t in self.teams}
        
    def _rate_limit(self):
        """Control request rate"""
        elapsed = (datetime.now() - self.last_request).total_seconds()
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self.last_request = datetime.now()
    
    @retry(wait=wait_exponential(multiplier=1, min=4, max=10), 
           stop=stop_after_attempt(config.NBA_API_MAX_RETRIES))
    def _make_request(self, endpoint_func, **kwargs):
        """Request with automatic retry"""
        self._rate_limit()
        try:
            result = endpoint_func(**kwargs)
            return result.get_data_frames()[0]
        except Exception as e:
            print(f"[WARN] Request error: {e}")
            raise
    
    def fetch_season_games(self, season):
        """Fetch all games for a specific season"""
        print(f" Fetching season {season} data...")
        
        try:
            # Fetch games
            gamefinder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                season_type_nullable='Regular Season',
                league_id_nullable='00'
            )
            self._rate_limit()
            
            games = gamefinder.get_data_frames()[0]
            
            # Clean data
            games = games.sort_values('GAME_DATE')
            games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
            
            # Each game appears twice (once for each team)
            # Keep only one row
            games['IS_HOME'] = games['MATCHUP'].str.contains('vs.').astype(int)
            
            # Separate home and away team data
            home_games = games[games['IS_HOME'] == 1].copy()
            away_games = games[games['IS_HOME'] == 0].copy()
            
            # Merge data
            home_games = home_games.add_suffix('_HOME')
            away_games = away_games.add_suffix('_AWAY')
            
            # Merge on GAME_ID
            merged = pd.merge(
                home_games,
                away_games,
                left_on='GAME_ID_HOME',
                right_on='GAME_ID_AWAY',
                suffixes=('', '_DROP')
            )
            
            # Select important columns
            final_cols = {
                'GAME_ID_HOME': 'GAME_ID',
                'GAME_DATE_HOME': 'GAME_DATE',
                'TEAM_ID_HOME': 'TEAM_ID_HOME',
                'TEAM_ID_AWAY': 'TEAM_ID_AWAY',
                'TEAM_ABBREVIATION_HOME': 'TEAM_HOME',
                'TEAM_ABBREVIATION_AWAY': 'TEAM_AWAY',
                'PTS_HOME': 'PTS_HOME',
                'PTS_AWAY': 'PTS_AWAY',
                'FG_PCT_HOME': 'FG_PCT_HOME',
                'FG_PCT_AWAY': 'FG_PCT_AWAY',
                'FG3_PCT_HOME': 'FG3_PCT_HOME',
                'FG3_PCT_AWAY': 'FG3_PCT_AWAY',
                'FT_PCT_HOME': 'FT_PCT_HOME',
                'FT_PCT_AWAY': 'FT_PCT_AWAY',
                'REB_HOME': 'REB_HOME',
                'REB_AWAY': 'REB_AWAY',
                'AST_HOME': 'AST_HOME',
                'AST_AWAY': 'AST_AWAY',
                'TOV_HOME': 'TOV_HOME',
                'TOV_AWAY': 'TOV_AWAY',
                'PLUS_MINUS_HOME': 'PLUS_MINUS_HOME',
                'PLUS_MINUS_AWAY': 'PLUS_MINUS_AWAY'
            }
            
            final_df = merged.rename(columns=final_cols)[list(final_cols.values())]
            
            # Add result column
            final_df['HOME_WIN'] = (final_df['PTS_HOME'] > final_df['PTS_AWAY']).astype(int)
            final_df['SEASON'] = season
            
            print(f"[OK] Fetched {len(final_df)} games from season {season}")
            return final_df
            
        except Exception as e:
            print(f"[ERR] Failed to fetch season {season} data: {e}")
            return pd.DataFrame()
    
    def fetch_all_seasons(self, seasons=None):
        """Fetch data for multiple seasons"""
        if seasons is None:
            seasons = config.SEASONS
        
        all_games = []
        for season in seasons:
            season_data = self.fetch_season_games(season)
            if not season_data.empty:
                all_games.append(season_data)
            time.sleep(2)  # Rest between seasons
        
        if all_games:
            combined = pd.concat(all_games, ignore_index=True)
            combined = combined.sort_values('GAME_DATE').reset_index(drop=True)
            
            # Save data
            output_file = config.DATA_DIR / 'raw_games.csv'
            combined.to_csv(output_file, index=False)
            print(f"\n Saved {len(combined)} games to {output_file}")
            
            return combined
        else:
            print("[ERR] No data was fetched")
            return pd.DataFrame()

# Direct execution
if __name__ == "__main__":
    print(" Starting NBA data fetch...\n")
    print(" This process may take 10-30 minutes")
    print(" Go get some coffee!\n")
    
    fetcher = NBADataFetcher()
    games_df = fetcher.fetch_all_seasons()
    
    if not games_df.empty:
        print("\n" + "="*50)
        print(" Data Summary:")
        print("="*50)
        print(f"Total games: {len(games_df)}")
        print(f"Time range: {games_df['GAME_DATE'].min()} -> {games_df['GAME_DATE'].max()}")
        print(f"Number of teams: {games_df['TEAM_HOME'].nunique()}")
        print("\nSample data:")
        print(games_df[['GAME_DATE', 'TEAM_HOME', 'TEAM_AWAY', 'PTS_HOME', 'PTS_AWAY']].head(10))
    else:
        print("\n[ERR] Data fetch failed")