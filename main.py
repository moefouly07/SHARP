# main.py
"""
Main script - Run complete system
---------------------------------
⏱️ Runtime: 30-60 minutes (first time)
📦 Runs all stages in order

Usage:
    python main.py [--skip-fetch] [--skip-train] [--predict-only]
"""

import argparse
from pathlib import Path
import sys
from datetime import datetime

import config
from data_fetcher import NBADataFetcher
from feature_engineer import FeatureEngineer
from model import NBAPredictor
from backtester import BacktestEngine
from predictor import LivePredictor

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def main(args):
    """Main function"""
    
    print_header(" NBA Game Prediction System - Full Version")
    print(f" Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ========== Stage 1/5: Data Fetch ==========
    if not args.skip_fetch:
        print_header("Stage 1/5: Fetch Data from NBA API")
        
        raw_file = config.DATA_DIR / 'raw_games.csv'
        
        if raw_file.exists() and not args.force:
            print(f"[OK] Data already exists: {raw_file}")
            user_input = input("Do you want to re-fetch data? (y/n): ")
            if user_input.lower() != 'y':
                print(">> Skipping data fetch")
            else:
                fetcher = NBADataFetcher()
                fetcher.fetch_all_seasons()
        else:
            fetcher = NBADataFetcher()
            fetcher.fetch_all_seasons()
    
    # ========== Stage 2/5: Feature Engineering ==========
    if not args.skip_features:
        print_header("Stage 2/5: Feature Engineering")
        
        import pandas as pd
        raw_file = config.DATA_DIR / 'raw_games.csv'
        features_file = config.DATA_DIR / 'features.csv'
        
        if not raw_file.exists():
            print("[ERR] Raw data file not found!")
            return
        
        games_df = pd.read_csv(raw_file)
        games_df['GAME_DATE'] = pd.to_datetime(games_df['GAME_DATE'])
        
        engineer = FeatureEngineer()
        featured_df = engineer.create_features(games_df)
        
        featured_df.to_csv(features_file, index=False)
        print(f"[OK] Features saved: {features_file}")
    
    # ========== Stage 3/5: Model Training ==========
    if not args.skip_train:
        print_header("Stage 3/5: AI Model Training")
        
        import pandas as pd
        features_file = config.DATA_DIR / 'features.csv'
        model_file = config.MODELS_DIR / 'nba_model.pkl'
        
        if not features_file.exists():
            print("[ERR] Features file not found!")
            return
        
        df = pd.read_csv(features_file)
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
        
        predictor = NBAPredictor()
        X, y, feature_names = predictor.prepare_features(df)
        
        split_idx = int(len(df) * config.TRAIN_TEST_SPLIT)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        predictor.train(X_train, y_train)
        predictor.evaluate(X_test, y_test)
        predictor.save_model(model_file)
        
        print(f"[OK] Model saved: {model_file}")
    
    # ========== Stage 4/5: Historical Testing ==========
    if not args.skip_backtest:
        print_header("Stage 4/5: Historical Performance Testing")
        
        import pandas as pd
        features_file = config.DATA_DIR / 'features.csv'
        model_file = config.MODELS_DIR / 'nba_model.pkl'
        
        if not model_file.exists():
            print("[ERR] Model not found!")
            return
        
        df = pd.read_csv(features_file)
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
        
        model = NBAPredictor.load_model(model_file)
        backtester = BacktestEngine(model)
        
        metrics, betting_stats, bet_history = backtester.evaluate_full_test_set(df)
        
        if bet_history is not None:
            backtester.plot_results(bet_history)
            
            bet_file = config.RESULTS_DIR / 'bet_history.csv'
            bet_history.to_csv(bet_file, index=False)
            print(f"[OK] Test results saved: {bet_file}")
    
    # ========== Stage 5/5: Live Predictions ==========
    if args.predict or args.predict_only:
        print_header("Stage 5/5: Live Game Predictions")
        
        model_file = config.MODELS_DIR / 'nba_model.pkl'
        
        if not model_file.exists():
            print("[ERR] Model not found!")
            return
        
        live_predictor = LivePredictor(model_file)
        predictions = live_predictor.predict_all_today()
        
        if predictions:
            live_predictor.generate_betting_recommendations(predictions)
            
            import pandas as pd
            pred_df = pd.DataFrame(predictions)
            output_file = config.RESULTS_DIR / f'predictions_{datetime.now().strftime("%Y%m%d")}.csv'
            pred_df.to_csv(output_file, index=False)
            print(f"[OK] Predictions saved: {output_file}")
    
    # ========== Completion ==========
    print_header("[OK] Execution completed successfully!")
    print(f" End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n Generated files:")
    print(f"   - Data: {config.DATA_DIR}")
    print(f"   - Models: {config.MODELS_DIR}")
    print(f"   - Results: {config.RESULTS_DIR}")
    print("\n For daily predictions, run: python predictor.py")
    print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='NBA Game Prediction System')
    
    parser.add_argument('--skip-fetch', action='store_true',
                       help='Skip data fetching')
    parser.add_argument('--skip-features', action='store_true',
                       help='Skip feature engineering')
    parser.add_argument('--skip-train', action='store_true',
                       help='Skip model training')
    parser.add_argument('--skip-backtest', action='store_true',
                       help='Skip historical testing')
    parser.add_argument('--predict', action='store_true',
                       help='Run live predictions')
    parser.add_argument('--predict-only', action='store_true',
                       help='Predictions only (skip other stages)')
    parser.add_argument('--force', action='store_true',
                       help='Force restart everything')
    
    args = parser.parse_args()
    
    # If predict-only, skip everything else
    if args.predict_only:
        args.skip_fetch = True
        args.skip_features = True
        args.skip_train = True
        args.skip_backtest = True
        args.predict = True
    
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\n[WARN] Program stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n[ERR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)