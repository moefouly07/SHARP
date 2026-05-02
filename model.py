# model.py
"""
AI Prediction Model
-------------------
⏱️ Runtime: 5-15 minutes
📦 Inputs: data/features.csv
📦 Outputs: models/nba_model.pkl

Usage:
    python model.py
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, classification_report
import xgboost as xgb
import lightgbm as lgb
import config

class NBAPredictor:
    """NBA game prediction model"""
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.best_model_name = None
        
    def _get_base_models(self):
        """Create base models"""
        return {
            'XGBoost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                random_state=42
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        }
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Select features
        feature_cols = []
        
        # Basic features
        feature_cols.extend(config.BASIC_FEATURES)
        
        # Rolling features
        for stat in config.ROLLING_FEATURES:
            for window in config.ROLLING_WINDOWS:
                for side in ['HOME', 'AWAY']:
                    col = f'{stat}_ROLL_{window}_{side}'
                    if col in df.columns:
                        feature_cols.append(col)
        
        # Verify all required columns
        available_features = [col for col in feature_cols if col in df.columns]
        
        print(f"Number of features: {len(available_features)}")
        
        X = df[available_features].copy()
        y = df['HOME_WIN'].copy()
        
        return X, y, available_features
    
    def train(self, X_train, y_train):
        """Train all models"""
        print("\nStarting model training...\n")
        
        # Save feature names
        self.feature_names = X_train.columns.tolist()
        
        # Scale training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Create base models
        base_models = self._get_base_models()
        
        # Train and evaluate
        results = {}
        
        for name, model in base_models.items():
            print(f"Training {name}...")
            
            # Cross-validation
            tscv = TimeSeriesSplit(n_splits=config.CV_FOLDS)
            
            # Train model
            if name == 'LogisticRegression':
                model.fit(X_train_scaled, y_train)
                cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                           cv=tscv, scoring='accuracy')
            else:
                model.fit(X_train, y_train)
                cv_scores = cross_val_score(model, X_train, y_train, 
                                           cv=tscv, scoring='accuracy')
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"   + CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        self.models = results
        
        # Select best model
        self.best_model_name = max(results, key=lambda x: results[x]['cv_mean'])
        print(f"\nBest model: {self.best_model_name}")
        
        return self
    
    def evaluate(self, X_test, y_test):
        """Evaluate models on test data"""
        print("\nEvaluating models on test data...\n")
        
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            # Predictions
            if name == 'LogisticRegression':
                y_pred = model.predict(X_test_scaled)
                y_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            logloss = log_loss(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            
            results[name] = {
                'accuracy': acc,
                'log_loss': logloss,
                'auc': auc
            }
            
            print(f"{name}:")
            print(f"   Accuracy: {acc:.4f}")
            print(f"   Log Loss: {logloss:.4f}")
            print(f"   AUC: {auc:.4f}\n")
        
        return results
    
    def predict_proba(self, X):
        """Predict win probability (robust to missing features)"""
        if self.best_model_name is None:
            raise ValueError("Model must be trained first")
        
        # Make a copy to avoid modifying original
        X = X.copy()
        
        # Add missing features automatically
        for col in self.feature_names:
            if col not in X.columns:
                if col == 'HOME_COURT':
                    X[col] = 1
                else:
                    X[col] = 0
        
        # Keep only expected columns in correct order
        X = X[self.feature_names]
        
        model = self.models[self.best_model_name]['model']
        
        if self.best_model_name == 'LogisticRegression':
            X = self.scaler.transform(X)
        
        return model.predict_proba(X)[:, 1]
    
    def save_model(self, filepath):
        """Save model"""
        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        """Load model from file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        predictor = cls()
        predictor.models = model_data['models']
        predictor.scaler = model_data['scaler']
        predictor.feature_names = model_data['feature_names']
        predictor.best_model_name = model_data['best_model_name']
        
        return predictor

# Direct execution
if __name__ == "__main__":
    print(" Starting AI model training...\n")
    
    # Load data
    features_file = config.DATA_DIR / 'features.csv'
    
    if not features_file.exists():
        print(f"[ERR] File {features_file} not found!")
        print("[WARN] Must run feature_engineer.py first")
        exit(1)
    
    df = pd.read_csv(features_file)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    print(f"Loaded {len(df)} games\n")
    
    # Prepare data
    predictor = NBAPredictor()
    X, y, feature_names = predictor.prepare_features(df)
    
    # Split data (80% train, 20% test)
    split_idx = int(len(df) * config.TRAIN_TEST_SPLIT)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training data: {len(X_train)} games")
    print(f"Test data: {len(X_test)} games")
    
    # Train
    predictor.train(X_train, y_train)
    
    # Evaluate
    results = predictor.evaluate(X_test, y_test)
    
    # Save model
    model_file = config.MODELS_DIR / 'nba_model.pkl'
    predictor.save_model(model_file)
    
    print("\n" + "="*50)
    print("[OK] Training completed successfully!")
    print("="*50)