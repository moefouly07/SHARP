#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHARP Weekly Pipeline - Professional Edition
Faster, cleaner, better.
"""

import os
import sys
import json
import time
import shutil
import logging
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

try:
    from tqdm import tqdm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "tqdm"], 
                   capture_output=True)
    from tqdm import tqdm

# =============================================================================
# CONFIG
# =============================================================================
ROOT = Path(__file__).parent.resolve()
os.chdir(ROOT)

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

WEEK = datetime.now().strftime("%Y-W%W")
TODAY = datetime.now().strftime("%Y-%m-%d")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / f"weekly_{WEEK}.log", encoding="utf-8")],
)
log = logging.getLogger("SHARP")


# =============================================================================
# HELPERS
# =============================================================================
def run_silent(script, timeout=600):
    """Run script, return (success, duration)."""
    if not (ROOT / script).exists():
        return False, 0
    
    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=str(ROOT),
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            encoding="utf-8",
            errors="replace",
        )
        
        # Log full output to file
        if result.stdout:
            log.info(f"{script}:\n{result.stdout}")
        if result.stderr and result.returncode != 0:
            log.error(f"{script} error:\n{result.stderr}")
        
        return result.returncode == 0, time.time() - start
        
    except subprocess.TimeoutExpired:
        log.error(f"{script} timeout")
        return False, time.time() - start
    except Exception as e:
        log.error(f"{script}: {e}")
        return False, time.time() - start


def task(name, func):
    """Execute a task with clean status output."""
    sys.stdout.write(f"  ⏳ {name}...")
    sys.stdout.flush()
    
    start = time.time()
    try:
        success = func()
        duration = time.time() - start
        icon = "✓" if success else "✗"
        status = f"{duration:.1f}s"
        
        # Clear line and rewrite
        sys.stdout.write(f"\r  {icon} {name:.<50} {status}\n")
        sys.stdout.flush()
        
        return success
    except Exception as e:
        duration = time.time() - start
        sys.stdout.write(f"\r  ✗ {name:.<50} ERROR ({duration:.1f}s)\n")
        log.error(f"{name}: {e}")
        return False


# =============================================================================
# TASKS
# =============================================================================
def backup_models():
    """Quick model backup."""
    backup_dir = ROOT / "backups" / f"models_{WEEK}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    models_dir = ROOT / "models"
    if models_dir.exists():
        for f in models_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, backup_dir / f.name)
    
    # Cleanup old backups
    for old in sorted((ROOT / "backups").glob("models_*"))[:-4]:
        shutil.rmtree(old, ignore_errors=True)
    
    return True


def fetch_data():
    success, _ = run_silent("data_fetcher.py", timeout=600)
    return success


def engineer_features():
    success, _ = run_silent("feature_engineer.py", timeout=900)
    return success


def retrain_model():
    success, _ = run_silent("model.py", timeout=3600)
    return success


def backtest():
    success, _ = run_silent("backtester.py", timeout=1800)
    return success  # Non-critical


def cleanup():
    """Fast cleanup."""
    for cache in ROOT.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    for pyc in ROOT.rglob("*.pyc"):
        pyc.unlink(missing_ok=True)
    
    # Old logs
    cutoff = datetime.now() - timedelta(days=30)
    for log_file in LOG_DIR.glob("*.log"):
        try:
            if datetime.fromtimestamp(log_file.stat().st_mtime) < cutoff:
                log_file.unlink()
        except:
            pass
    
    return True


def save_report():
    """Minimal report."""
    report_dir = ROOT / "results" / "weekly_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    
    report = {
        "week": WEEK,
        "date": TODAY,
        "timestamp": datetime.now().isoformat(),
    }
    
    with open(report_dir / f"weekly_{WEEK}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    return True


# =============================================================================
# MAIN
# =============================================================================
def main():
    start_time = time.time()
    
    print("\n" + "=" * 70)
    print(f"  SHARP WEEKLY PIPELINE | {WEEK} | {TODAY}".center(70))
    print("=" * 70 + "\n")
    
    # Execute tasks
    tasks_list = [
        ("Backup models", backup_models),
        ("Update historical data", fetch_data),
        ("Feature engineering", engineer_features),
        ("Model retraining", retrain_model),
        ("Backtesting", backtest),
        ("System cleanup", cleanup),
        ("Generate report", save_report),
    ]
    
    results = {}
    for name, func in tasks_list:
        results[name] = task(name, func)
    
    # Summary
    duration = time.time() - start_time
    success_count = sum(results.values())
    
    print("\n" + "-" * 70)
    print(f"  Result: {success_count}/{len(results)} successful | "
          f"Duration: {duration/60:.1f} min")
    print("-" * 70 + "\n")
    print(f"  📄 Full log: logs/weekly_{WEEK}.log\n")
    
    return 0 if success_count >= len(results) - 1 else 1


if __name__ == "__main__":
    sys.exit(main())