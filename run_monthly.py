#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHARP Monthly Overhaul - Professional Edition
Complete, fast, clean.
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

MONTH = datetime.now().strftime("%Y-%m")
TODAY = datetime.now().strftime("%Y-%m-%d")

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / f"monthly_{MONTH}.log", encoding="utf-8")],
)
log = logging.getLogger("SHARP")


# =============================================================================
# HELPERS
# =============================================================================
def run_silent(script, timeout=3600):
    """Run script silently."""
    if not (ROOT / script).exists():
        return False
    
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
        
        if result.stdout:
            log.info(f"{script}:\n{result.stdout[-2000:]}")
        if result.stderr and result.returncode != 0:
            log.error(f"{script} error:\n{result.stderr[-1000:]}")
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        log.error(f"{script} timeout")
        return False
    except Exception as e:
        log.error(f"{script}: {e}")
        return False


def task(name):
    """Decorator for clean task execution."""
    def decorator(func):
        def wrapper():
            sys.stdout.write(f"  ⏳ {name}...")
            sys.stdout.flush()
            
            start = time.time()
            try:
                success = func()
                duration = time.time() - start
                icon = "✓" if success else "✗"
                
                if duration > 60:
                    time_str = f"{duration/60:.1f}m"
                else:
                    time_str = f"{duration:.1f}s"
                
                sys.stdout.write(f"\r  {icon} {name:.<50} {time_str}\n")
                sys.stdout.flush()
                
                return success
            except Exception as e:
                duration = time.time() - start
                sys.stdout.write(f"\r  ✗ {name:.<50} ERROR\n")
                log.error(f"{name}: {e}")
                return False
        return wrapper
    return decorator


# =============================================================================
# TASKS
# =============================================================================
@task("Full system backup")
def full_backup():
    backup_dir = ROOT / "backups" / "monthly" / f"full_{MONTH}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    # Code
    code_dir = backup_dir / "code"
    code_dir.mkdir(exist_ok=True)
    for py in ROOT.glob("*.py"):
        shutil.copy2(py, code_dir / py.name)
    
    # Models
    if (ROOT / "models").exists():
        shutil.copytree(ROOT / "models", backup_dir / "models", dirs_exist_ok=True)
    
    # Data (sample only to save space)
    if (ROOT / "data").exists():
        data_dst = backup_dir / "data"
        data_dst.mkdir(exist_ok=True)
        for f in list((ROOT / "data").glob("*.csv"))[:5]:  # First 5 only
            shutil.copy2(f, data_dst / f.name)
    
    # Cleanup old (keep 3)
    for old in sorted((ROOT / "backups" / "monthly").glob("full_*"))[:-3]:
        shutil.rmtree(old, ignore_errors=True)
    
    return True


@task("Deep data refresh")
def fetch_data():
    return run_silent("data_fetcher.py", timeout=900)


@task("Feature engineering rebuild")
def engineer_features():
    return run_silent("feature_engineer.py", timeout=1200)


@task("Full model reconstruction")
def rebuild_model():
    # Clear old models
    models_dir = ROOT / "models"
    if models_dir.exists():
        for f in models_dir.iterdir():
            if f.is_file():
                f.unlink()
    
    return run_silent("model.py", timeout=7200)


@task("Comprehensive backtesting")
def backtest():
    return run_silent("backtester.py", timeout=3600)


@task("Deep system cleanup")
def deep_cleanup():
    freed = 0
    
    # Caches
    for cache in ROOT.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    
    # Old logs (60+ days)
    cutoff = datetime.now() - timedelta(days=60)
    for lf in LOG_DIR.glob("*.log"):
        try:
            if datetime.fromtimestamp(lf.stat().st_mtime) < cutoff:
                freed += lf.stat().st_size
                lf.unlink()
        except:
            pass
    
    # Old reports (90+ days)
    cutoff_90 = datetime.now() - timedelta(days=90)
    for report_type in ["daily_reports", "weekly_reports"]:
        rd = ROOT / "results" / report_type
        if rd.exists():
            for f in rd.iterdir():
                try:
                    if datetime.fromtimestamp(f.stat().st_mtime) < cutoff_90:
                        freed += f.stat().st_size
                        f.unlink()
                except:
                    pass
    
    # Temp files
    for pattern in ["*.tmp", "*.temp", "*.bak"]:
        for f in ROOT.glob(pattern):
            if f.is_file():
                freed += f.stat().st_size
                f.unlink(missing_ok=True)
    
    log.info(f"Freed {freed / (1024*1024):.1f} MB")
    return True


@task("System health check")
def health_check():
    health = {
        "month": MONTH,
        "timestamp": datetime.now().isoformat(),
        "python": sys.version.split()[0],
    }
    
    # Disk
    total, used, free = shutil.disk_usage(str(ROOT))
    health["disk_free_gb"] = round(free / (1024**3), 1)
    health["disk_used_pct"] = round(used / total * 100, 1)
    
    # Models
    models_dir = ROOT / "models"
    if models_dir.exists():
        model_files = [f for f in models_dir.iterdir() if f.is_file()]
        health["models"] = len(model_files)
        if model_files:
            newest = max(model_files, key=lambda x: x.stat().st_mtime)
            health["newest_model"] = newest.name
            health["model_age_days"] = (
                datetime.now() - datetime.fromtimestamp(newest.stat().st_mtime)
            ).days
    
    # Save
    report_dir = ROOT / "results" / "monthly_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / f"health_{MONTH}.json", "w") as f:
        json.dump(health, f, indent=2)
    
    return True


@task("Monthly summary report")
def monthly_report():
    report = {
        "month": MONTH,
        "date": TODAY,
        "timestamp": datetime.now().isoformat(),
    }
    
    report_dir = ROOT / "results" / "monthly_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    
    with open(report_dir / f"monthly_{MONTH}.json", "w") as f:
        json.dump(report, f, indent=2)
    
    return True


# =============================================================================
# MAIN
# =============================================================================
def main():
    start_time = time.time()
    
    print("\n" + "=" * 70)
    print(f"  SHARP MONTHLY OVERHAUL | {MONTH}".center(70))
    print("=" * 70 + "\n")
    
    # Execute all tasks
    tasks_list = [
        full_backup,
        fetch_data,
        engineer_features,
        rebuild_model,
        backtest,
        deep_cleanup,
        health_check,
        monthly_report,
    ]
    
    results = [t() for t in tasks_list]
    
    # Summary
    duration = time.time() - start_time
    success_count = sum(results)
    
    print("\n" + "-" * 70)
    print(f"  Result: {success_count}/{len(results)} successful | "
          f"Duration: {duration/60:.1f} min")
    print("-" * 70 + "\n")
    print(f"  📄 Full log: logs/monthly_{MONTH}.log\n")
    
    return 0 if success_count >= len(results) - 1 else 1


if __name__ == "__main__":
    sys.exit(main())