#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHARP Daily Pipeline - Professional Edition
Clean, fast, minimal output.
"""

import os
import sys
import json
import time
import logging
import subprocess
from pathlib import Path
from datetime import datetime

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("Installing tqdm for better progress display...")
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

TODAY = datetime.now().strftime("%Y-%m-%d")
TIMESTAMP = datetime.now().strftime("%H:%M:%S")

# Silent file logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / f"daily_{TODAY}.log", encoding="utf-8")],
)
log = logging.getLogger("SHARP")


# =============================================================================
# CLEAN RUNNER
# =============================================================================
def run_silent(script_name, desc, timeout=600):
    """Run script silently, only show result."""
    script_path = ROOT / script_name
    if not script_path.exists():
        return False, "MISSING"
    
    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT),
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            encoding="utf-8",
            errors="replace",
        )
        duration = time.time() - start
        
        # Log to file only
        if result.stdout:
            log.info(f"{script_name} output:\n{result.stdout[-500:]}")
        if result.stderr and result.returncode != 0:
            log.error(f"{script_name} error:\n{result.stderr[-500:]}")
        
        success = result.returncode == 0
        status = "✓" if success else "✗"
        return success, f"{status} {duration:.1f}s"
        
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        log.error(f"{script_name}: {e}")
        return False, "ERROR"


def progress_bar(total, desc):
    """Return a progress bar if tqdm available."""
    return tqdm(total=total, desc=desc, bar_format='{desc}: {percentage:3.0f}%|{bar}| [{elapsed}]')


# =============================================================================
# MAIN
# =============================================================================
def main():
    start_time = time.time()
    
    # Clean header
    print("\n" + "=" * 70)
    print(f"  SHARP DAILY PIPELINE | {TODAY} {TIMESTAMP}".center(70))
    print("=" * 70 + "\n")
    
    # Pipeline phases
    phases = [
        ("data_fetcher.py", "Fetching data", 300),
        ("odds_fetcher.py", "Fetching odds", 180),
        ("feature_engineer.py", "Engineering features", 600),
        ("main.py", "Generating predictions", 600),
        ("analyze_results.py", "Analyzing results", 180),
    ]
    
    results = {}
    
    # Run with progress indication
    pbar = progress_bar(len(phases), "Processing")
    for script, desc, timeout in phases:
        pbar.set_description(f"{desc:.<30}")
        success, status = run_silent(script, desc, timeout)
        results[desc] = status
        pbar.update(1)
        
        # Print clean status line
        icon = "✓" if success else "✗"
        print(f"  {icon} {desc:.<50} {status}")
    
    pbar.close()
    
    # Save minimal report
    report_dir = ROOT / "results" / "daily_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "date": TODAY,
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }
    with open(report_dir / f"daily_{TODAY}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    # Summary
    duration = time.time() - start_time
    success_count = sum(1 for v in results.values() if "✓" in v)
    total = len(results)
    
    print("\n" + "-" * 70)
    print(f"  Completed: {success_count}/{total} | Duration: {duration:.1f}s | {TODAY}")
    print("-" * 70 + "\n")
    
    # Full log location
    print(f"  📄 Full log: logs/daily_{TODAY}.log\n")
    
    return 0 if success_count == total else 1


if __name__ == "__main__":
    sys.exit(main())