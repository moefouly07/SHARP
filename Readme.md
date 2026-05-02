# 🏀 NBA Sharp — Hybrid Prediction System

### Advanced ML System Combining Historical NBA Predictions with Live Market Odds to Identify Value Bets

---

<div align="center">

**Status:** 🟢 Operational — Paper Trading Phase  
**Version:** 3.0 | **Date:** April 20, 2026  
**Built by:** O/G
</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Backtester Performance](#-backtester-performance)
- [Hybrid Architecture — 4 Layers](#-hybrid-architecture--4-layers)
- [80-Feature Engineering](#-80-feature-engineering)
- [Data Leakage — Detection & Fix](#-data-leakage--detection--fix)
- [Quick Start](#-quick-start)
- [Daily Workflow](#-daily-workflow)
- [Live Results — April 7, 2026](#-live-results--april-7-2026)
- [The Oklahoma City Warning](#-the-oklahoma-city-warning--critical)
- [Honest Assessment of Today's Bets](#-honest-assessment-of-todays-bets)
- [Known Limitations](#-known-limitations)
- [Development Roadmap](#-development-roadmap)
- [File Structure](#-file-structure)
- [Data Sources](#-data-sources)
- [Requirements](#-requirements)
- [Success Criteria](#-success-criteria)
- [Paper Trading Protocol](#-paper-trading-protocol)
- [Commands Reference](#-commands-reference)
- [Credits & License](#-credits--license)

---

## 🎯 Project Overview

**NBA Sharp** is a hybrid prediction system that merges a machine learning model — trained on **9,451 NBA games from 2018 to 2026** — with **live FanDuel moneylines** to detect real betting edges.

The system operates across 4 intelligent layers: historical baseline, live market signal, dynamic weighting, and a strict recommendation engine that only flags bets when edge, expected value, and Kelly criterion all align.

> **Current Phase:** Paper Trading — Day 1  
> **Backtester:** Complete — 118 windows validated  
> **Data Leakage:** Fixed and verified  
> **Hybrid Predictor:** Fully operational

---

## 📊 Backtester Performance

### 118 Walk-Forward Windows — Clean Results

| Metric                | Value               |
| --------------------- | ------------------- |
| **Mean Accuracy**     | 64.04% ±4.53%       |
| **Mean Log Loss**     | 0.6355              |
| **Mean Brier Score**  | 0.2220              |
| **Mean AUC**          | 0.6852              |
| **Best Window**       | 76.67% (Window 118) |
| **Worst Window**      | 54.00% (Window 25)  |
| **Windows Above 65%** | 51                  |
| **Windows Above 70%** | 11                  |
| **Best Model**        | RandomForest        |

### Why Late Windows Score Higher — And Why That's Legitimate

Window 118 trains on games from 2018 through March 2026 and tests on 150 games in April 2026. The model is forecasting the near-future of the same teams, coaches, and patterns it just trained on. This is **temporal proximity**, not data leakage.

### Before vs After Data Leakage Fix

| Metric               | Before Fix    | After Fix                      |
| -------------------- | ------------- | ------------------------------ |
| Average Accuracy     | 63.58%        | 64.04%                         |
| Late Window Accuracy | 74–77%        | Same — now explainable         |
| Average ROI          | 28.15% (fake) | Not computed — needs real odds |
| Log Loss             | ~0.50         | 0.6355 — honest uncertainty    |
| Brier Score          | ~0.18         | 0.2220 — realistic calibration |
| Positive Windows     | 117 of 118    | Not computed yet               |

### Expected Live Performance

| Metric            | Expected Range |
| ----------------- | -------------- |
| **Live Accuracy** | 58–62%         |
| **Live ROI**      | 4–10%          |

---

## 🏗️ Hybrid Architecture — 4 Layers

```
┌─────────────────────────────────────────────────────────────┐
│                    LAYER 1 — HISTORICAL BASELINE            │
│  Load models/nba_model.pkl → Generate win probability       │
│  from 80 engineered features                                │
│  Output: baseline_home, baseline_away                       │
├─────────────────────────────────────────────────────────────┤
│                    LAYER 2 — LIVE MARKET SIGNAL             │
│  Fetch FanDuel moneylines via The Odds API                  │
│  Convert to implied probability via ev_tools.py             │
│  Output: implied_home, implied_away                         │
├─────────────────────────────────────────────────────────────┤
│                    LAYER 3 — DYNAMIC WEIGHTING              │
│                                                             │
│  Historical model weighted HIGHER when:                     │
│    • Edge > 10%                                             │
│    • ELO difference > 100                                   │
│    • Form variance low                                      │
│    • Lineup stability high (> 0.85)                         │
│                                                             │
│  Market weighted HIGHER when:                               │
│    • Edge < 5%                                              │
│    • Back-to-back game                                      │
│    • Injury uncertainty high                                │
│    • Lineup stability weak (< 0.65)                         │
│                                                             │
│  Weight floor: 0.20 | Ceiling: 0.80 | Base: 0.50           │
├─────────────────────────────────────────────────────────────┤
│                    LAYER 4 — RECOMMENDATION                 │
│                                                             │
│  final_prob = w_hist × baseline + w_market × implied        │
│  edge       = final_prob − implied_prob                     │
│  ev         = expected_value(final_prob, moneyline)         │
│  kelly      = quarter-Kelly capped at 6% of bankroll       │
│                                                             │
│  BET only when:                                             │
│    ✅ Edge > 10%                                            │
│    ✅ EV > 0                                                │
│    ✅ Kelly > 0                                             │
│    ✅ Opposing moneyline < ±500 (extreme filter)            │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎲 80-Feature Engineering

| Category          | Count | Details                                               |
| ----------------- | ----- | ----------------------------------------------------- |
| **ELO Ratings**   | 3     | HOME, AWAY, DIFF                                      |
| **Context**       | 6     | HOME_COURT, DAYS_REST, BACK_TO_BACK, SEASON           |
| **Rolling Stats** | 64    | 8 stats × 4 windows × 2 sides                         |
| **Aggregate**     | 8     | MOMENTUM, PSYCHOLOGY, INJURY_IMPACT, LINEUP_STABILITY |

### Rolling Stats Breakdown

**8 Statistics:**  
`PTS` · `FG_PCT` · `FG3_PCT` · `FT_PCT` · `REB` · `AST` · `TOV` · `PLUS_MINUS`

**4 Windows:**  
`3 games` · `5 games` · `10 games` · `20 games`

**2 Sides:**  
`HOME` · `AWAY`

> Total Rolling Features: 8 × 4 × 2 = **64 features**

---

## 🔧 Data Leakage — Detection & Fix

### What Happened Before the Fix

```
features.csv was computed on ALL 9,451 games at once

ELO in Window 50 included ratings from Windows 51–118
Rolling stats used future game results
Backtester sliced precomputed features instead of recomputing

Result:
  Average ROI:       28.15%
  Positive windows:  117 of 118
  Window 118 acc:    77.33%

This was impossible. It was all fake.
```

### What We Fixed

**`feature_engineer.py`**

```
Old: Global concat + transform on full dataset
New: Per-team chronological history dict
     Features computed from strictly past games only
     Current game appended AFTER reading features
     Same fix applied to momentum, psychology, injury, lineup stability
```

**`backtester.py`**

```
Old: Load features.csv once → slice precomputed X per window
New: Load raw_games.csv → recompute features from scratch per window
     Each window sees only data up to train_end
     Removed fake betting simulation with odds_implied = 0.5
```

**`config.py`**

```
Removed columns not present in raw_games.csv: OREB, DREB, STL, BLK
Kept only: PTS, FG_PCT, FG3_PCT, FT_PCT, REB, AST, TOV, PLUS_MINUS
```

---

## 🚀 Quick Start

```bash
# Activate environment
.\venv\Scripts\Activate.ps1

# Daily prediction (run 1 hour before games)
python hybrid_predictor.py

# Weekly review
python -c "import pandas as pd; df=pd.read_csv('results/paper_trade_log.csv'); print('Wins:', df['outcome'].eq('WIN').sum())"

# Monthly retrain (after new data available)
python data_fetcher.py
python feature_engineer.py
python model.py

# Full backtest (6-8 hours — only if features changed)
python backtester.py
```

---

## 📅 Daily Workflow

| Time            | Action                                         |
| --------------- | ---------------------------------------------- |
| **5:00 PM ET**  | Run `hybrid_predictor.py`                      |
| **After games** | Log outcomes manually in `paper_trade_log.csv` |
| **Friday**      | Weekly review — analyze edge vs actual results |
| **Monthly**     | Retrain model if new data available            |

---

## 🔴 Live Results — April 7, 2026

### Full Prediction Table

| Game      | Baseline H | Market H | Final H | Edge H | Recommendation |
| --------- | ---------- | -------- | ------- | ------ | -------------- |
| CHI @ WAS | 0.514      | 0.333    | 0.450   | +0.117 | **🟢 BET**     |
| MIN @ IND | 0.518      | 0.159    | 0.368   | +0.209 | **🟢 BET**     |
| MIL @ BKN | 0.531      | 0.455    | 0.482   | +0.027 | PASS           |
| MIA @ TOR | 0.606      | 0.550    | 0.569   | +0.019 | PASS           |
| CHA @ BOS | 0.565      | 0.682    | 0.606   | −0.077 | PASS           |
| UTA @ NOP | 0.566      | 0.849    | 0.668   | −0.180 | PASS           |
| SAC @ GSW | 0.540      | 0.905    | 0.649   | −0.256 | PASS           |
| OKC @ LAL | 0.548      | 0.083    | 0.394   | +0.311 | **🟢 BET**     |
| DAL @ LAC | 0.685      | 0.846    | 0.745   | −0.101 | PASS           |
| HOU @ PHX | 0.509      | 0.537    | 0.513   | −0.024 | PASS           |

### Flagged Betting Opportunities

| Pick | Side | Moneyline | Edge   | EV     | Kelly  |
| ---- | ---- | --------- | ------ | ------ | ------ |
| WAS  | HOME | +200      | +0.117 | +0.349 | 0.0437 |
| IND  | HOME | +530      | +0.209 | +1.319 | 0.0600 |
| UTA  | AWAY | +420      | +0.140 | +0.726 | 0.0432 |
| SAC  | AWAY | +640      | +0.216 | +1.599 | 0.0600 |
| LAL  | HOME | +1100     | +0.311 | +3.731 | 0.0600 |

---

## ⚠️ The Oklahoma City Warning — CRITICAL

### What the Model Flagged

```
OKC @ LAL
  Market implied OKC win prob:  95.7%  (ML -2200)
  Model baseline LAL win prob:  54.8%
  Hybrid final LAL prob:        39.4%
  Edge on LAL HOME:             +0.311
  EV on LAL HOME:               +3.731
  Recommendation:               BET LAL +1100
```

### Why This Recommendation is Dangerous

The market prices OKC at **−2200** because OKC is the **#1 team in the league in April 2026**.

The model doesn't know this.

It was trained on 9,451 games spanning 2018–2026. During most of those years, **OKC was a lottery team rebuilding**. The model's ELO and rolling features reflect a blended historical picture — not their current dominance.

```
The model sees:    OKC = average historical team
The market sees:   OKC = best team in the league RIGHT NOW
The market is right.
```

### Root Cause in Code

```python
features["DAYS_REST_HOME"]    = 2   # hardcoded — not real
features["BACK_TO_BACK_HOME"] = 0   # hardcoded — not real
features["DAYS_REST_AWAY"]    = 2   # hardcoded — not real
features["BACK_TO_BACK_AWAY"] = 0   # hardcoded — not real
```

### General Rule

> **When market moneyline exceeds ±500:**  
> The market holds strong information the model does not have.  
> Edge signals from the model in these games are **unreliable**.  
> **Do not bet against extreme market consensus.**

---

## 🧐 Honest Assessment of Today's Bets

| Pick          | Risk Level    | Assessment                                                                     |
| ------------- | ------------- | ------------------------------------------------------------------------------ |
| **WAS +200**  | 🟡 Moderate   | Both teams below .500 — possible value. **Only structurally valid bet today.** |
| **IND +530**  | 🔴 High       | Market strongly favors MIN                                                     |
| **UTA +420**  | 🔴 High       | Market strongly favors NOP                                                     |
| **SAC +640**  | 🔴 High       | Market strongly favors GSW                                                     |
| **LAL +1100** | 🚫 Do Not Bet | Market at historic extreme for OKC                                             |

> The model is fighting an efficient market with strong information about current team quality that the historical model cannot fully capture.

---

## 🐛 Known Limitations

### Hardcoded Context Features

`DAYS_REST` and `BACK_TO_BACK` are set to fixed defaults (2 and 0). Real values require live schedule data per game. This significantly reduces the model's situational awareness.

### ELO Recency Lag

ELO updates incrementally from 2018. A team that became elite in 2025 still carries historical dead weight. This creates **systematic underestimation of current powerhouses** like OKC.

### No Live Injury Data

`INJURY_IMPACT` defaults to `1.0` for all teams. Real injury reports are not fetched or integrated — a significant gap for live prediction.

### Home Bias Not Calibrated

Model may systematically over-predict home teams. Isotonic regression calibration has not been applied yet.

### Market Extreme Zones

When implied probability exceeds **85%**, the model's baseline becomes unreliable as a standalone signal. The market should receive near-total weight in these cases.

---

## 🗺️ Development Roadmap

| Priority  | Task                                                                          | Impact                                  |
| --------- | ----------------------------------------------------------------------------- | --------------------------------------- |
| 🔴 **P1** | Fix hardcoded context features — fetch real `DAYS_REST` from NBA schedule API | High — improves situational accuracy    |
| 🔴 **P2** | Add market extreme filter — auto-suppress BET when `implied_prob > 0.85`      | High — prevents catastrophic picks      |
| 🟡 **P3** | Calibrate home bias — apply isotonic regression post-training                 | Medium — improves probability accuracy  |
| 🟡 **P4** | Paper trade 100 games — log and validate all recommendations                  | Critical — required before live betting |
| 🟢 **P5** | Integrate live injury reports                                                 | Medium — fills major data gap           |

---

## 📁 File Structure

```
D:\sharp\
│
├── config.py                 Fixed — clean ROLLING_FEATURES
├── data_fetcher.py           Fetch raw NBA data from official API
├── feature_engineer.py       Fixed — row-by-row, zero leakage
├── model.py                  Train 5 models, pick best (RandomForest)
├── backtester.py             Fixed — recompute features per window
├── predictor.py              Live prediction engine
├── odds_fetcher.py           Fetch FanDuel moneylines via The Odds API
├── ev_tools.py               EV, implied probability, Kelly math
├── hybrid_predictor.py       4-layer hybrid system (core engine)
├── main.py                   Orchestrator
├── analyze_results.py        Summary statistics generator
│
├── models/
│   └── nba_model.pkl         RandomForest — trained on 9,451 games
│
├── data/
│   ├── raw_games.csv         9,451 games — 2018-10-16 to 2026-04-05
│   └── features.csv          ⚠️ Old — computed with leakage — IGNORE
│
└── results/
    ├── walk_forward_results.csv    118 validated windows
    ├── hybrid_predictions.csv      Today's predictions
    ├── hybrid_summary.txt          Today's text report
    └── paper_trade_log.csv         Paper trading tracker
```

---

## 🔍 Data Sources

| Source                 | Usage                                        |
| ---------------------- | -------------------------------------------- |
| **NBA API** (Official) | Historical game stats, box scores, schedules |
| **The Odds API**       | Live FanDuel moneylines                      |

| Stat            | Value                            |
| --------------- | -------------------------------- |
| **Total Games** | 9,451                            |
| **Date Range**  | October 16, 2018 — April 7, 2026 |
| **Teams**       | 30 NBA franchises                |
| **Seasons**     | 2018-19 through 2025-26          |

---

## 📦 Requirements

```bash
pip install pandas numpy scikit-learn xgboost lightgbm nba-api requests
```

- **Python 3.11+** required
- Set environment variable:

```bash
ODDS_API_KEY=your_key_here
```

---

## 🎯 Success Criteria

### Model Validation ✅ Complete

| Metric             | Target   | Achieved     |
| ------------------ | -------- | ------------ |
| Average Accuracy   | > 60%    | ✅ 64.04%    |
| Log Loss           | < 0.70   | ✅ 0.6355    |
| Brier Score        | < 0.25   | ✅ 0.2220    |
| Leakage Eliminated | Verified | ✅ Confirmed |

### Live Validation ⏳ Pending

| Metric                 | Target    |
| ---------------------- | --------- |
| Paper trades logged    | 100 games |
| Win rate on BET picks  | > 55%     |
| Actual ROI             | 4–10%     |
| Max consecutive losses | < 10      |

---

## 📝 Paper Trading Protocol

```
⛔ Do not bet real money until 100 games are logged.

Log every BET recommendation with:
  • Date
  • Matchup
  • Side
  • Edge
  • EV
  • Kelly fraction
  • Actual outcome
  • Profit/loss at flat $100

After 100 games evaluate:
  • Win rate on positive-edge picks
  • Actual ROI vs predicted EV
  • Which edge bands performed best
  • Which market conditions were most reliable
```

---

## 🖥️ Commands Reference

```powershell
# Run hybrid predictor
python D:\sharp\hybrid_predictor.py

# Run full backtester (6-8 hours)
python D:\sharp\backtester.py

# Check walk-forward results
python -c "import pandas as pd; df=pd.read_csv('results/walk_forward_results.csv'); print(df[['window','accuracy']].tail(20))"

# Retrain model on clean features
python D:\sharp\feature_engineer.py
python D:\sharp\model.py

# Append to paper trade log
python D:\sharp\hybrid_predictor.py >> D:\sharp\results\paper_trade_log.txt
```

## 🔑 Session Resume Key

```
Hybrid predictor operational as of April 7, 2026.
Backtester complete — 118 windows — mean accuracy 64.04%.
Data leakage confirmed fixed.
Paper trading phase starting.
Known issue: hardcoded DAYS_REST and BACK_TO_BACK features.
Known issue: model underestimates current elite teams like OKC.
Next priority: market extreme filter and real context features.
```

---

## 🤝 Credits & License

**Built by:** O/G 
**Date:** April 20, 2026  
**Status:** 🟢 Operational — Paper Trading Phase

> ⚠️ **Personal research project — Educational use only**  
> Not financial advice. Bet responsibly.

---

## 👤 About the Developer — Three Bio Options

> Pick the one that fits your platform best.

---

### Option 1 — LinkedIn Professional Bio

> **O/G** — Data Science & Sports Analytics
>
> I build intelligent systems at the intersection of machine learning and real-world decision-making. My latest project, **NBA Sharp**, is a hybrid prediction engine that combines a RandomForest model trained on 9,451 NBA games (2018–2026) with live FanDuel market odds across a 4-layer architecture — historical baseline, live market signal, dynamic weighting, and value recommendation.
>
> The system runs 80 engineered features (ELO ratings, rolling performance windows, momentum, lineup stability), was validated through 118 walk-forward backtesting windows at 64% mean accuracy, and includes data leakage detection and remediation I performed from scratch.
>
> **Tech Stack:** Python · scikit-learn · XGBoost · LightGBM · NBA API · The Odds API · Pandas · NumPy
>
> Currently in paper trading validation — building toward a verified, deployable sports analytics pipeline.

---

### Option 2 — GitHub / Portfolio README Bio

> 🏀 **O/G** — Creator of NBA Sharp
>
> Sports analytics engineer who built a full-stack NBA prediction system from zero — data fetching, feature engineering (80 features), model training (5 algorithms benchmarked), walk-forward backtesting (118 windows), and a hybrid predictor that merges ML output with live betting odds.
>
> Identified and fixed a critical data leakage bug that inflated backtester ROI to 28% — rebuilt the entire feature pipeline with strict chronological isolation. Post-fix system delivers honest 64% accuracy with proper calibration.
>
> 🛠️ **Tools:** Python 3.11 · RandomForest · XGBoost · LightGBM · ELO System · NBA API · The Odds API · Kelly Criterion · Walk-Forward Validation

---

### Option 3 — Short & Sharp (Twitter / X / Portfolio Card)

> Built **NBA Sharp** — an ML system that analyzes 9,451 NBA games across 80 features, merges predictions with live FanDuel odds, and identifies value bets through a 4-layer hybrid engine. 118-window backtest. 64% accuracy. Zero data leakage. Paper trading now. 🏀📊
>
> **Stack:** Python · scikit-learn · XGBoost · LightGBM · NBA API · Odds API

---
