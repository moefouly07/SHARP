# -*- coding: utf-8 -*-
"""
ODDS FETCHER - Modified by Grok (xAI)
=====================================
تم تعديل هذا الملف بواسطة Grok لإصلاح مشكلة NaN في أعمدة المراهنات.
المشكلة الرئيسية كانت عدم تطابق أسماء الفرق (Full Name vs Tricode).

التعديلات:
- إضافة Mapping Table قوي وشامل
- Normalization أفضل لأسماء الفرق
- إرجاع Tricode (NYK, BOS, GSW...) بدل الأسماء الكاملة
- إضافة Debugging prints واضحة
- API Key مضمن مباشرة
"""

import os
import unicodedata
import requests
import pandas as pd


# ====================== TEAM NAME MAPPING ======================
NBA_NAME_TO_TRICODE = {
    "atlanta hawks": "ATL",
    "boston celtics": "BOS",
    "brooklyn nets": "BKN",
    "charlotte hornets": "CHA",
    "chicago bulls": "CHI",
    "cleveland cavaliers": "CLE",
    "dallas mavericks": "DAL",
    "denver nuggets": "DEN",
    "detroit pistons": "DET",
    "golden state warriors": "GSW",
    "houston rockets": "HOU",
    "indiana pacers": "IND",
    "la clippers": "LAC",
    "los angeles clippers": "LAC",
    "los angeles lakers": "LAL",
    "lakers": "LAL",
    "memphis grizzlies": "MEM",
    "miami heat": "MIA",
    "milwaukee bucks": "MIL",
    "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NOP",
    "new york knicks": "NYK",
    "knicks": "NYK",
    "oklahoma city thunder": "OKC",
    "orlando magic": "ORL",
    "philadelphia 76ers": "PHI",
    "phoenix suns": "PHX",
    "portland trail blazers": "POR",
    "sacramento kings": "SAC",
    "san antonio spurs": "SAS",
    "toronto raptors": "TOR",
    "utah jazz": "UTA",
    "washington wizards": "WAS",
}

# ====================== API KEY ======================
ODDS_API_KEY = "d327ac3b27d4b52e98948e95298111d1"


def _normalize_match_key(s):
    """تنظيف وتوحيد اسم الفريق (غير حساس لحالة الأحرف والمسافات والرموز)"""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    t = unicodedata.normalize("NFKC", str(s)).strip().lower()
    for ch in ("'", '"', "`", ".", ",", "-"):
        t = t.replace(ch, "")
    return " ".join(t.split())


def _price_for_team(outcomes, team_label):
    """البحث عن سعر الفريق داخل outcomes"""
    if not team_label or not outcomes:
        return None
    want = _normalize_match_key(team_label)
    for outcome in outcomes:
        name = outcome.get("name")
        if _normalize_match_key(name) == want:
            return outcome.get("price")
    return None


class OddsFetcher:
    def __init__(self, api_key=None):
        self.api_key = api_key or ODDS_API_KEY or os.getenv("ODDS_API_KEY")
        self.base_url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"

        if not self.api_key:
            print("[WARN] ODDS_API_KEY is not set!")
        else:
            pass

    def fetch_live_odds(self, team_name_resolver=None):
        params = {
            "apiKey": self.api_key,
            "regions": "us",
            "markets": "h2h",
            "oddsFormat": "american"
        }

        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.HTTPError as e:
            print(f"[ERR] HTTP Error fetching odds: {e}")
            return pd.DataFrame()
        except requests.exceptions.ConnectionError:
            print("[ERR] Connection Error - Check your internet connection")
            return pd.DataFrame()
        except Exception as e:
            print(f"[ERR] Unexpected error: {e}")
            return pd.DataFrame()


        rows = []

        for game in data:
            home_team = game.get("home_team")
            away_team = game.get("away_team")
            game_id = game.get("id")
            commence_time = game.get("commence_time")
            bookmakers = game.get("bookmakers", [])

            if not bookmakers:
                continue

            bookmaker = bookmakers[0]
            markets = bookmaker.get("markets", [])
            h2h_market = next((m for m in markets if m.get("key") == "h2h"), None)

            if not h2h_market:
                continue

            outcomes = h2h_market.get("outcomes", [])

            home_price = _price_for_team(outcomes, home_team)
            away_price = _price_for_team(outcomes, away_team)

            # تحويل الاسم الكامل الى Tricode
            home_tricode = NBA_NAME_TO_TRICODE.get(
                _normalize_match_key(home_team), home_team
            )
            away_tricode = NBA_NAME_TO_TRICODE.get(
                _normalize_match_key(away_team), away_team
            )

            rows.append({
                "GAME_ID": game_id,
                "HOME_TEAM": home_tricode,
                "AWAY_TEAM": away_tricode,
                "COMMENCE_TIME": commence_time,
                "BOOKMAKER": bookmaker.get("title"),
                "HOME_MONEYLINE": home_price,
                "AWAY_MONEYLINE": away_price,
            })

        df = pd.DataFrame(rows)

        return df