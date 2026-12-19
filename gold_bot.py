import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

SYMBOL = "GC=F"
INTERVAL = "60m"
RANGE = "60d"
BAR_SECONDS = 3600

FAST, SLOW, TREND = 20, 50, 200
RSI_LEN, ATR_LEN = 14, 14
SL_MULT, TP_MULT = 1.5, 3.0

USE_SESSION = True
SESSION_START, SESSION_END = 8, 21


def fetch():
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{SYMBOL}"
    r = requests.get(
        url,
        params={"interval": INTERVAL, "range": RANGE},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "ts": res["timestamp"],
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
        }
    ).dropna()
    if df.iloc[-1]["ts"] + BAR_SECONDS > time.time():
        df = df.iloc[:-1]
    return df.reset_index(drop=True)


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    c = df["close"]
    df["ema_f"] = c.ewm(span=FAST, adjust=False).mean()
    df["ema_s"] = c.ewm(span=SLOW, adjust=False).mean()
    df["ema_t"] = c.ewm(span=TREND, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = rma(gain, RSI_LEN) / rma(loss, RSI_LEN)
    df["rsi"] = 100 - 100 / (1 + rs)

    prev = c.shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = rma(tr, ATR_LEN)
    return df


def in_session(ts):
    if not USE_SESSION:
        return True
    hour = datetime.fromtimestamp(ts, ZoneInfo("Europe/London")).hour
    return SESSION_START <= hour < SESSION_END


def send(text):
    token = os.environ["TG_TOKEN"]
    chat_id = os.environ["TG_CHAT_ID"]
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    r.raise_for_status()


def main():
    test = "--test" in sys.argv
    df = add_indicators(fetch())
    if len(df) < TREND + 5:
        raise RuntimeError("Not enough data")

    a, b = df.iloc[-2], df.iloc[-1]
    long_sig = (
        a.ema_f <= a.ema_s and b.ema_f > b.ema_s and b.close > b.ema_t and b.rsi > 50
    )
    short_sig = (
        a.ema_f >= a.ema_s and b.ema_f < b.ema_s and b.close < b.ema_t and b.rsi < 50
    )

    price = b.close
    sl_dist = b.atr * SL_MULT
    tp_dist = b.atr * TP_MULT
    session_ok = in_session(b.ts)

    if (long_sig or short_sig) and session_ok:
        if long_sig:
            side, emoji = "BUY", "🟢"
            sl, tp = price - sl_dist, price + tp_dist
        else:
            side, emoji = "SELL", "🔴"
            sl, tp = price + sl_dist, price - tp_dist
        send(
            f"{emoji} سیگنال {side} طلا (تایم‌فریم 1 ساعته)\n"
            f"قیمت ورود: {price:.2f}\n"
            f"حد ضرر: {sl:.2f}\n"
