"""
Multi-symbol signal bot: EMA20/50 cross + EMA200 trend + RSI filter, ATR SL/TP.
Runs once per invocation (hourly on GitHub Actions). --test sends a status report.
Env vars: TG_TOKEN, TG_CHAT_ID
"""
import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# ===== تنظیمات =====
# برای اضافه کردن نماد جدید فقط یک خط به این لیست اضافه کن:
# (اسم نمایشی, نماد Yahoo, فیلتر ساعت لندن؟)
SYMBOLS = [
    ("طلا", "GC=F", True),
    ("اتریوم", "ETH-USD", False),
    ("بیت‌کوین", "BTC-USD", False),
]

INTERVAL = "60m"
RANGE = "60d"
BAR_SECONDS = 3600
FRESH_SECONDS = 3300  # فقط کندلی که تو 55 دقیقه اخیر بسته شده سیگنال میده (جلوگیری از تکرار)

FAST, SLOW, TREND = 20, 50, 200
RSI_LEN, ATR_LEN = 14, 14
SL_MULT, TP_MULT = 1.5, 3.0
SESSION_START, SESSION_END = 8, 21  # ساعت لندن


def fetch(ticker):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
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


def analyze(name, ticker, use_session):
    """برمی‌گردونه: (متن سیگنال یا None, خط وضعیت)"""
    df = add_indicators(fetch(ticker))
    if len(df) < TREND + 5:
        raise RuntimeError("داده کافی نیست")

    a, b = df.iloc[-2], df.iloc[-1]
    long_sig = (
        a.ema_f <= a.ema_s and b.ema_f > b.ema_s and b.close > b.ema_t and b.rsi > 50
    )
    short_sig = (
        a.ema_f >= a.ema_s and b.ema_f < b.ema_s and b.close < b.ema_t and b.rsi < 50
    )

    price = b.close
    trend = "صعودی" if price > b.ema_t else "نزولی"
    status = f"{name}: {price:.2f} | RSI {b.rsi:.0f} | روند {trend}"

    fresh = time.time() - (b.ts + BAR_SECONDS) <= FRESH_SECONDS
    session_ok = in_session(b.ts) if use_session else True

    if fresh and session_ok and (long_sig or short_sig):
        if long_sig:
            side, emoji = "BUY", "🟢"
            sl, tp = price - b.atr * SL_MULT, price + b.atr * TP_MULT
        else:
            side, emoji = "SELL", "🔴"
            sl, tp = price + b.atr * SL_MULT, price - b.atr * TP_MULT
        msg = (
            f"🚨🚨 سیگنال {side} {name} 🚨🚨\n"
            f"{emoji} تایم‌فریم: 1 ساعته\n"
            f"قیمت ورود: {price:.2f}\n"
            f"حد ضرر: {sl:.2f}\n"
            f"حد سود: {tp:.2f}\n\n"
            "⚠️ قبل از ورود، قیمت رو با چارت بروکرتت چک کن. "
            "ریسک هر معامله حداکثر ۱٪ سرمایه باشه."
        )
        return msg, status
    return None, status


def main():
    test = "--test" in sys.argv
    statuses, errors, signals = [], [], []

    for name, ticker, use_session in SYMBOLS:
        try:
            msg, status = analyze(name, ticker, use_session)
            statuses.append(status)
            if msg:
                signals.append(msg)
        except Exception as e:  # یک نماد خراب نباید بقیه رو خراب کنه
            errors.append(f"{name}: {e}")
            print("error:", name, e)

    for msg in signals:
        send(msg)
        print("signal sent")

    if test:
        text = "✅ ربات کار می‌کنه.\n" + "\n".join(statuses)
        if errors:
            text += "\n\n⚠️ خطا:\n" + "\n".join(errors)
        send(text)
        print("test message sent")

    if errors and len(errors) == len(SYMBOLS):
        raise RuntimeError("همه نمادها خطا دادن")
    if not signals:
        print("no signal")


if __name__ == "__main__":
    main()
