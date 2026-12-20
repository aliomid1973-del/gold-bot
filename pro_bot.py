"""
Pro bot: faster 15-minute entries aligned with the 4-hour trend.

Signal rules (long; short is the mirror):
  - 4h trend up (close > EMA50 and EMA20 > EMA50 on 4h bars)
  - 15m EMA20 > EMA50, price pulled back under EMA20 and just closed back above it
  - RSI between 50 and 70, ADX > 20 (skip dead/ranging markets)
  - Stop loss under the last 10-bar swing low (1-3 ATR away), take profit = 2 x risk

Normal run  : checks the last closed 15m bar and sends a signal if any.
--test run  : sends market status + a 60-day backtest of these rules.
Env vars: TG_TOKEN, TG_CHAT_ID
"""
import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ===== تنظیمات شخصی =====
ACCOUNT_USD = 1000   # سرمایه حسابت به دلار
RISK_PCT = 1.0       # ریسک هر معامله (درصد سرمایه)
MAX_CHASE_ATR = 0.3  # اگه قیمت بیشتر از این (ضریب ATR) از ورود دور شد، وارد نشو

# (اسم نمایشی, نماد Yahoo, فیلتر ساعت لندن؟, اسم تو بروکر, واحد حجم, تعداد واحد در هر لات یا None)
SYMBOLS = [
    ("طلا", "GC=F", True, "XAUUSD", "اونس", 100),
    ("اتریوم", "ETH-USD", False, "ETHUSD", "ETH", None),
    ("بیت‌کوین", "BTC-USD", False, "BTCUSD", "BTC", None),
]

INTERVAL = "15m"
RANGE = "60d"
BAR_SECONDS = 900
FRESH_SECONDS = 1200  # فقط کندلی که تو 20 دقیقه اخیر بسته شده سیگنال میده

EMA_F, EMA_S = 20, 50
RSI_LEN, ATR_LEN, ADX_LEN = 14, 14, 14
ADX_MIN = 20
SWING_BARS = 10
SL_MIN_ATR, SL_MAX_ATR = 1.0, 3.0
RR = 2.0
HTF = "4h"
MAX_HOLD_BARS = 96   # حداکثر 24 ساعت نگه داشتن معامله در بک‌تست
FRICTION_R = 0.1     # هزینه تقریبی اسپرد/کارمزد در بک‌تست (به واحد R)
SESSION_START, SESSION_END = 8, 21  # ساعت لندن (فقط برای طلا)


# ---------------------------------------------------------------- data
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


def prepare(df, use_session):
    """اندیکاتورها و ستون‌های سیگنال/حد ضرر/حد سود رو اضافه می‌کنه."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True).astype("datetime64[ns, UTC]")
    df["dt_end"] = df["dt"] + pd.Timedelta(seconds=BAR_SECONDS)

    c, h, l = df["close"], df["high"], df["low"]
    df["ema_f"] = c.ewm(span=EMA_F, adjust=False).mean()
    df["ema_s"] = c.ewm(span=EMA_S, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = rma(gain, RSI_LEN) / rma(loss, RSI_LEN)
    df["rsi"] = 100 - 100 / (1 + rs)

    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = rma(tr, ATR_LEN)

    up, down = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_adx = rma(tr, ADX_LEN)
    plus_di = 100 * rma(plus_dm, ADX_LEN) / atr_adx
    minus_di = 100 * rma(minus_dm, ADX_LEN) / atr_adx
    denom = (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = rma(100 * (plus_di - minus_di).abs() / denom, ADX_LEN)

    # روند 4 ساعته (فقط کندل‌های 4 ساعته‌ی کامل شده، بدون نگاه به آینده)
    d = df.set_index("dt")[["open", "high", "low", "close"]]
    hb = d.resample(HTF).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    hb["e20"] = hb["close"].ewm(span=20, adjust=False).mean()
    hb["e50"] = hb["close"].ewm(span=50, adjust=False).mean()
    hb["trend"] = np.where(
        (hb["close"] > hb["e50"]) & (hb["e20"] > hb["e50"]),
        1,
        np.where((hb["close"] < hb["e50"]) & (hb["e20"] < hb["e50"]), -1, 0),
    )
    known_at = (hb.index + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")
    right = pd.DataFrame({"t": known_at, "trend": hb["trend"].values})
    left = pd.DataFrame({"t": df["dt_end"].values.astype("datetime64[ns]")})
    left["t"] = pd.to_datetime(left["t"], utc=True).astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(left, right.sort_values("t"), on="t")
    df["trend"] = merged["trend"].fillna(0).values

    # فیلتر ساعت (طلا)
    if use_session:
        hours = df["dt"].dt.tz_convert("Europe/London").dt.hour
        sess = (hours >= SESSION_START) & (hours < SESSION_END)
    else:
        sess = pd.Series(True, index=df.index)

    pc, pf = c.shift(1), df["ema_f"].shift(1)
    long_raw = (
        (df["trend"] == 1)
        & (df["ema_f"] > df["ema_s"])
        & (pc < pf)
        & (c > df["ema_f"])
        & (df["rsi"] > 50)
        & (df["rsi"] < 70)
        & (df["adx"] > ADX_MIN)
        & sess
    )
    short_raw = (
        (df["trend"] == -1)
        & (df["ema_f"] < df["ema_s"])
        & (pc > pf)
        & (c < df["ema_f"])
        & (df["rsi"] < 50)
        & (df["rsi"] > 30)
        & (df["adx"] > ADX_MIN)
        & sess
    )

    swing_low = l.rolling(SWING_BARS).min()
    swing_high = h.rolling(SWING_BARS).max()
    risk_long = c - (swing_low - 0.2 * df["atr"])
    risk_short = (swing_high + 0.2 * df["atr"]) - c
    ok_long = long_raw & (risk_long <= SL_MAX_ATR * df["atr"])
    ok_short = short_raw & (risk_short <= SL_MAX_ATR * df["atr"])

    risk = pd.Series(np.nan, index=df.index)
    risk[ok_long] = np.maximum(risk_long[ok_long], SL_MIN_ATR * df["atr"][ok_long])
    risk[ok_short] = np.maximum(risk_short[ok_short], SL_MIN_ATR * df["atr"][ok_short])

    df["signal"] = np.where(ok_long, 1, np.where(ok_short, -1, 0))
    df["risk"] = risk
    df["sl"] = np.where(df["signal"] == 1, c - risk, np.where(df["signal"] == -1, c + risk, np.nan))
    df["tp"] = np.where(df["signal"] == 1, c + RR * risk, np.where(df["signal"] == -1, c - RR * risk, np.nan))
    return df


# ---------------------------------------------------------------- backtest
def backtest(df):
    """لیست نتیجه معامله‌ها به واحد R (یک معامله باز در هر لحظه)."""
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    sig, sl_arr, tp_arr = df["signal"].values, df["sl"].values, df["tp"].values
    n = len(df)
    results = []
    i = 0
    while i < n - 2:
        if sig[i] == 0:
            i += 1
            continue
        side, sl, tp = sig[i], sl_arr[i], tp_arr[i]
        entry = o[i + 1]
        r_unit = abs(entry - sl)
        if r_unit <= 0 or (side == 1 and entry <= sl) or (side == -1 and entry >= sl):
            i += 1
            continue
        res, j = None, i + 1
        last = min(i + MAX_HOLD_BARS, n - 1)
        while j <= last:
            if side == 1:
                if l[j] <= sl:
                    res = -1.0
                    break
                if h[j] >= tp:
                    res = (tp - entry) / r_unit
                    break
            else:
                if h[j] >= sl:
                    res = -1.0
                    break
                if l[j] <= tp:
                    res = (entry - tp) / r_unit
                    break
            j += 1
        if res is None:
            j = last
            res = side * (c[j] - entry) / r_unit
        results.append(res - FRICTION_R)
        i = j + 1
    return results


def summarize(results):
    n = len(results)
    if n == 0:
        return "بدون معامله"
    arr = np.array(results)
    wins = int((arr > 0).sum())
    pos, neg = arr[arr > 0].sum(), -arr[arr < 0].sum()
    pf = f"{pos / neg:.2f}" if neg > 0 else "∞"
    equity = np.cumsum(arr)
    dd = float((np.maximum.accumulate(np.concatenate([[0], equity]))[1:] - equity).max())
    warn = " (نمونه خیلی کم)" if n < 10 else ""
    return (
        f"{n} معامله{warn} | برد {wins / n * 100:.0f}٪ | مجموع {arr.sum():+.1f}R | "
        f"میانگین {arr.mean():+.2f}R | PF {pf} | بیشینه افت {dd:.1f}R"
    )


# ---------------------------------------------------------------- telegram
def send(text):
    token = os.environ["TG_TOKEN"]
    chat_id = os.environ["TG_CHAT_ID"]
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    r.raise_for_status()


def build_message(name, broker, unit, lot_size, side, price, sl, tp, atr):
    is_buy = side == "BUY"
    emoji = "🟢" if is_buy else "🔴"
    fa_side = "خرید" if is_buy else "فروش"

    risk = abs(price - sl)
    risk_cash = ACCOUNT_USD * RISK_PCT / 100
    units = risk_cash / risk
    if lot_size:
        size_txt = f"{units:.2f} {unit} (حدود {units / lot_size:.3f} لات، اگه هر لات {lot_size} {unit} باشه)"
    else:
        size_txt = f"{units:.4f} {unit}"

    chase = MAX_CHASE_ATR * atr
    be_price = price + risk if is_buy else price - risk
    if is_buy:
        no_enter = f"بالاتر از {price + chase:.2f}"
    else:
        no_enter = f"پایین‌تر از {price - chase:.2f}"

    return (
        f"🚨🚨 سیگنال {fa_side} ({side}) {name} 🚨🚨\n"
        f"{emoji} ورود سریع: 15 دقیقه، هم‌جهت با روند 4 ساعته\n"
        "━━━━━━━━━━━━\n"
        f"📍 ورود: همین الان با قیمت بازار (Market)، حدود {price:.2f}\n"
        f"🛑 حد ضرر (SL): {sl:.2f}\n"
        f"🎯 حد سود (TP): {tp:.2f}\n"
        "⚖️ ریسک به سود: 1 به 2\n"
        f"📦 حجم پیشنهادی: {size_txt}\n"
        f"(ریسک {RISK_PCT:g}٪ از {ACCOUNT_USD} دلار = {risk_cash:.1f} دلار)\n"
        "━━━━━━━━━━━━\n"
        "چطوری وارد شو:\n"
        f"1) توی بروکر یا صرافی، نماد {broker} رو باز کن.\n"
        f"2) سفارش {fa_side} ({side}) از نوع Market بذار.\n"
        "3) حجم رو بالا وارد کن و همون لحظه SL و TP رو بذار.\n"
        f"4) اگه قیمت بروکرت الان {no_enter} بود، وارد نشو، دیر شده.\n"
        f"5) وقتی قیمت به {be_price:.2f} رسید (یعنی به اندازه ریسک به نفعت رفت)، SL رو بیار روی نقطه ورود.\n"
        "6) SL رو هیچ‌وقت دورتر نکن.\n\n"
        "⚠️ تضمین سود نیست؛ بعضی سیگنال‌ها حد ضرر می‌خورن."
    )


# ---------------------------------------------------------------- logic
def analyze(name, df, broker, unit, lot_size):
    """برمی‌گردونه: (متن سیگنال یا None, خط وضعیت)"""
    b = df.iloc[-1]
    price = b.close
    trend = {1: "صعودی", -1: "نزولی", 0: "خنثی"}[int(b.trend)]
    adx_txt = "خوب" if b.adx > ADX_MIN else "ضعیف"
    status = f"{name}: {price:.2f} | روند 4س {trend} | ADX {b.adx:.0f} ({adx_txt}) | RSI {b.rsi:.0f}"

    fresh = time.time() - (b.ts + BAR_SECONDS) <= FRESH_SECONDS
    if fresh and b.signal != 0:
        side = "BUY" if b.signal == 1 else "SELL"
        msg = build_message(name, broker, unit, lot_size, side, price, b.sl, b.tp, b.atr)
        return msg, status
    return None, status


def main():
    test = "--test" in sys.argv
    statuses, errors, signals, bt_lines = [], [], [], []
    all_results = []

    for name, ticker, use_session, broker, unit, lot_size in SYMBOLS:
        try:
            df = prepare(fetch(ticker), use_session)
            if len(df) < 300:
                raise RuntimeError("داده کافی نیست")
            msg, status = analyze(name, df, broker, unit, lot_size)
            statuses.append(status)
            if msg:
                signals.append(msg)
            if test:
                res = backtest(df)
                all_results += res
                bt_lines.append(f"{name}: {summarize(res)}")
        except Exception as e:  # یک نماد خراب نباید بقیه رو خراب کنه
            errors.append(f"{name}: {e}")
            print("error:", name, e)

    for msg in signals:
        send(msg)
        print("signal sent")

    if test:
        text = "✅ ربات کار می‌کنه.\n" + "\n".join(statuses)
        text += "\n\n📈 بک‌تست 60 روز اخیر (تایم‌فریم 15 دقیقه):\n" + "\n".join(bt_lines)
        if len(bt_lines) > 1:
            text += f"\nمجموع همه: {summarize(all_results)}"
        text += (
            "\n\nR یعنی واحد ریسک؛ 1R = ضرر یک معامله با حد ضرر خورده. "
            "PF یعنی جمع سودها تقسیم بر جمع ضررها (بالای 1 خوبه). "
            "تعداد معامله‌ها کمه و گذشته آینده رو تضمین نمی‌کنه."
        )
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
