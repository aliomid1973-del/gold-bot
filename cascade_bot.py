"""
Cascade bot: top-down multi-timeframe analysis.
  4h  = direction            (EMA20/EMA50 trend)
  1h  = confirmation         (same direction as 4h)
  15m = setup                (EMA20 > EMA50, ADX > 20, price pulled back to EMA20)
  5m  = entry trigger        (price closes back through EMA20, RSI + candle agree)
Stop loss goes under the last 2 hours of 5m lows (above highs for sells), TP = 2 x risk.

Normal run : checks the last closed 5m bar and sends a signal if all four agree.
--test run : sends status of all timeframes + a 60-day backtest (compared with the 15m bot).
Needs pro_bot.py in the same folder. Env vars: TG_TOKEN, TG_CHAT_ID
"""
import sys
import time

import numpy as np
import pandas as pd
import requests

import pro_bot as pb

SYMBOLS = pb.SYMBOLS
ACCOUNT_USD = pb.ACCOUNT_USD
RISK_PCT = pb.RISK_PCT

INTERVAL = "5m"
RANGE = "60d"
BAR = 300
FRESH_SECONDS = 600   # فقط کندل 5 دقیقه‌ای که تو 10 دقیقه اخیر بسته شده سیگنال میده

ADX_MIN = 20
PULLBACK_BARS_15 = 4  # قیمت تو 4 کندل 15 دقیقه‌ای اخیر (1 ساعت) به EMA20 رسیده
SWING_BARS = 24       # 24 کندل 5 دقیقه‌ای = 2 ساعت
SL_MIN_ATR, SL_MAX_ATR = 0.6, 2.5
RR = 2.0
MAX_CHASE_ATR = 0.15  # اگه قیمت بیشتر از این (ضریب ATR 15 دقیقه) از ورود دور شد، وارد نشو
BT_HOLD_BARS = 288    # حداکثر 24 ساعت نگه داشتن معامله در بک‌تست (5 دقیقه‌ای)
BT_FRICTION_R = 0.15  # هزینه فرضی اسپرد (SL تنگ‌تره، پس بیشتر از نسخه 15 دقیقه‌ای)


# ---------------------------------------------------------------- data
def fetch5(ticker):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(
        url,
        params={"interval": INTERVAL, "range": RANGE},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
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
    if df.iloc[-1]["ts"] + BAR > time.time():
        df = df.iloc[:-1]
    return df.reset_index(drop=True)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi_of(c, n=14):
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = pb.rma(gain, n) / pb.rma(loss, n)
    return 100 - 100 / (1 + rs)


def atr_adx(f, n=14):
    h, l, c = f["high"], f["low"], f["close"]
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = pb.rma(tr, n)
    up, down = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=f.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=f.index)
    plus_di = 100 * pb.rma(plus_dm, n) / atr
    minus_di = 100 * pb.rma(minus_dm, n) / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    adx = pb.rma(100 * (plus_di - minus_di).abs() / denom, n)
    return atr, adx


def trend_of(f):
    e20, e50 = ema(f["close"], 20), ema(f["close"], 50)
    return np.where(
        (f["close"] > e50) & (e20 > e50),
        1,
        np.where((f["close"] < e50) & (e20 < e50), -1, 0),
    )


def attach(df, feats, period):
    """ستون‌های تایم‌فریم بالاتر رو فقط بعد از بسته شدن کندلش به کندل 5 دقیقه‌ای وصل می‌کنه (بدون نگاه به آینده)."""
    f = feats.copy()
    f["t"] = (f.index + period).astype("datetime64[ns, UTC]")
    f = f.reset_index(drop=True).sort_values("t")
    left = pd.DataFrame({"t": df["dt_end"].astype("datetime64[ns, UTC]")})
    m = pd.merge_asof(left, f, on="t")
    for col in feats.columns:
        df[col] = m[col].values


# ---------------------------------------------------------------- strategy
def prepare(df5, use_session):
    df = df5.copy()
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True).astype("datetime64[ns, UTC]")
    df["dt_end"] = df["dt"] + pd.Timedelta(seconds=BAR)
    ohlc = df.set_index("dt")[["open", "high", "low", "close"]]

    def agg(rule):
        return ohlc.resample(rule).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()

    # 4 ساعته: جهت
    h4 = agg("4h")
    h4["trend4"] = trend_of(h4)
    attach(df, h4[["trend4"]], pd.Timedelta(hours=4))

    # 1 ساعته: تایید
    h1 = agg("1h")
    h1["trend1"] = trend_of(h1)
    attach(df, h1[["trend1"]], pd.Timedelta(hours=1))

    # 15 دقیقه: آماده‌سازی
    m15 = agg("15min")
    m15["e20_15"] = ema(m15["close"], 20)
    m15["e50_15"] = ema(m15["close"], 50)
    m15["atr15"], m15["adx15"] = atr_adx(m15)
    m15["up15"] = ((m15["e20_15"] > m15["e50_15"]) & (m15["adx15"] > ADX_MIN)).astype(float)
    m15["dn15"] = ((m15["e20_15"] < m15["e50_15"]) & (m15["adx15"] > ADX_MIN)).astype(float)
    m15["pull_long"] = (
        m15["low"].rolling(PULLBACK_BARS_15).min() <= m15["e20_15"]
    ).astype(float)
    m15["pull_short"] = (
        m15["high"].rolling(PULLBACK_BARS_15).max() >= m15["e20_15"]
    ).astype(float)
    attach(
        df,
        m15[["atr15", "adx15", "up15", "dn15", "pull_long", "pull_short"]],
        pd.Timedelta(minutes=15),
    )
    for col in ("trend4", "trend1", "up15", "dn15", "pull_long", "pull_short"):
        df[col] = df[col].fillna(0)

    # 5 دقیقه: ماشه ورود
    c = df["close"]
    df["e20_5"] = ema(c, 20)
    df["rsi5"] = rsi_of(c)
    trig_long = (
        (c.shift(1) <= df["e20_5"].shift(1)) & (c > df["e20_5"])
        & (df["rsi5"] > 50) & (c > df["open"])
    )
    trig_short = (
        (c.shift(1) >= df["e20_5"].shift(1)) & (c < df["e20_5"])
        & (df["rsi5"] < 50) & (c < df["open"])
    )

    if use_session:
        hours = df["dt"].dt.tz_convert("Europe/London").dt.hour
        sess = (hours >= pb.SESSION_START) & (hours < pb.SESSION_END)
    else:
        sess = pd.Series(True, index=df.index)

    long_raw = (
        (df["trend4"] == 1) & (df["trend1"] == 1) & (df["up15"] == 1)
        & (df["pull_long"] == 1) & trig_long & sess
    )
    short_raw = (
        (df["trend4"] == -1) & (df["trend1"] == -1) & (df["dn15"] == 1)
        & (df["pull_short"] == 1) & trig_short & sess
    )

    atr = df["atr15"]
    swing_low = df["low"].rolling(SWING_BARS).min()
    swing_high = df["high"].rolling(SWING_BARS).max()
    risk_long = c - (swing_low - 0.2 * atr)
    risk_short = (swing_high + 0.2 * atr) - c
    ok_long = long_raw & (risk_long > 0) & (risk_long <= SL_MAX_ATR * atr)
    ok_short = short_raw & (risk_short > 0) & (risk_short <= SL_MAX_ATR * atr)

    risk = pd.Series(np.nan, index=df.index)
    risk[ok_long] = np.maximum(risk_long[ok_long], SL_MIN_ATR * atr[ok_long])
    risk[ok_short] = np.maximum(risk_short[ok_short], SL_MIN_ATR * atr[ok_short])

    df["signal"] = np.where(ok_long, 1, np.where(ok_short, -1, 0))
    df["risk"] = risk
    df["sl"] = np.where(df["signal"] == 1, c - risk, np.where(df["signal"] == -1, c + risk, np.nan))
    df["tp"] = np.where(df["signal"] == 1, c + RR * risk, np.where(df["signal"] == -1, c - RR * risk, np.nan))
    return df


# ---------------------------------------------------------------- messages
def build_message(name, broker, unit, lot_size, b):
    is_buy = b.signal == 1
    side = "BUY" if is_buy else "SELL"
    fa_side = "خرید" if is_buy else "فروش"
    emoji = "🟢" if is_buy else "🔴"
    price, sl, tp, risk = b.close, b.sl, b.tp, b.risk
    age_min = max((time.time() - (b.ts + BAR)) / 60, 0)

    risk_cash = ACCOUNT_USD * RISK_PCT / 100
    units = risk_cash / risk
    if lot_size:
        size_txt = f"{units:.2f} {unit} (حدود {units / lot_size:.3f} لات، اگه هر لات {lot_size} {unit} باشه)"
    else:
        size_txt = f"{units:.4f} {unit}"

    chase = MAX_CHASE_ATR * b.atr15
    if is_buy:
        no_enter = f"بالاتر از {price + chase:.2f}"
        sl_dir, tp_dir = "زیر", "بالای"
        be_price = price + risk
    else:
        no_enter = f"پایین‌تر از {price - chase:.2f}"
        sl_dir, tp_dir = "بالای", "پایین"
        be_price = price - risk

    t4 = "صعودی" if b.trend4 == 1 else "نزولی"
    t1 = "صعودی" if b.trend1 == 1 else "نزولی"
    return (
        f"🚨🚨 سیگنال {fa_side} ({side}) {name} 🚨🚨\n"
        f"{emoji} تحلیل چهار تایم‌فریمی (سیگنال {age_min:.0f} دقیقه پیش)\n"
        "━━━━━━━━━━━━\n"
        f"✅ ۴ ساعته: روند {t4}\n"
        f"✅ ۱ ساعته: تایید {t1}\n"
        f"✅ ۱۵ دقیقه: برگشت به EMA20، قدرت روند (ADX) {b.adx15:.0f}\n"
        f"✅ ۵ دقیقه: بازگشت و بسته شدن کندل در جهت سیگنال، RSI {b.rsi5:.0f}\n"
        "━━━━━━━━━━━━\n"
        f"📍 ورود: Market، حدود {price:.2f}\n"
        f"🛑 حد ضرر (SL): {sl:.2f}  ({risk:.2f} {sl_dir} ورود)\n"
        f"🎯 حد سود (TP): {tp:.2f}  ({RR * risk:.2f} {tp_dir} ورود)\n"
        "⚖️ ریسک به سود: 1 به 2\n"
        f"📦 حجم پیشنهادی: {size_txt}\n"
        f"(ریسک {RISK_PCT:g}٪ از {ACCOUNT_USD} دلار = {risk_cash:.1f} دلار)\n"
        "━━━━━━━━━━━━\n"
        "چطوری وارد شو:\n"
        f"1) توی بروکر یا صرافی، نماد {broker} رو باز کن.\n"
        f"2) سفارش {fa_side} ({side}) از نوع Market بذار.\n"
        f"3) SL و TP رو بر اساس فاصله‌ها از قیمت واقعی ورود خودت بذار: "
        f"SL {risk:.2f} {sl_dir} ورود، TP {RR * risk:.2f} {tp_dir} ورود. "
        "(قیمت بروکر ممکنه با این ربات فرق داشته باشه.)\n"
        f"4) اگه قیمت بروکرت الان {no_enter} بود، وارد نشو؛ دیر شده.\n"
        f"5) وقتی قیمت به {be_price:.2f} رسید، SL رو بیار روی نقطه ورود.\n"
        "6) SL رو هیچ‌وقت دورتر نکن.\n\n"
        "⚠️ تضمین سود نیست؛ بعضی سیگنال‌ها حد ضرر می‌خورن."
    )


def analyze(name, df, broker, unit, lot_size):
    b = df.iloc[-1]
    t4 = {1: "صعودی", -1: "نزولی", 0: "خنثی"}[int(b.trend4)]
    t1 = {1: "صعودی", -1: "نزولی", 0: "خنثی"}[int(b.trend1)]
    aligned = "هم‌جهت" if (b.trend4 == b.trend1 and b.trend4 != 0) else "ناهم‌جهت"
    status = (
        f"{name}: {b.close:.2f} | ۴س {t4} | ۱س {t1} ({aligned}) | "
        f"ADX۱۵ {b.adx15:.0f} | RSI۵ {b.rsi5:.0f}"
    )
    fresh = time.time() - (b.ts + BAR) <= FRESH_SECONDS
    if fresh and b.signal != 0:
        return build_message(name, broker, unit, lot_size, b), status
    return None, status


# ---------------------------------------------------------------- main
def main():
    test = "--test" in sys.argv
    statuses, errors, signals, bt_lines, cmp_lines = [], [], [], [], []
    all5, all15 = [], []

    for name, ticker, use_session, broker, unit, lot_size in SYMBOLS:
        try:
            df = prepare(fetch5(ticker), use_session)
            if len(df) < 1500:
                raise RuntimeError("داده کافی نیست")
            msg, status = analyze(name, df, broker, unit, lot_size)
            statuses.append(status)
            if msg:
                signals.append(msg)
            if test:
                pb.MAX_HOLD_BARS, pb.FRICTION_R = BT_HOLD_BARS, BT_FRICTION_R
                res5 = pb.backtest(df)
                all5 += res5
                bt_lines.append(f"{name}: {pb.summarize(res5)}")
                try:  # مقایسه با نسخه 15 دقیقه‌ای
                    pb.MAX_HOLD_BARS, pb.FRICTION_R = 96, 0.1
                    res15 = pb.backtest(pb.prepare(pb.fetch(ticker), use_session))
                    all15 += res15
                    cmp_lines.append(f"{name}: {pb.summarize(res15)}")
                except Exception as e:
                    cmp_lines.append(f"{name}: مقایسه ممکن نشد ({e})")
        except Exception as e:  # یک نماد خراب نباید بقیه رو خراب کنه
            errors.append(f"{name}: {e}")
            print("error:", name, e)

    for msg in signals:
        pb.send(msg)
        print("signal sent")

    if test:
        text = "✅ ربات چهار تایم‌فریمی کار می‌کنه.\n" + "\n".join(statuses)
        text += "\n\n📈 بک‌تست ۶۰ روز اخیر، نسخه ۴ تایم‌فریمی (ورود ۵ دقیقه‌ای):\n" + "\n".join(bt_lines)
        if len(bt_lines) > 1:
            text += f"\nمجموع همه: {pb.summarize(all5)}"
        text += "\n\nبرای مقایسه، نسخه قبلی (ورود ۱۵ دقیقه‌ای):\n" + "\n".join(cmp_lines)
        if len(cmp_lines) > 1:
            text += f"\nمجموع همه: {pb.summarize(all15)}"
        text += (
            "\n\nR یعنی واحد ریسک (1R = ضرر یک معامله). PF یعنی جمع سودها تقسیم بر جمع ضررها. "
            "هزینه اسپرد در نسخه ۵ دقیقه‌ای ۰.۱۵R و در ۱۵ دقیقه‌ای ۰.۱R فرض شده. "
            "تعداد معامله‌ها کمه و گذشته آینده رو تضمین نمی‌کنه."
        )
        if errors:
            text += "\n\n⚠️ خطا:\n" + "\n".join(errors)
        pb.send(text)
        print("test message sent")

    if errors and len(errors) == len(SYMBOLS):
        raise RuntimeError("همه نمادها خطا دادن")
    if not signals:
        print("no signal")


if __name__ == "__main__":
    main()
