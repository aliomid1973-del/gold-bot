"""
Improved multi-timeframe signal bot.
Requires pro_bot.py in the same folder and its existing configuration:
SYMBOLS, ACCOUNT_USD, RISK_PCT, SESSION_START, SESSION_END, send().
Data source: Yahoo Finance (reference feed; broker prices may differ).
Run: python cascade_bot.py
Test: python cascade_bot.py --test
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
BAR_SECONDS = 300
FRESH_SECONDS = 330
ADX_MIN = 20
MIN_DI_GAP = 3.0
PULLBACK_BARS = 4
SWING_BARS = 24
SL_MIN_ATR = 0.8
SL_MAX_ATR = 2.2
RR = 2.0
MAX_CHASE_ATR = 0.15
MIN_CLOUD_GAP_ATR = 0.05
RSI_BUY_MIN, RSI_BUY_MAX = 52, 68
RSI_SELL_MIN, RSI_SELL_MAX = 32, 48
BT_HOLD_BARS = 288
BT_FRICTION_R = 0.15


def fetch5(ticker):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    response = requests.get(
        url,
        params={"interval": INTERVAL, "range": RANGE},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    frame = pd.DataFrame({
        "ts": result["timestamp"],
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
    }).dropna()
    if frame.empty:
        raise RuntimeError("داده قیمت دریافت نشد")
    # حذف کندل جاری که هنوز بسته نشده است
    if frame.iloc[-1]["ts"] + BAR_SECONDS > time.time():
        frame = frame.iloc[:-1]
    if frame.empty:
        raise RuntimeError("کندل بسته‌شده‌ای در داده وجود ندارد")
    return frame.reset_index(drop=True)


def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def rma(series, period):
    # Wilder smoothing, compatible with the original bot's method
    return pb.rma(series, period)


def rsi_of(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period).replace(0, np.nan)
    rs = avg_gain / avg_loss
    return (100 - 100 / (1 + rs)).fillna(50)


def indicators(frame, period=14):
    high, low, close = frame["high"], frame["low"], frame["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = rma(tr, period)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=frame.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=frame.index,
    )
    plus_di = 100 * rma(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100 * rma(minus_dm, period) / atr.replace(0, np.nan)
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    adx = rma(dx, period)
    return atr, adx, plus_di, minus_di


def trend_of(frame):
    fast = ema(frame["close"], 20)
    slow = ema(frame["close"], 50)
    return np.where(
        (frame["close"] > slow) & (fast > slow), 1,
        np.where((frame["close"] < slow) & (fast < slow), -1, 0)
    )


def add_higher_timeframe(base, higher, column, duration):
    """Attach only completed higher-timeframe candles to 5m bars."""
    temp = higher[[column]].copy()
    temp["available_at"] = temp.index + duration
    temp = temp.reset_index(drop=True).sort_values("available_at")
    left = pd.DataFrame({"available_at": base["dt_end"]})
    merged = pd.merge_asof(left, temp, on="available_at", direction="backward")
    base[column] = merged[column].to_numpy()


def prepare(raw, use_session):
    df = raw.copy()
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["dt_end"] = df["dt"] + pd.Timedelta(seconds=BAR_SECONDS)
    ohlc = df.set_index("dt")[["open", "high", "low", "close"]]

    def aggregate(rule):
        return ohlc.resample(rule, label="left", closed="left").agg({
            "open": "first", "high": "max", "low": "min", "close": "last"
        }).dropna()

    # H4 and H1 direction filters
    h4 = aggregate("4h")
    h4["trend4"] = trend_of(h4)
    add_higher_timeframe(df, h4, "trend4", pd.Timedelta(hours=4))

    h1 = aggregate("1h")
    h1["trend1"] = trend_of(h1)
    add_higher_timeframe(df, h1, "trend1", pd.Timedelta(hours=1))

    # M15 setup: EMA alignment, ADX direction and Ichimoku cloud
    m15 = aggregate("15min")
    m15["ema20"] = ema(m15["close"], 20)
    m15["ema50"] = ema(m15["close"], 50)
    m15["atr15"], m15["adx15"], m15["plus_di"], m15["minus_di"] = indicators(m15)

    tenkan = (m15["high"].rolling(9).max() + m15["low"].rolling(9).min()) / 2
    kijun = (m15["high"].rolling(26).max() + m15["low"].rolling(26).min()) / 2
    span_a = (tenkan + kijun) / 2
    span_b = (m15["high"].rolling(52).max() + m15["low"].rolling(52).min()) / 2
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)

    m15["ichi_bull"] = (
        (m15["close"] > cloud_top) & (tenkan > kijun) & (span_a > span_b)
    ).astype(float)
    m15["ichi_bear"] = (
        (m15["close"] < cloud_bottom) & (tenkan < kijun) & (span_a < span_b)
    ).astype(float)
    m15["up15"] = (
        (m15["ema20"] > m15["ema50"]) &
        (m15["adx15"] >= ADX_MIN) &
        (m15["plus_di"] > m15["minus_di"] + MIN_DI_GAP) &
        (m15["ichi_bull"] == 1)
    ).astype(float)
    m15["dn15"] = (
        (m15["ema20"] < m15["ema50"]) &
        (m15["adx15"] >= ADX_MIN) &
        (m15["minus_di"] > m15["plus_di"] + MIN_DI_GAP) &
        (m15["ichi_bear"] == 1)
    ).astype(float)
    m15["pull_long"] = (
        m15["low"].rolling(PULLBACK_BARS).min() <= m15["ema20"] * 1.001
    ).astype(float)
    m15["pull_short"] = (
        m15["high"].rolling(PULLBACK_BARS).max() >= m15["ema20"] * 0.999
    ).astype(float)

    cols = [
        "atr15", "adx15", "plus_di", "minus_di",
        "up15", "dn15", "pull_long", "pull_short",
        "ichi_bull", "ichi_bear",
    ]
    add_higher_timeframe(df, m15, cols[0], pd.Timedelta(minutes=15))
    # Attach the remaining M15 fields using the same closed-candle rule
    for col in cols[1:]:
        add_higher_timeframe(df, m15, col, pd.Timedelta(minutes=15))

    for col in ["trend4", "trend1", "up15", "dn15", "pull_long", "pull_short",
                "ichi_bull", "ichi_bear"]:
        df[col] = df[col].fillna(0)

    # M5 trigger: closed candle, EMA recross, RSI and MACD confirmation
    close = df["close"]
    df["ema20_5"] = ema(close, 20)
    df["rsi5"] = rsi_of(close)
    macd_line = ema(close, 12) - ema(close, 26)
    macd_signal = ema(macd_line, 9)
    df["macd_hist"] = macd_line - macd_signal

    bullish_candle = (close > df["open"]) & (close > close.shift(1))
    bearish_candle = (close < df["open"]) & (close < close.shift(1))
    trigger_buy = (
        (close.shift(1) <= df["ema20_5"].shift(1)) &
        (close > df["ema20_5"]) &
        df["rsi5"].between(RSI_BUY_MIN, RSI_BUY_MAX) &
        (df["macd_hist"] > 0) & bullish_candle
    )
    trigger_sell = (
        (close.shift(1) >= df["ema20_5"].shift(1)) &
        (close < df["ema20_5"]) &
        df["rsi5"].between(RSI_SELL_MIN, RSI_SELL_MAX) &
        (df["macd_hist"] < 0) & bearish_candle
    )

    if use_session:
        hours = df["dt"].dt.tz_convert("Europe/London").dt.hour
        session = (hours >= pb.SESSION_START) & (hours < pb.SESSION_END)
    else:
        session = pd.Series(True, index=df.index)

    # Diagnostic flags expose existing filters; they do not relax any condition.
    df["trigger_buy"] = trigger_buy.astype(int)
    df["trigger_sell"] = trigger_sell.astype(int)
    df["session_ok"] = session.astype(int)

    buy_raw = (
        (df["trend4"] == 1) & (df["trend1"] == 1) &
        (df["up15"] == 1) & (df["pull_long"] == 1) &
        trigger_buy & session
    )
    sell_raw = (
        (df["trend4"] == -1) & (df["trend1"] == -1) &
        (df["dn15"] == 1) & (df["pull_short"] == 1) &
        trigger_sell & session
    )

    atr = df["atr15"]
    swing_low = df["low"].rolling(SWING_BARS).min()
    swing_high = df["high"].rolling(SWING_BARS).max()
    risk_buy = close - (swing_low - 0.2 * atr)
    risk_sell = (swing_high + 0.2 * atr) - close

    ok_buy = buy_raw & (risk_buy > 0) & (risk_buy <= SL_MAX_ATR * atr)
    ok_sell = sell_raw & (risk_sell > 0) & (risk_sell <= SL_MAX_ATR * atr)

    risk = pd.Series(np.nan, index=df.index)
    risk.loc[ok_buy] = np.maximum(risk_buy.loc[ok_buy], SL_MIN_ATR * atr.loc[ok_buy])
    risk.loc[ok_sell] = np.maximum(risk_sell.loc[ok_sell], SL_MIN_ATR * atr.loc[ok_sell])

    df["signal"] = np.where(ok_buy, 1, np.where(ok_sell, -1, 0))
    df["risk"] = risk
    df["sl"] = np.where(
        df["signal"] == 1, close - risk,
        np.where(df["signal"] == -1, close + risk, np.nan)
    )
    df["tp"] = np.where(
        df["signal"] == 1, close + RR * risk,
        np.where(df["signal"] == -1, close - RR * risk, np.nan)
    )
    return df


def build_message(name, broker, unit, lot_size, bar):
    is_buy = int(bar.signal) == 1
    side = "BUY" if is_buy else "SELL"
    fa_side = "خرید" if is_buy else "فروش"
    emoji = "🟢" if is_buy else "🔴"
    price, sl, tp, risk = float(bar.close), float(bar.sl), float(bar.tp), float(bar.risk)
    age = max((time.time() - (float(bar.ts) + BAR_SECONDS)) / 60, 0)
    risk_cash = ACCOUNT_USD * RISK_PCT / 100
    units = risk_cash / risk if risk > 0 else 0
    size = (
        f"{units:.2f} {unit} (حدود {units / lot_size:.3f} لات)"
        if lot_size else f"{units:.4f} {unit}"
    )
    chase = MAX_CHASE_ATR * float(bar.atr15)
    no_enter = f"بالاتر از {price + chase:.2f}" if is_buy else f"پایین‌تر از {price - chase:.2f}"
    be = price + risk if is_buy else price - risk
    return (
        f"🚨 سیگنال {fa_side} ({side}) {name} 🚨\n"
        f"{emoji} تحلیل چندتایم‌فریمی | کندل بسته‌شده، {age:.0f} دقیقه قبل\n"
        "━━━━━━━━━━━━\n"
        f"✅ روند ۴ساعته و ۱ساعته هم‌جهت\n"
        f"✅ ایچیموکو ۱۵دقیقه: تأیید {'صعودی' if is_buy else 'نزولی'}\n"
        f"✅ ADX۱۵: {bar.adx15:.1f} | DI+: {bar.plus_di:.1f} | DI-: {bar.minus_di:.1f}\n"
        f"✅ RSI۵: {bar.rsi5:.1f} | MACD: تأیید جهت\n"
        "━━━━━━━━━━━━\n"
        f"📍 قیمت مرجع ورود: {price:.2f}\n"
        f"🛑 حد ضرر: {sl:.2f}\n"
        f"🎯 حد سود: {tp:.2f}\n"
        f"⚖️ نسبت سود به زیان هدف: 1:{RR:g}\n"
        f"📦 حجم محاسباتی: {size}\n"
        f"ریسک محاسباتی: {RISK_PCT:g}% از {ACCOUNT_USD:g} دلار\n"
        "━━━━━━━━━━━━\n"
        f"⚠️ اگر قیمت بروکر از مرز {no_enter} عبور کرده، وارد نشو.\n"
        f"در حرکت به اندازه 1R، امکان انتقال حد ضرر به نقطه ورود بررسی شود: {be:.2f}\n"
        "قیمت منبع Yahoo ممکن است با بروکر متفاوت باشد؛ SL/TP را با قیمت واقعی بروکر تنظیم کن.\n"
        "این سیگنال تضمین سود نیست؛ ابتدا در حساب آزمایشی ارزیابی شود."
    )


def analyze(name, frame, broker, unit, lot_size):
    bar = frame.iloc[-1]

    direction4 = {1: "صعودی", -1: "نزولی", 0: "خنثی"}.get(
        int(bar.trend4), "خنثی"
    )
    direction1 = {1: "صعودی", -1: "نزولی", 0: "خنثی"}.get(
        int(bar.trend1), "خنثی"
    )
    ichi = (
        "صعودی" if int(bar.ichi_bull) == 1
        else "نزولی" if int(bar.ichi_bear) == 1
        else "بدون تأیید"
    )

    age_seconds = time.time() - (float(bar.ts) + BAR_SECONDS)
    age_minutes = max(age_seconds / 60, 0)
    fresh = 0 <= age_seconds <= FRESH_SECONDS

    status = (
        f"{name}: {bar.close:.4f} | ۴س {direction4} | ۱س {direction1} | "
        f"ADX۱۵ {bar.adx15:.1f} | RSI۵ {bar.rsi5:.1f} | "
        f"ایچیموکو {ichi} | سن کندل M5: {age_minutes:.1f} دقیقه"
    )

    if fresh and int(bar.signal) != 0 and pd.notna(bar.risk):
        return build_message(name, broker, unit, lot_size, bar), status

    buy_blockers = []
    sell_blockers = []

    if int(bar.trend4) != 1:
        buy_blockers.append("روند H4 صعودی نیست")
    if int(bar.trend1) != 1:
        buy_blockers.append("روند H1 صعودی نیست")
    if int(bar.up15) != 1:
        buy_blockers.append("تأیید صعودی M15/ایچیموکو/ADX/DI کامل نیست")
    if int(bar.pull_long) != 1:
        buy_blockers.append("پولبک خرید کامل نیست")
    if int(bar.trigger_buy) != 1:
        buy_blockers.append("تریگر خرید M5 تأیید نشده")
    if int(bar.session_ok) != 1:
        buy_blockers.append("خارج از ساعت مجاز نماد")

    if int(bar.trend4) != -1:
        sell_blockers.append("روند H4 نزولی نیست")
    if int(bar.trend1) != -1:
        sell_blockers.append("روند H1 نزولی نیست")
    if int(bar.dn15) != 1:
        sell_blockers.append("تأیید نزولی M15/ایچیموکو/ADX/DI کامل نیست")
    if int(bar.pull_short) != 1:
        sell_blockers.append("پولبک فروش کامل نیست")
    if int(bar.trigger_sell) != 1:
        sell_blockers.append("تریگر فروش M5 تأیید نشده")
    if int(bar.session_ok) != 1:
        sell_blockers.append("خارج از ساعت مجاز نماد")

    if not fresh:
        status += (
            f" | ⛔ کندل بسته‌شده تازه نیست ({age_minutes:.1f} دقیقه؛ "
            f"حد مجاز {FRESH_SECONDS / 60:.1f} دقیقه)"
        )
    else:
        if not buy_blockers:
            buy_blockers.append("شرایط ورود برقرار است اما فیلتر ریسک/حدضرر سیگنال را رد کرده")
        if not sell_blockers:
            sell_blockers.append("شرایط ورود برقرار است اما فیلتر ریسک/حدضرر سیگنال را رد کرده")
        status += (
            " | بدون ورود | موانع خرید: " + "، ".join(buy_blockers)
            + " | موانع فروش: " + "، ".join(sell_blockers)
        )

    return None, status


def main():
    test_mode = "--test" in sys.argv
    statuses, errors, signals, backtest_lines, all_trades = [], [], [], [], []
    for name, ticker, use_session, broker, unit, lot_size in SYMBOLS:
        try:
            frame = prepare(fetch5(ticker), use_session)
            if len(frame) < 1500:
                raise RuntimeError("داده کافی برای تحلیل چندتایم‌فریمی نیست")
            message, status = analyze(name, frame, broker, unit, lot_size)
            statuses.append(status)
            print(status)
            if message:
                signals.append(message)
            if test_mode:
                pb.MAX_HOLD_BARS = BT_HOLD_BARS
                pb.FRICTION_R = BT_FRICTION_R
                trades = pb.backtest(frame)
                all_trades.extend(trades)
                backtest_lines.append(f"{name}: {pb.summarize(trades)}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            print("error:", name, exc)

    # In test mode, NEVER send trade-entry alerts.
    if not test_mode:
        for message in signals:
            pb.send(message)
            print("signal sent")

    if test_mode:
        report = "🧪 گزارش آزمایشی ربات چندتایم‌فریمی\n" + (
            "\n".join(statuses) if statuses else "داده‌ای برای تحلیل دریافت نشد."
        )
        report += "\n\nتعداد سیگنال‌های تازه: " + str(len(signals))
        report += "\n\n📊 بک‌تست ۶۰ روز اخیر (نتیجه گذشته، نه پیش‌بینی آینده):\n"
        report += "\n".join(backtest_lines) if backtest_lines else "نتیجه بک‌تست در دسترس نیست."
        if all_trades:
            report += f"\nمجموع نمادها: {pb.summarize(all_trades)}"
        report += (
            f"\nهزینه فرضی معاملات: {BT_FRICTION_R}R | "
            "تعداد معاملات و عملکرد گذشته تضمین‌کننده نتیجه آینده نیست."
        )
        if errors:
            report += "\n\n⚠️ خطاها:\n" + "\n".join(errors)
        pb.send(report)
        print("test report sent")

    if errors and len(errors) == len(SYMBOLS):
        raise RuntimeError("دریافت داده یا تحلیل همه نمادها ناموفق بود")
    if not signals:
        print("no signal; see per-symbol diagnostics above")


if __name__ == "__main__":
    main()
