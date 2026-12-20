"""
Telegram chat bot: reads new messages and answers with the current status of
gold / ethereum / bitcoin, using the same logic as pro_bot.py.
Run every 5 minutes on GitHub Actions. Only answers messages from TG_CHAT_ID.
Needs pro_bot.py in the same folder. Env vars: TG_TOKEN, TG_CHAT_ID
"""
import os
import time

import requests

import pro_bot as pb

TOKEN = os.environ["TG_TOKEN"]
ALLOWED_CHAT = str(os.environ["TG_CHAT_ID"])
API = f"https://api.telegram.org/bot{TOKEN}"

# اسم نمایشی -> مشخصات از pro_bot
BY_NAME = {s[0]: s for s in pb.SYMBOLS}

ALIASES = {
    "طلا": ["طلا", "gold", "xau", "xauusd"],
    "اتریوم": ["اتریوم", "اتریم", "eth", "ethereum"],
    "بیت‌کوین": ["بیتکوین", "بیتکویین", "btc", "bitcoin"],
}
ALL_WORDS = ["همه", "all"]
MAX_MESSAGES = 5
RECENT_SIGNAL_MIN = 240  # آخرین سیگنال تا 4 ساعت اخیر نشون داده میشه

HELP = (
    "من این دستورها رو می‌فهمم:\n"
    "• طلا\n• اتریوم\n• بیت‌کوین\n• همه\n\n"
    "یکی رو بنویس تا وضعیت لحظه‌ای‌ش رو بفرستم. "
    "جواب بعد از چند دقیقه میاد، چون ربات هر ۵ دقیقه یه بار پیام‌ها رو چک می‌کنه."
)


def normalize(text):
    t = text.lower().replace("ي", "ی").replace("ك", "ک")
    for ch in ("\u200c", " ", "\u200f", "\u200e"):
        t = t.replace(ch, "")
    return t


def parse_command(text):
    t = normalize(text)
    if any(w in t for w in ALL_WORDS):
        return list(BY_NAME)
    found = [n for n, words in ALIASES.items() if n in BY_NAME and any(w in t for w in words)]
    return found or None


def describe(name):
    _, ticker, use_session, broker, _unit, _lot = BY_NAME[name]
    df = pb.prepare(pb.fetch(ticker), use_session)
    if len(df) < 300:
        raise RuntimeError("داده کافی نیست")

    b = df.iloc[-1]
    now = time.time()
    age_min = max((now - (b.ts + pb.BAR_SECONDS)) / 60, 0)
    trend = {1: "صعودی", -1: "نزولی", 0: "خنثی"}[int(b.trend)]
    adx_txt = "خوب" if b.adx > pb.ADX_MIN else "ضعیف"

    lines = [
        f"📊 {name} ({broker})",
        f"قیمت: {b.close:.2f} (آخرین کندل ۱۵ دقیقه‌ای بسته‌شده، {age_min:.0f} دقیقه پیش)",
        f"روند ۴ ساعته: {trend}",
        f"قدرت روند (ADX): {b.adx:.0f} ({adx_txt})",
        f"RSI: {b.rsi:.0f}",
        f"EMA20: {b.ema_f:.2f} | EMA50: {b.ema_s:.2f}",
    ]

    # آخرین سیگنال تو 4 ساعت اخیر
    sig_idx = df.index[df["signal"] != 0]
    shown = False
    if len(sig_idx):
        i = int(sig_idx[-1])
        r = df.iloc[i]
        sig_age = (now - (r.ts + pb.BAR_SECONDS)) / 60
        if sig_age <= RECENT_SIGNAL_MIN:
            side = "خرید (BUY)" if r.signal == 1 else "فروش (SELL)"
            after = df.iloc[i + 1:]
            if r.signal == 1:
                hit_sl = (after["low"] <= r.sl).any()
                hit_tp = (after["high"] >= r.tp).any()
            else:
                hit_sl = (after["high"] >= r.sl).any()
                hit_tp = (after["low"] <= r.tp).any()
            state = "حد ضرر خورده" if hit_sl else ("حد سود خورده" if hit_tp else "هنوز باز")
            tag = "🚨 سیگنال تازه" if sig_age <= 20 else "آخرین سیگنال"
            lines.append(
                f"{tag}: {side}، {sig_age:.0f} دقیقه پیش | ورود ≈ {r.close:.2f} | "
                f"SL {r.sl:.2f} | TP {r.tp:.2f} | وضعیت: {state}"
            )
            if sig_age > 20 and state == "هنوز باز":
                lines.append("⚠️ از سیگنال چند دقیقه گذشته؛ اگه قیمت از ورود دور شده، وارد نشو.")
            shown = True

    if not shown:
        why = []
        if int(b.trend) == 0:
            why.append("روند ۴ ساعته خنثیه")
        if b.adx <= pb.ADX_MIN:
            why.append("قدرت روند ضعیفه")
        if not why:
            why.append("منتظر برگشت کوتاه (پولبک) و تایید ورود")
        lines.append("سیگنال ورود: فعلاً ندارد (" + "، ".join(why) + ").")

    if age_min > 120:
        lines.append("⚠️ آخرین کندل قدیمیه؛ بازار احتمالاً بسته‌ست.")
    return "\n".join(lines)


def get_updates(offset=None):
    params = {"timeout": 0, "allowed_updates": '["message"]'}
    if offset is not None:
        params["offset"] = offset
    r = requests.get(f"{API}/getUpdates", params=params, timeout=20)
    r.raise_for_status()
    return r.json()["result"]


def send(chat_id, text):
    r = requests.post(
        f"{API}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    r.raise_for_status()


def main():
    updates = get_updates()
    if not updates:
        print("no new messages")
        return

    # اول پیام‌ها رو تایید می‌کنیم تا دوباره جواب داده نشن
    get_updates(offset=max(u["update_id"] for u in updates) + 1)

    for u in updates[-MAX_MESSAGES:]:
        msg = u.get("message")
        if not msg or "text" not in msg:
            continue
        chat_id = str(msg["chat"]["id"])
        if chat_id != ALLOWED_CHAT:
            print("ignored message from another chat")
            continue

        names = parse_command(msg["text"])
        if not names:
            send(chat_id, HELP)
            continue

        parts = []
        for name in names:
            try:
                parts.append(describe(name))
            except Exception as e:
                parts.append(f"⚠️ {name}: نتونستم اطلاعات رو بگیرم ({e})")
        send(chat_id, "\n\n".join(parts))
        print("replied:", names)


if __name__ == "__main__":
    main()
