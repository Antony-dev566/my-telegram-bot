"""
Telegram crypto signal bot (Pocket Option).
Signals are educational alerts, not financial advice.
"""
import os
import asyncio
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List

import ccxt
import pandas as pd
import ta
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler,
    ContextTypes, MessageHandler, filters,
)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("signal-bot")

TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN")
         or os.environ.get("BOT_TOKEN")
         or os.environ.get("TELEGRAM_TOKEN")
         or "")
if not TOKEN:
    raise RuntimeError("Токен не найден в переменных окружения")

MSK = timezone(timedelta(hours=3))
SYMBOLS = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT",
           "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LTC/USDT"]
TIMEFRAMES = ["1m", "5m", "15m", "1h"]
SCAN_EVERY_SECONDS = 300      # как часто авто-рассылка (5 мин)
CONFIDENCE_THRESHOLD = 50     # снижен с 60 -> сигналы будут появляться

exchange = ccxt.bybit({"enableRateLimit": True, "timeout": 15000})
subscribers: Dict[int, dict] = {}
signal_history: List[Dict] = []


def fetch_candles(symbol: str, timeframe: str, limit: int = 250) -> pd.DataFrame:
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low = df["close"], df["high"], df["low"]
    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()
    macd = ta.trend.MACD(close)
    df["macd"] = macd.macd(); df["macd_signal"] = macd.macd_signal(); df["macd_hist"] = macd.macd_diff()
    df["ema20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()
    df["ema200"] = ta.trend.EMAIndicator(close, window=200).ema_indicator()
    df["atr"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()
    st = ta.momentum.StochasticOscillator(high, low, close)
    df["stoch_k"] = st.stoch(); df["stoch_d"] = st.stoch_signal()
    return df


def generate_signal(df: pd.DataFrame, symbol: str, timeframe: str) -> Dict:
    last, prev = df.iloc[-2], df.iloc[-3]
    price = float(last["close"]); atr = float(last["atr"]); rsi = float(last["rsi"])
    score = 0
    score += 1 if price > float(last["ema20"]) else -1
    score += 1 if float(last["ema20"]) > float(last["ema50"]) else -1
    score += 1 if float(last["ema50"]) > float(last["ema200"]) else -1
    if float(last["macd_hist"]) > 0 and float(last["macd_hist"]) > float(prev["macd_hist"]):
        score += 1
    elif float(last["macd_hist"]) < 0 and float(last["macd_hist"]) < float(prev["macd_hist"]):
        score -= 1
    if rsi < 30: score += 1
    elif rsi > 70: score -= 1
    elif rsi > 50: score += 0.5
    else: score -= 0.5
    sk, sd = float(last["stoch_k"]), float(last["stoch_d"])
    if sk < 20 and sk > sd: score += 1
    elif sk > 80 and sk < sd: score -= 1

    side = "CALL 🟢" if score >= 3 else ("PUT 🔴" if score <= -3 else "HOLD ⚪")
    confidence = min(100, int(abs(score) / 6 * 100))
    if "CALL" in side: entry, stop, target = price, price - 1.5*atr, price + 2.0*atr
    elif "PUT" in side: entry, stop, target = price, price + 1.5*atr, price - 2.0*atr
    else: entry = stop = target = price
    candle_time = datetime.fromtimestamp(df["time"].iloc[-2], tz=timezone.utc).astimezone(MSK)
    return {"symbol": symbol, "timeframe": timeframe, "side": side, "price": price,
            "entry": entry, "stop": stop, "target": target, "rsi": rsi,
            "macd_hist": float(last["macd_hist"]), "score": score,
            "confidence": confidence, "time": candle_time}


def fmt(x: float) -> str:
    return f"{x:,.6f}".rstrip("0").rstrip(".")


def render(s: Dict) -> str:
    return (f"📊 *{s['side']}* — {s['symbol']} [{s['timeframe']}]\n"
            f"⏰ {s['time'].strftime('%d.%m %H:%M')} МСК\n\n"
            f"💰 Вход: {fmt(s['entry'])}\n🛑 Stop: {fmt(s['stop'])}\n✅ Цель: {fmt(s['target'])}\n\n"
            f"📈 RSI(14): {s['rsi']:.1f} | Score: {s['score']}/6 | Уверенность: {s['confidence']}%\n\n"
            f"⚠️ _Образовательный сигнал, не фин. рекомендация._")


async def scan_all(timeframe: str = "5m") -> List[Dict]:
    global signal_history
    results = []
    for symbol in SYMBOLS:
        try:
            df = await asyncio.to_thread(fetch_candles, symbol, timeframe)
            df = await asyncio.to_thread(compute_indicators, df)
            sig = generate_signal(df, symbol, timeframe)
            if sig["confidence"] >= CONFIDENCE_THRESHOLD and "HOLD" not in sig["side"]:
                results.append(sig)
                signal_history.append(sig)
        except Exception as e:
            log.error("Ошибка по %s %s: %s", symbol, timeframe, e)
    results.sort(key=lambda x: x["confidence"], reverse=True)
    if len(signal_history) > 500:
        signal_history = signal_history[-500:]
    return results


def main_keyboard(user: dict):
    auto_label = "⏸ Пауза авто" if user.get("auto") else "▶️ Включить авто"
    return [[InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
            [InlineKeyboardButton(auto_label, callback_data="toggle_auto")],
            [InlineKeyboardButton(f"🔄 ТФ: {user.get('tf','5m')}", callback_data="tf_menu")]]


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    # НЕ затираем выбранный ТФ/авто при повторном /start
    if chat_id not in subscribers:
        subscribers[chat_id] = {"tf": "5m", "auto": True}
    user = subscribers[chat_id]
    await update.message.reply_text(
        f"👋 *Бот сигналов для Pocket Option*\n\n"
        f"Текущий ТФ анализа: *{user['tf']}*\n"
        f"Авто-рассылка каждые 5 мин: *{'ВКЛ ✅' if user['auto'] else 'ВЫКЛ ⏸'}*\n\n"
        f"⚠️ Сигналы образовательные. Не фин. рекомендация.",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(main_keyboard(user)),
    )


async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    tf = subscribers.setdefault(chat_id, {"tf": "5m", "auto": True})["tf"]
    msg = await update.message.reply_text("⏳ Сканирую рынок...")
    results = await scan_all(tf)
    if not results:
        await msg.edit_text(f"😴 Сильных сигналов на *{tf}* сейчас нет.", parse_mode="Markdown")
        return
    text = f"🔔 *Топ-{min(5,len(results))} сигналов* [{tf}]\n\n"
    for s in results[:5]:
        text += render(s) + "\n\n" + "─" * 25 + "\n\n"
    await msg.edit_text(text, parse_mode="Markdown")


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id
    user = subscribers.setdefault(chat_id, {"tf": "5m", "auto": True})

    if query.data == "signal_now":
        await query.edit_message_text("⏳ Сканирую рынок...")
        results = await scan_all(user["tf"])
        if not results:
            await query.edit_message_text(f"😴 Сильных сигналов на {user['tf']} сейчас нет.",
                                          reply_markup=InlineKeyboardMarkup(main_keyboard(user)))
            return
        text = ""
        for s in results[:5]:
            text += render(s) + "\n\n" + "─" * 25 + "\n\n"
        await query.edit_message_text(text, parse_mode="Markdown",
                                      reply_markup=InlineKeyboardMarkup(main_keyboard(user)))

    elif query.data == "toggle_auto":
        user["auto"] = not user["auto"]
        await query.edit_message_text(
            f"Авто-рассылка: {'ВКЛ ✅ (каждые 5 мин)' if user['auto'] else 'ВЫКЛ ⏸'}",
            reply_markup=InlineKeyboardMarkup(main_keyboard(user)))

    elif query.data == "tf_menu":
        kb = [[InlineKeyboardButton(tf, callback_data=f"tf_{tf}")] for tf in TIMEFRAMES]
        kb.append([InlineKeyboardButton("◀️ Назад", callback_data="back")])
        await query.edit_message_text("Выбери таймфрейм анализа:", reply_markup=InlineKeyboardMarkup(kb))

    elif query.data.startswith("tf_"):
        user["tf"] = query.data[3:]
        await query.edit_message_text(f"✅ Таймфрейм: *{user['tf']}*", parse_mode="Markdown",
                                      reply_markup=InlineKeyboardMarkup(main_keyboard(user)))

    elif query.data == "back":
        await query.edit_message_text("Выбери действие:",
                                      reply_markup=InlineKeyboardMarkup(main_keyboard(user)))


async def auto_send(context: ContextTypes.DEFAULT_TYPE):
    for chat_id, user in list(subscribers.items()):
        if not user.get("auto"):
            continue
        results = await scan_all(user.get("tf", "5m"))
        if not results:
            continue
        text = f"🔔 *Авто-сигналы* [{user.get('tf','5m')}]\n\n"
        for s in results[:3]:
            text += render(s) + "\n\n" + "─" * 25 + "\n\n"
        try:
            await context.bot.send_message(chat_id, text, parse_mode="Markdown")
        except Exception as e:
            log.error("Ошибка отправки в %s: %s", chat_id, e)


def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CallbackQueryHandler(callback_handler))  # ПЕРВЫМ
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND,
                                   lambda u, c: u.message.reply_text("Используй кнопки 👇 или /signal")))
    app.job_queue.run_repeating(auto_send, interval=SCAN_EVERY_SECONDS, first=30)
    log.info("Бот запущен. Токен длина=%s", len(TOKEN))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
