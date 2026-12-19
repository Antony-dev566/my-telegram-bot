"""
Telegram crypto signal bot (Pocket Option compatible).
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
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ─── Логирование ───────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("signal-bot")

# ─── Конфигурация ──────────────────────────────────────────────────────────
TOKEN = (
    os.environ.get("TELEGRAM_BOT_TOKEN")
    or os.environ.get("BOT_TOKEN")
    or os.environ.get("TELEGRAM_TOKEN")
    or ""
)
if not TOKEN:
    raise RuntimeError("Токен не найден в переменных окружения")

# Таймзона МСК (UTC+3)
MSK = timezone(timedelta(hours=3))

# Форекс-пары для Pocket Option (тикер Yahoo Finance)
SYMBOLS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X", "EURGBP=X"]
TIMEFRAMES = ["1m", "5m", "15m", "1h"]
SCAN_EVERY_SECONDS = 300  # 5 минут
CONFIDENCE_THRESHOLD = 60

# Биржа: Bybit (Binance заблокирован из РФ)

subscribers: Dict[int, dict] = {}
signal_history: List[Dict] = []

# ─── Индикаторы ────────────────────────────────────────────────────────────
import yfinance as yf

def fetch_candles(symbol: str, timeframe: str, limit: int = 250) -> pd.DataFrame:
    # Маппинг таймфреймов Yahoo Finance
    tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h"}
    yf_tf = tf_map.get(timeframe, "1h")
    
    # Yahoo Finance использует тикеры типа EURUSD=X
    ticker = symbol  # уже в формате "EURUSD=X"
    
    data = yf.download(ticker, period="5d", interval=yf_tf, progress=False)
    if data.empty:
        raise ValueError(f"Нет данных для {symbol}")
    
    df = pd.DataFrame({
        "time": data.index,
        "open": data["Open"].values,
        "high": data["High"].values,
        "low": data["Low"].values,
        "close": data["Close"].values,
        "volume": data["Volume"].values,
    })
    df["time"] = pd.to_datetime(df["time"])
    return df

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    macd = ta.trend.MACD(close)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    df["ema20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()
    df["ema200"] = ta.trend.EMAIndicator(close, window=200).ema_indicator()

    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()

    df["atr"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    stoch = ta.momentum.StochasticOscillator(high, low, close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    return df

def generate_signal(df: pd.DataFrame, symbol: str, timeframe: str) -> Dict:
    last = df.iloc[-2]
    prev = df.iloc[-3]

    price = float(last["close"])
    atr = float(last["atr"])
    rsi = float(last["rsi"])

    score = 0
    if price > float(last["ema20"]):
        score += 1
    else:
        score -= 1
    if float(last["ema20"]) > float(last["ema50"]):
        score += 1
    else:
        score -= 1
    if float(last["ema50"]) > float(last["ema200"]):
        score += 1
    else:
        score -= 1
    if float(last["macd_hist"]) > 0 and float(last["macd_hist"]) > float(prev["macd_hist"]):
        score += 1
    elif float(last["macd_hist"]) < 0 and float(last["macd_hist"]) < float(prev["macd_hist"]):
        score -= 1
    if rsi < 30:
        score += 1
    elif rsi > 70:
        score -= 1
    elif rsi > 50:
        score += 0.5
    else:
        score -= 0.5

    stoch_k = float(last["stoch_k"])
    stoch_d = float(last["stoch_d"])
    if stoch_k < 20 and stoch_k > stoch_d:
        score += 1
    elif stoch_k > 80 and stoch_k < stoch_d:
        score -= 1

    if score >= 3:
        side = "CALL 🟢"
    elif score <= -3:
        side = "PUT 🔴"
    else:
        side = "HOLD ⚪"

    confidence = min(100, int(abs(score) / 6 * 100))

    if "CALL" in side:
        entry = price
        stop = entry - 1.5 * atr
        target = entry + 2.0 * atr
    elif "PUT" in side:
        entry = price
        stop = entry + 1.5 * atr
        target = entry - 2.0 * atr
    else:
        entry = stop = target = price

    candle_time = datetime.fromtimestamp(df["time"].iloc[-2], tz=timezone.utc).astimezone(MSK)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "side": side,
        "price": price,
        "entry": entry,
        "stop": stop,
        "target": target,
        "rsi": rsi,
        "macd_hist": float(last["macd_hist"]),
        "score": score,
        "confidence": confidence,
        "time": candle_time,
    }

def fmt(x: float) -> str:
    return f"{x:,.6f}".rstrip("0").rstrip(".")

def render(s: Dict) -> str:
    return (
        f"📊 *{s['side']}* — {s['symbol']} [{s['timeframe']}]\n"
        f"⏰ {s['time'].strftime('%d.%m %H:%M')} МСК\n\n"
        f"💰 Вход: {fmt(s['entry'])}\n"
        f"🛑 Stop: {fmt(s['stop'])}\n"
        f"✅ Цель: {fmt(s['target'])}\n\n"
        f"📈 RSI(14): {s['rsi']:.1f} | Score: {s['score']}/6\n"
        f"🎲 Уверенность: {s['confidence']}%\n\n"
        f"⚠️ _Образовательный сигнал, не фин. рекомендация._"
    )

# ─── Сканирование (async-safe) ─────────────────────────────────────────────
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

# ─── Telegram-обработчики ──────────────────────────────────────────────────
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if chat_id not in subscribers:
        subscribers[chat_id] = {"tf": "5m", "auto": True}
    user = subscribers[chat_id]
    keyboard = [
        [InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
        [InlineKeyboardButton("⏸ Пауза авто", callback_data="toggle_auto")],
        [InlineKeyboardButton("🔄 Сменить ТФ", callback_data="tf_menu")],
    ]
    await update.message.reply_text(
        "👋 *Бот сигналов для Pocket Option*\n\n"
        f"Анализирую {len(SYMBOLS)} пар на {len(TIMEFRAMES)} ТФ.\n"
        "Индикаторы: RSI, MACD, EMA 20/50/200, Stochastic, Bollinger, ATR.\n\n"
        "⚠️ Сигналы образовательные. Не фин. рекомендация.\n\n"
        "Выбери действие:",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(keyboard),
    )

async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    tf = subscribers.get(chat_id, {}).get("tf", "5m")
    msg = await update.message.reply_text("⏳ Сканирую рынок...")
    results = await scan_all(tf)
    if not results:
        await msg.edit_text(f"😴 Сильных сигналов на {tf} сейчас нет.")
        return
    text = f"🔔 *Топ-{min(5, len(results))} сигналов* [{tf}]\n\n"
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
            await query.edit_message_text(f"😴 Сильных сигналов на {user['tf']} сейчас нет.")
            return
        text = ""
        for s in results[:5]:
            text += render(s) + "\n\n" + "─" * 25 + "\n\n"
        await query.edit_message_text(text, parse_mode="Markdown")

    elif query.data == "toggle_auto":
        user["auto"] = not user["auto"]
        status = "ВКЛ ✅" if user["auto"] else "ВЫКЛ ⏸"
        await query.edit_message_text(f"Авто-рассылка: {status}")

    elif query.data == "tf_menu":
        keyboard = [[InlineKeyboardButton(tf, callback_data=f"tf_{tf}")] for tf in TIMEFRAMES]
        keyboard.append([InlineKeyboardButton("◀️ Назад", callback_data="back")])
        await query.edit_message_text("Выбери таймфрейм:", reply_markup=InlineKeyboardMarkup(keyboard))

        elif query.data.startswith("tf_"):
        user["tf"] = query.data[3:]
        keyboard = [
            [InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
            [InlineKeyboardButton("⏸ Пауза авто", callback_data="toggle_auto")],
            [InlineKeyboardButton("🔄 Сменить ТФ", callback_data="tf_menu")],
        ]
        await query.edit_message_text(
            f"✅ Таймфрейм: *{user['tf']}*",
            parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup(keyboard),
        )

    elif query.data == "back":
        keyboard = [
            [InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
            [InlineKeyboardButton("⏸ Пауза авто", callback_data="toggle_auto")],
            [InlineKeyboardButton("🔄 Сменить ТФ", callback_data="tf_menu")],
        ]
        await query.edit_message_text("Выбери действие:", reply_markup=InlineKeyboardMarkup(keyboard))

# ─── Авто-рассылка ─────────────────────────────────────────────────────────
async def auto_send(context: ContextTypes.DEFAULT_TYPE):
    for chat_id, user in subscribers.items():
        if not user.get("auto"):
            continue
        results = await scan_all(user.get("tf", "5m"))
        if not results:
            continue
        text = f"🔔 *Авто-сигналы* [{user.get('tf', '5m')}]\n\n"
        for s in results[:3]:
            text += render(s) + "\n\n" + "─" * 25 + "\n\n"
        try:
            await context.bot.send_message(chat_id, text, parse_mode="Markdown")
        except Exception as e:
            log.error("Ошибка отправки в %s: %s", chat_id, e)

# ─── Запуск ────────────────────────────────────────────────────────────────
def main():
    app = Application.builder().token(TOKEN).build()

    # ВАЖНО: CallbackQueryHandler ПЕРВЫМ, чтобы кнопки работали!
    app.add_handler(CallbackQueryHandler(callback_handler))

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND,
                       lambda u, c: u.message.reply_text("Используй кнопки 👇 или /signal"))
    )

    # Авто-рассылка каждые 5 минут
    app.job_queue.run_repeating(auto_send, interval=SCAN_EVERY_SECONDS, first=30)

    log.info("Бот запущен. Токен длина=%s", len(TOKEN))
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
