"""
Telegram-бот для генерации торговых сигналов.
Платформа применения сигналов: Pocket Option.
Дисклеймер: сигналы носят образовательный характер, не являются финансовой рекомендацией.
"""

import os
import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, List

import ccxt
import pandas as pd
import ta
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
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
# Токен бота — задаётся через переменную окружения TELEGRAM_BOT_TOKEN
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
if not TOKEN:
    raise RuntimeError(
        "Не задана переменная окружения TELEGRAM_BOT_TOKEN. "
        "Добавь её в Secrets на Replit."
    )

# Активы для анализа (крипто-пары, доступные на Pocket Option)
SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "DOGE/USDT",
    "LTC/USDT",
]

# Таймфреймы
TIMEFRAMES = ["1m", "5m", "15m", "1h"]

# Как часто бот сам рассылает сигналы (в секундах). 0 = только по команде /signal
AUTO_SCAN_INTERVAL = 300  # 5 минут

# Порог уверенности для отправки сигнала (0..100)
CONFIDENCE_THRESHOLD = 60

# ─── Хранилище подписчиков ─────────────────────────────────────────────────
subscribers: Dict[int, dict] = {}  # chat_id -> {tf, symbols, auto}
signal_history: List[Dict] = []

# ─── Биржа ─────────────────────────────────────────────────────────────────
exchange = ccxt.binance({"enableRateLimit": True, "timeout": 15000})

# ─── Технический анализ ────────────────────────────────────────────────────
def fetch_candles(symbol: str, timeframe: str, limit: int = 250) -> pd.DataFrame:
    """Загружает свечи с Binance и возвращает DataFrame."""
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет технические индикаторы."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # RSI
    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # MACD
    macd = ta.trend.MACD(close)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    # EMA
    df["ema20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()
    df["ema200"] = ta.trend.EMAIndicator(close, window=200).ema_indicator()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()

    # ATR
    df["atr"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # Stochastic
    stoch = ta.momentum.StochasticOscillator(high, low, close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    return df

def generate_signal(df: pd.DataFrame, symbol: str, timeframe: str) -> Dict:
    """
    Генерирует сигнал на основе совокупности индикаторов.
    Возвращает словарь с параметрами сигнала.
    """
    # Берём последнюю ЗАКРЫТУЮ свечу (предпоследнюю строку), чтобы избежать repaint
    last = df.iloc[-2]
    prev = df.iloc[-3]

    price = float(last["close"])
    atr = float(last["atr"])

    # ── Подсчёт очков: от -6 до +6 ──
    score = 0

    # 1. Цена относительно EMA20
    if price > float(last["ema20"]):
        score += 1
    else:
        score -= 1

    # 2. EMA20 > EMA50 (тренд вверх)
    if float(last["ema20"]) > float(last["ema50"]):
        score += 1
    else:
        score -= 1

    # 3. EMA50 > EMA200 (долгосрочный тренд)
    if float(last["ema50"]) > float(last["ema200"]):
        score += 1
    else:
        score -= 1

    # 4. MACD гистограмма положительна и растёт
    if float(last["macd_hist"]) > 0 and float(last["macd_hist"]) > float(prev["macd_hist"]):
        score += 1
    elif float(last["macd_hist"]) < 0 and float(last["macd_hist"]) < float(prev["macd_hist"]):
        score -= 1

    # 5. RSI
    rsi = float(last["rsi"])
    if rsi < 30:        # перепроданность → возможен разворот вверх
        score += 1
    elif rsi > 70:      # перекупленность → возможен разворот вниз
        score -= 1
    elif 40 <= rsi <= 60:
        pass            # нейтральная зона
    elif rsi > 50:
        score += 0.5
    else:
        score -= 0.5

    # 6. Stochastic
    stoch_k = float(last["stoch_k"])
    stoch_d = float(last["stoch_d"])
    if stoch_k < 20 and stoch_k > stoch_d:
        score += 1
    elif stoch_k > 80 and stoch_k < stoch_d:
        score -= 1

    # ── Определяем направление ──
    if score >= 3:
        side = "CALL 🟢 (покупка)"
    elif score <= -3:
        side = "PUT 🔴 (продажа)"
    else:
        side = "HOLD ⚪ (нет сигнала)"

    # ── Уверенность (0..100) ──
    confidence = min(100, int(abs(score) / 6 * 100))

    # ── Уровни ──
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
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

def format_signal(s: Dict) -> str:
    """Форматирует сигнал в читаемый текст."""
    return (
        f"📊 *Сигнал* — {s['symbol']} [{s['timeframe']}]\n"
        f"⏰ {s['time']}\n\n"
        f"🎯 *Направление:* {s['side']}\n"
        f"💰 *Цена:* {s['price']:.5f}\n"
        f"📍 *Вход:* {s['entry']:.5f}\n"
        f"🛑 *Stop:* {s['stop']:.5f}\n"
        f"✅ *Цель:* {s['target']:.5f}\n\n"
        f"📈 RSI(14): {s['rsi']:.1f}\n"
        f"📉 MACD hist: {s['macd_hist']:.5f}\n"
        f"🎲 Уверенность: {s['confidence']}%\n\n"
        f"⚠️ _Сигнал образовательный. Не является фин. рекомендацией._"
    )

# ─── Сканирование всех пар ─────────────────────────────────────────────────
async def scan_all(timeframe: str = "5m") -> List[Dict]:
    """Сканирует все SYMBOLS и возвращает только сильные сигналы."""
    results = []
    for symbol in SYMBOLS:
        try:
            df = fetch_candles(symbol, timeframe)
            df = compute_indicators(df)
            sig = generate_signal(df, symbol, timeframe)
            if sig["confidence"] >= CONFIDENCE_THRESHOLD and sig["side"] != "HOLD ⚪ (нет сигнала)":
                results.append(sig)
                signal_history.append(sig)
        except Exception as e:
            log.error("Ошибка по %s: %s", symbol, e)
    # Сортируем по уверенности
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results

# ─── Telegram-обработчики ──────────────────────────────────────────────────
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    subscribers[chat_id] = {"tf": "5m", "symbols": SYMBOLS, "auto": False}
    keyboard = [
        [InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
        [InlineKeyboardButton("⚙️ Настройки", callback_data="settings")],
        [InlineKeyboardButton("❓ Помощь", callback_data="help")],
    ]
    await update.message.reply_text(
        "👋 *Привет! Я бот торговых сигналов для Pocket Option.*\n\n"
        "Я анализирую криптовалютные пары по техническим индикаторам "
        "(RSI, MACD, EMA, Bollinger, Stochastic) и присылаю сигналы "
        "CALL (покупка) или PUT (продажа).\n\n"
        "⚠️ *Важно:* сигналы носят образовательный характер. "
        "Торгуй только на те деньги, которые готов потерять.\n\n"
        "Выбери действие:",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(keyboard),
    )

async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /signal — сканирует и присылает сигналы."""
    chat_id = update.effective_chat.id
    tf = subscribers.get(chat_id, {}).get("tf", "5m")
    msg = await update.message.reply_text("⏳ Сканирую рынок...")
    results = await scan_all(tf)
    if not results:
        await msg.edit_text(f"😴 Сильных сигналов на таймфрейме *{tf}* сейчас нет. "
                            f"Попробуй позже.", parse_mode="Markdown")
        return
    text = f"🔔 *Найдено сигналов: {len(results)}*\n\n"
    for s in results[:5]:  # топ-5
        text += format_signal(s) + "\n\n" + "─" * 30 + "\n\n"
    await msg.edit_text(text, parse_mode="Markdown")

async def cmd_settings(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user = subscribers.setdefault(chat_id, {"tf": "5m", "symbols": SYMBOLS, "auto": False})
    keyboard = [
        [InlineKeyboardButton(f"Таймфрейм: {user['tf']}", callback_data="tf_menu")],
        [InlineKeyboardButton(f"Авто-рассылка: {'ВКЛ' if user['auto'] else 'ВЫКЛ'}",
                              callback_data="toggle_auto")],
    ]
    await update.message.reply_text("⚙️ *Настройки*", parse_mode="Markdown",
                                    reply_markup=InlineKeyboardMarkup(keyboard))

async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id
    user = subscribers.setdefault(chat_id, {"tf": "5m", "symbols": SYMBOLS, "auto": False})

    if query.data == "signal_now":
        await query.edit_message_text("⏳ Сканирую рынок...")
        results = await scan_all(user["tf"])
        if not results:
            await query.edit_message_text(f"😴 Сильных сигналов на {user['tf']} сейчас нет.")
            return
        text = ""
        for s in results[:5]:
            text += format_signal(s) + "\n\n" + "─" * 30 + "\n\n"
        await query.edit_message_text(text, parse_mode="Markdown")

    elif query.data == "tf_menu":
        keyboard = [[InlineKeyboardButton(tf, callback_data=f"tf_{tf}")] for tf in TIMEFRAMES]
        keyboard.append([InlineKeyboardButton("◀️ Назад", callback_data="settings_back")])
        await query.edit_message_text("Выбери таймфрейм:",
                                      reply_markup=InlineKeyboardMarkup(keyboard))

    elif query.data.startswith("tf_"):
        user["tf"] = query.data[3:]
        await query.edit_message_text(f"✅ Таймфрейм изменён на *{user['tf']}*",
                                      parse_mode="Markdown")

    elif query.data == "toggle_auto":
        user["auto"] = not user["auto"]
        status = "ВКЛ" if user["auto"] else "ВЫКЛ"
        await query.edit_message_text(f"✅ Авто-рассылка: {status}")

    elif query.data == "settings_back" or query.data == "settings":
        keyboard = [
            [InlineKeyboardButton(f"Таймфрейм: {user['tf']}", callback_data="tf_menu")],
            [InlineKeyboardButton(f"Авто-рассылка: {'ВКЛ' if user['auto'] else 'ВЫКЛ'}",
                                  callback_data="toggle_auto")],
        ]
        await query.edit_message_text("⚙️ Настройки",
                                      reply_markup=InlineKeyboardMarkup(keyboard))

    elif query.data == "help":
        await query.edit_message_text(
            "📖 *Как пользоваться*\n\n"
            "1. Нажми *📡 Получить сигнал* — бот просканирует рынок и пришлёт сигналы.\n"
            "2. В *⚙️ Настройках* выбери таймфрейм (1m, 5m, 15m, 1h).\n"
            "3. Включи *Авто-рассылку* — бот будет присылать сигналы каждые 5 минут.\n\n"
            "📊 *Индикаторы:*\n"
            "• RSI(14) — перекупленность/перепроданность\n"
            "• MACD — направление тренда\n"
            "• EMA 20/50/200 — сила тренда\n"
            "• Bollinger Bands — волатильность\n"
            "• Stochastic — точки разворота\n\n"
            "⚠️ Сигналы не гарантируют прибыль!",
            parse_mode="Markdown",
        )

# ─── Авто-рассылка ─────────────────────────────────────────────────────────
async def auto_send(context: ContextTypes.DEFAULT_TYPE):
    """Периодически отправляет сигналы подписчикам с включённой авто-рассылкой."""
    results = await scan_all("5m")
    if not results:
        return
    text = "🔔 *Авто-сигналы*\n\n"
    for s in results[:3]:
        text += format_signal(s) + "\n\n" + "─" * 30 + "\n\n"
    for chat_id, user in subscribers.items():
        if user.get("auto"):
            try:
                await context.bot.send_message(chat_id, text, parse_mode="Markdown")
            except Exception as e:
                log.error("Ошибка отправки в %s: %s", chat_id, e)

# ─── Запуск ────────────────────────────────────────────────────────────────
def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("settings", cmd_settings))
    app.add_handler(MessageHandler(filters.Regex("^(signal|settings|help)$"), cmd_start))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND,
                       lambda u, c: u.message.reply_text("Используй кнопки ниже 👇"))
    )
    app.add_handler(
        MessageHandler(filters.StatusUpdate.ALL, lambda u, c: None)
    )
    # Обработчик callback-кнопок
    from telegram.ext import CallbackQueryHandler
    app.add_handler(CallbackQueryHandler(callback_handler))

    # Авто-рассылка
    if AUTO_SCAN_INTERVAL > 0:
        app.job_queue.run_repeating(auto_send, interval=AUTO_SCAN_INTERVAL, first=60)

    log.info("Бот запущен. Токен: %s...%s", TOKEN[:6], TOKEN[-4:])
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
