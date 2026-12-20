"""
Telegram signal bot (Pocket Option). Гибрид: Forex (Yahoo) + Crypto (Bybit).
Сигналы образовательные, не фин. рекомендация.
"""
import os, json, asyncio, logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List

import ccxt, pandas as pd, ta, yfinance as yf
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (Application, CommandHandler, CallbackQueryHandler,
                          ContextTypes, MessageHandler, filters)

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", level=logging.INFO)
log = logging.getLogger("signal-bot")

TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("BOT_TOKEN")
         or os.environ.get("TELEGRAM_TOKEN") or "")
if not TOKEN:
    raise RuntimeError("Токен не найден в переменных окружения")

MSK = timezone(timedelta(hours=3))

FOREX = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "USDCHF=X", "EURGBP=X"]
CRYPTO = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LTC/USDT"]
SYMBOLS = FOREX + CRYPTO
PO_NAME = {"EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "USDJPY=X": "USD/JPY",
           "AUDUSD=X": "AUD/USD", "USDCAD=X": "USD/CAD", "NZDUSD=X": "NZD/USD",
           "USDCHF=X": "USD/CHF", "EURGBP=X": "EUR/GBP",
           "BTC/USDT": "Bitcoin", "ETH/USDT": "Ethereum", "BNB/USDT": "BNB",
           "SOL/USDT": "Solana", "XRP/USDT": "XRP", "ADA/USDT": "Cardano",
           "DOGE/USDT": "Dogecoin", "LTC/USDT": "Litecoin"}

TIMEFRAMES = ["1m", "5m", "15m", "1h"]
SCAN_INTERVAL = 60
CONFIDENCE_THRESHOLD = 60

exchange = ccxt.bybit({"enableRateLimit": True, "timeout": 15000})

DATA_DIR = os.environ.get("DATA_DIR", "/app/data")
DB_FILE = os.path.join(DATA_DIR, "subscribers.json")
subscribers: Dict[int, dict] = {}
last_signal: Dict[str, str] = {}

def load_db():
    global subscribers, last_signal
    try:
        with open(DB_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
        subscribers = {int(k): v for k, v in d.get("subscribers", {}).items()}
        last_signal = d.get("last_signal", {})
        log.info("Загружено подписчиков: %s", len(subscribers))
    except FileNotFoundError:
        log.info("Новая база подписчиков")
    except Exception as e:
        log.error("Ошибка загрузки БД: %s", e)

def save_db():
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump({"subscribers": {str(k): v for k, v in subscribers.items()},
                       "last_signal": last_signal}, f, ensure_ascii=False)
    except Exception as e:
        log.error("Ошибка сохранения БД: %s", e)

def fetch_candles(symbol, timeframe, limit=250):
    if "=" in symbol:
        tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h"}
        period_map = {"1m": "7d", "5m": "60d", "15m": "60d", "1h": "730d"}
        data = yf.download(symbol, period=period_map.get(timeframe, "60d"),
                           interval=tf_map.get(timeframe, "1h"), progress=False)
        if data.empty:
            raise ValueError(f"Нет данных Yahoo для {symbol}")
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        df = pd.DataFrame({
            "time": data.index,
            "open": data["Open"].values.flatten(),
            "high": data["High"].values.flatten(),
            "low": data["Low"].values.flatten(),
            "close": data["Close"].values.flatten(),
            "volume": data["Volume"].values.flatten(),
        })
        df["time"] = pd.to_datetime(df["time"])
        return df.tail(limit)
    else:
        rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        return df

def compute_indicators(df):
    c, h, l = df["close"], df["high"], df["low"]
    df["rsi"] = ta.momentum.RSIIndicator(c, window=14).rsi()
    m = ta.trend.MACD(c)
    df["macd"], df["macd_signal"], df["macd_hist"] = m.macd(), m.macd_signal(), m.macd_diff()
    df["ema20"] = ta.trend.EMAIndicator(c, window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(c, window=50).ema_indicator()
    df["ema200"] = ta.trend.EMAIndicator(c, window=200).ema_indicator()
    df["atr"] = ta.volatility.AverageTrueRange(h, l, c, window=14).average_true_range()
    s = ta.momentum.StochasticOscillator(h, l, c)
    df["stoch_k"], df["stoch_d"] = s.stoch(), s.stoch_signal()
    return df

def generate_signal(df, symbol, timeframe):
    last, prev = df.iloc[-2], df.iloc[-3]
    price, atr, rsi = float(last["close"]), float(last["atr"]), float(last["rsi"])
    sc = 0
    sc += 1 if price > float(last["ema20"]) else -1
    sc += 1 if float(last["ema20"]) > float(last["ema50"]) else -1
    sc += 1 if float(last["ema50"]) > float(last["ema200"]) else -1
    if float(last["macd_hist"]) > 0 and float(last["macd_hist"]) > float(prev["macd_hist"]):
        sc += 1
    elif float(last["macd_hist"]) < 0 and float(last["macd_hist"]) < float(prev["macd_hist"]):
        sc -= 1
    if rsi < 30:
        sc += 1
    elif rsi > 70:
        sc -= 1
    elif rsi > 50:
        sc += 0.5
    else:
        sc -= 0.5
    sk, sd = float(last["stoch_k"]), float(last["stoch_d"])
    if sk < 20 and sk > sd:
        sc += 1
    elif sk > 80 and sk < sd:
        sc -= 1
    side = "CALL 🟢" if sc >= 3 else ("PUT 🔴" if sc <= -3 else "HOLD ⚪")
    conf = min(100, int(abs(sc) / 6 * 100))
    if "CALL" in side:
        entry, stop, target = price, price - 1.5*atr, price + 2.0*atr
    elif "PUT" in side:
        entry, stop, target = price, price + 1.5*atr, price - 2.0*atr
    else:
        entry = stop = target = price
    ts = df["time"].iloc[-2]
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    ct = ts.tz_convert(MSK)
    return {"symbol": symbol, "timeframe": timeframe, "side": side, "price": price,
            "entry": entry, "stop": stop, "target": target, "rsi": rsi, "score": sc,
            "confidence": conf, "time": ct}

def fmt(x):
    return f"{x:,.5f}".rstrip("0").rstrip(".")

def render(s):
    name = PO_NAME.get(s["symbol"], s["symbol"])
    return (f"📊 *{s['side']}* — {name} [{s['timeframe']}]\n"
            f"⏰ {s['time'].strftime('%d.%m %H:%M')} МСК\n\n"
            f"💰 Вход: {fmt(s['entry'])}\n🛑 Stop: {fmt(s['stop'])}\n✅ Цель: {fmt(s['target'])}\n\n"
            f"📈 RSI: {s['rsi']:.1f} | Score: {s['score']}/6 | Уверенность: {s['confidence']}%\n\n"
            f"⚠️ _Не фин. рекомендация._")

async def scan_all(timeframe="5m"):
    results = []
    for symbol in SYMBOLS:
        try:
            df = await asyncio.to_thread(fetch_candles, symbol, timeframe)
            df = await asyncio.to_thread(compute_indicators, df)
            sig = generate_signal(df, symbol, timeframe)
            if sig["confidence"] >= CONFIDENCE_THRESHOLD and "HOLD" not in sig["side"]:
                results.append(sig)
        except Exception as e:
            log.error("Ошибка %s %s: %s", symbol, timeframe, e)
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results

def kb(user):
    auto = "⏸ Пауза авто" if user.get("auto", True) else "▶️ Включить авто"
    return [[InlineKeyboardButton("📡 Получить сигнал", callback_data="signal_now")],
            [InlineKeyboardButton(auto, callback_data="toggle_auto")],
            [InlineKeyboardButton(f"🔄 ТФ: {user.get('tf','5m')}", callback_data="tf_menu")]]

async def cmd_start(update, context):
    cid = update.effective_chat.id
    if cid not in subscribers:
        subscribers[cid] = {"tf": "5m", "auto": True}
        save_db()
    u = subscribers[cid]
    await update.message.reply_text(
        f"👋 *Бот сигналов (Pocket Option)*\n\n"
        f"ТФ: *{u['tf']}* | Авто-рассылка: *{'ВКЛ ✅' if u['auto'] else 'ВЫКЛ ⏸'}*\n"
        f"Пары: Форекс (EUR/USD, GBP/USD...) + Крипто (Bitcoin, Ethereum...)\n"
        f"Сканирую каждую минуту, шлю только новые сигналы.\n\n"
        f"⚠️ Не фин. рекомендация.",
        parse_mode="Markdown", reply_markup=InlineKeyboardMarkup(kb(u)))

async def cmd_signal(update, context):
    cid = update.effective_chat.id
    tf = subscribers.setdefault(cid, {"tf": "5m", "auto": True})["tf"]
    msg = await update.message.reply_text("⏳ Сканирую...")
    res = await scan_all(tf)
    if not res:
        await msg.edit_text(f"😴 Сильных сигналов на *{tf}* сейчас нет.", parse_mode="Markdown")
        return
    text = f"🔔 *Топ-{min(5,len(res))}* [{tf}]\n\n" + "".join(render(s)+"\n\n"+"─"*25+"\n\n" for s in res[:5])
    await msg.edit_text(text, parse_mode="Markdown")

async def cmd_status(update, context):
    u = subscribers.get(update.effective_chat.id)
    await update.message.reply_text(f"Подписан: {'ДА ✅' if u else 'НЕТ ❌'} | {u} | всего: {len(subscribers)}")

async def cb(update, context):
    q = update.callback_query
    await q.answer()
    cid = q.message.chat_id
    u = subscribers.setdefault(cid, {"tf": "5m", "auto": True})
    if q.data == "signal_now":
        await q.edit_message_text("⏳ Сканирую...")
        res = await scan_all(u["tf"])
        if not res:
            await q.edit_message_text(f"😴 Нет сигналов на {u['tf']}.",
                                      reply_markup=InlineKeyboardMarkup(kb(u)))
            return
        text = "".join(render(s)+"\n\n"+"─"*25+"\n\n" for s in res[:5])
        await q.edit_message_text(text, parse_mode="Markdown", reply_markup=InlineKeyboardMarkup(kb(u)))
    elif q.data == "toggle_auto":
        u["auto"] = not u.get("auto", True)
        save_db()
        await q.edit_message_text(f"Авто: {'ВКЛ ✅' if u['auto'] else 'ВЫКЛ ⏸'}",
                                  reply_markup=InlineKeyboardMarkup(kb(u)))
    elif q.data == "tf_menu":
        k = [[InlineKeyboardButton(t, callback_data=f"tf_{t}")] for t in TIMEFRAMES]
        k.append([InlineKeyboardButton("◀️ Назад", callback_data="back")])
        await q.edit_message_text("Выбери ТФ:", reply_markup=InlineKeyboardMarkup(k))
    elif q.data.startswith("tf_"):
        u["tf"] = q.data[3:]
        save_db()
        await q.edit_message_text(f"✅ ТФ: *{u['tf']}*", parse_mode="Markdown",
                                  reply_markup=InlineKeyboardMarkup(kb(u)))
    elif q.data == "back":
        await q.edit_message_text("Выбери действие:", reply_markup=InlineKeyboardMarkup(kb(u)))

async def auto_send(context):
    log.info("=== Автоскан, подписчиков: %s ===", len(subscribers))
    if not subscribers:
        log.warning("Нет подписчиков — нажми /start")
        return
    for cid, u in list(subscribers.items()):
        if not u.get("auto", True):
            continue
        tf = u.get("tf", "5m")
        res = await scan_all(tf)
        new = []
        for s in res:
            key = f"{s['symbol']}|{s['timeframe']}"
            iso = s["time"].isoformat()
            if last_signal.get(key) != iso:
                new.append(s)
                last_signal[key] = iso
        if not new:
            log.info("Подписчик %s: дубликаты/нет", cid)
            continue
        text = f"🔔 *НОВЫЙ СИГНАЛ* [{tf}]\n\n" + "".join(render(s)+"\n\n"+"─"*25+"\n\n" for s in new[:3])
        try:
            await context.bot.send_message(cid, text, parse_mode="Markdown")
            save_db()
            log.info("Отправлено %s в %s", len(new), cid)
        except Exception as e:
            log.error("Ошибка %s: %s", cid, e)

def main():
    load_db()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CallbackQueryHandler(cb))
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND,
                                   lambda u,c: u.message.reply_text("Кнопки 👇 или /signal")))
    app.job_queue.run_repeating(auto_send, interval=SCAN_INTERVAL, first=15)
    log.info("Бот запущен. Интервал: %s сек", SCAN_INTERVAL)
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()


