import asyncio
import logging
import os
import time
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from ai_assistant import get_ai_response
from database import clear_history, get_history, init_db, save_message

load_dotenv()

# ── Logging ──────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)

_fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
_file_handler = RotatingFileHandler(
    "logs/bot.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
)
_file_handler.setFormatter(_fmt)

logging.basicConfig(format=_fmt._fmt, level=logging.INFO, handlers=[
    logging.StreamHandler(),
    _file_handler,
])
logger = logging.getLogger(__name__)

# ── Rate limiting: 5 сообщений в 60 секунд на пользователя ───────────────────
_RATE_LIMIT = 5
_RATE_WINDOW = 60  # секунд
_rate_limits: dict[int, deque] = defaultdict(deque)

# ── User-level locks: один запрос к AI за раз на пользователя ────────────────
_user_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

WELCOME_MESSAGE = (
    "Привет! Я — AI-ассистент компании «Центр Красок #1» 🎨\n\n"
    "Задайте любой вопрос о нашей компании:\n"
    "• Какие товары и бренды у нас есть?\n"
    "• Где находятся наши магазины?\n"
    "• Как работает колеровка?\n"
    "• Условия доставки и самовывоза?\n\n"
    "Просто напишите вопрос — я отвечу!"
)

_FALLBACK = (
    "Извините, произошла техническая ошибка. Пожалуйста, попробуйте позже "
    "или свяжитесь с нами напрямую:\n"
    "📞 Алматы: +7 778 061 50 00\n"
    "📞 Астана: +7 701 943 50 00"
)


def _is_rate_limited(user_id: int) -> bool:
    now = time.monotonic()
    timestamps = _rate_limits[user_id]
    # убираем устаревшие записи
    while timestamps and now - timestamps[0] > _RATE_WINDOW:
        timestamps.popleft()
    if len(timestamps) >= _RATE_LIMIT:
        return True
    timestamps.append(now)
    return False


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user_text = update.message.text.strip()

    if not user_text:
        return

    if _is_rate_limited(user_id):
        await update.message.reply_text(
            "Вы отправляете сообщения слишком часто. Подождите немного перед следующим вопросом."
        )
        return

    lock = _user_locks[user_id]
    if lock.locked():
        await update.message.reply_text("Обрабатываю ваш предыдущий вопрос, подождите...")
        return

    async with lock:
        await context.bot.send_chat_action(
            chat_id=update.effective_chat.id, action=ChatAction.TYPING
        )

        history = await get_history(user_id)

        is_error = False
        try:
            reply = await get_ai_response(user_text, history)
        except asyncio.TimeoutError:
            logger.error("OpenAI timeout for user %s", user_id)
            reply = _FALLBACK
            is_error = True
        except Exception as e:
            logger.error("AI error for user %s: %s", user_id, e)
            reply = _FALLBACK
            is_error = True

    await update.message.reply_text(reply, parse_mode="HTML")

    if not is_error:
        try:
            await save_message(user_id, "user", user_text)
            await save_message(user_id, "assistant", reply)
        except Exception as e:
            logger.error("Failed to save history for user %s: %s", user_id, e)


async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    await clear_history(user_id)
    await update.message.reply_text(WELCOME_MESSAGE)


async def _post_init(app: Application) -> None:
    await init_db()
    logger.info("База данных инициализирована.")


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")

    asyncio.set_event_loop(asyncio.new_event_loop())

    app = (
        Application.builder()
        .token(token)
        .post_init(_post_init)
        .build()
    )

    app.add_handler(CommandHandler("start", handle_start))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    logger.info("Бот запущен. Ожидаем сообщений...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
