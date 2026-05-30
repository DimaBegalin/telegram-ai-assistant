"""
Сбрасывает историю чатов (chat.db).
Запускать из корня проекта:  python3 scripts/reset_db.py
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from database import init_db

DB_PATH = ROOT / "chat.db"


async def reset():
    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"Удалён: {DB_PATH}")
    await init_db()
    print("База данных пересоздана.")


if __name__ == "__main__":
    asyncio.run(reset())
