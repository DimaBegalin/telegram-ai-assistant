"""
Строит ChromaDB векторное хранилище из site_knowledge.db.
Запускать один раз после обновления базы:  python3 scripts/build_vectorstore.py
"""

import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

DB_PATH = ROOT / "site_knowledge.db"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "knowledge"
BATCH_SIZE = 100


def load_records() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, type, title, body, url, meta FROM knowledge_base"
    ).fetchall()
    conn.close()

    records = []
    for row_id, r_type, title, body, url, meta in rows:
        text = f"{title}. {body}" if title not in body else body
        records.append({
            "id": str(row_id),
            "text": text[:1500],
            "metadata": {
                "type": r_type,
                "title": title,
                "url": url or "",
                "body": body[:800],
            },
        })
    return records


def build(records: list[dict]) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY не задан в .env")

    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        client.delete_collection(COLLECTION_NAME)
        print("Старая коллекция удалена.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(records)
    print(f"Всего записей: {total}")
    print(f"Размер батча: {BATCH_SIZE}")
    print("Создаю эмбеддинги через OpenAI text-embedding-3-small...\n")

    t0 = time.time()
    for i in range(0, total, BATCH_SIZE):
        batch = records[i : i + BATCH_SIZE]
        collection.add(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
        )
        done = min(i + BATCH_SIZE, total)
        elapsed = time.time() - t0
        speed = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / speed if speed > 0 else 0
        print(f"  [{done:>4}/{total}]  {elapsed:.0f}s прошло  ETA ~{eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\nГотово за {elapsed:.1f}s")
    print(f"Записей в коллекции: {collection.count()}")


def test_search(collection) -> None:
    print("\n--- Тест поиска ---")
    queries = [
        "недорогая краска для детской комнаты",
        "доставка и оплата заказа",
        "профессиональная краска для фасада",
    ]
    for q in queries:
        results = collection.query(query_texts=[q], n_results=3)
        print(f"\n> {q}")
        for title, r_type, body in zip(
            [m["title"] for m in results["metadatas"][0]],
            [m["type"] for m in results["metadatas"][0]],
            [m["body"] for m in results["metadatas"][0]],
        ):
            print(f"  [{r_type}] {title[:60]}  →  {body[:80]}")


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Не найден {DB_PATH}")

    print(f"Читаю {DB_PATH}...")
    records = load_records()
    build(records)

    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-small",
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME, embedding_function=ef)
    test_search(collection)


if __name__ == "__main__":
    main()
