import asyncio
import html
import os
import re
import sqlite3
from pathlib import Path

import chromadb
import openai
import pymorphy3
from chromadb.utils import embedding_functions
from openai import OpenAI
from rank_bm25 import BM25Okapi
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DB_PATH = Path(__file__).parent / "site_knowledge.db"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "knowledge"

_client: OpenAI | None = None
_collection = None           # ChromaDB collection, lazy-loaded
_morph = pymorphy3.MorphAnalyzer()
_bm25_index: "BM25Okapi | None" = None
_bm25_ids: list[int] = []

_SYSTEM_PROMPT = """\
Ты — AI-ассистент компании «Центр Красок #1». Отвечай ТОЛЬКО на основе \
информации из базы знаний ниже.

ПРАВИЛА:
1. Используй только данные из раздела «КОНТЕКСТ».
2. Если информации нет — честно скажи и предложи позвонить: \
+7 (777) 292-84-01 (Алматы и Астана) или написать на info@centr-krasok.kz.
3. Отвечай на языке вопроса (русский, казахский, английский).
4. Будь конкретным и лаконичным. Не используй общие фразы.
5. Цены указывай из контекста; уточни, что актуальные цены на сайте centr-krasok.kz.
6. Не обсуждай конкурентов и темы вне компании.
7. Пиши plain text без разметки. Запрещены **, *, _, `, #. \
Для списков — •. Блоки разделяй пустой строкой.
8. Если у товара в контексте есть ссылка (после слова «Ссылка:») — \
обязательно включай её в ответ как есть, например: \
Ссылка: https://centr-krasok.kz/catalog/...

КОНТЕКСТ ПО ЗАПРОСУ:
{context}
"""

_TIMEOUT_SECONDS = 30.0
_N_VECTOR_RESULTS = 12  # сколько результатов из ChromaDB
_N_FTS_RESULTS = 6      # сколько дополнительных из FTS
_MAX_PRODUCTS = 12
_MAX_INFO = 4


# ── Clients ────────────────────────────────────────────────────────────────────

def _get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def _get_collection():
    global _collection
    if _collection is not None:
        return _collection

    if not CHROMA_DIR.exists():
        return None  # векторный индекс не построен → fallback на FTS

    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-small",
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        _collection = client.get_collection(COLLECTION_NAME, embedding_function=ef)
    except Exception:
        _collection = None

    return _collection


# ── Search ─────────────────────────────────────────────────────────────────────

def _vector_search_ids(query: str) -> list[int]:
    """Semantic search via ChromaDB. Returns knowledge_base row IDs ordered by relevance."""
    collection = _get_collection()
    if collection is None:
        return []
    try:
        results = collection.query(query_texts=[query], n_results=_N_VECTOR_RESULTS)
        return [int(i) for i in results["ids"][0]]
    except Exception:
        return []


def _tokenize(text: str) -> list[str]:
    """Normalize text to lemmas using pymorphy3 for accurate Russian morphology."""
    clean = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return [
        _morph.parse(w)[0].normal_form
        for w in clean.split()
        if len(w) >= 2
    ]


def _get_bm25() -> tuple[list[int], "BM25Okapi"]:
    """Lazy-build BM25 index over knowledge_base. Cached after first call.

    Includes meta.search_tags in the indexed text so curated synonyms
    (e.g. 'НДС' → delivery page) improve recall without polluting body.
    """
    global _bm25_index, _bm25_ids
    if _bm25_index is not None:
        return _bm25_ids, _bm25_index

    if not DB_PATH.exists():
        _bm25_ids, _bm25_index = [], BM25Okapi([[]])
        return _bm25_ids, _bm25_index

    import json as _json
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute("SELECT id, title, body, meta FROM knowledge_base").fetchall()
    finally:
        conn.close()

    _bm25_ids = [r[0] for r in rows]
    corpus = []
    for row_id, title, body, meta_str in rows:
        tags = ""
        try:
            tags = _json.loads(meta_str or "{}").get("search_tags", "")
        except Exception:
            pass
        corpus.append(_tokenize(f"{title} {body} {tags}"))
    _bm25_index = BM25Okapi(corpus)
    return _bm25_ids, _bm25_index


def _bm25_search_ids(query: str) -> list[int]:
    """BM25 keyword search with pymorphy3 lemmatization. Returns row IDs."""
    ids, bm25 = _get_bm25()
    if not ids:
        return []
    tokens = _tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [ids[i] for i in ranked[:_N_FTS_RESULTS] if scores[i] > 0]


def _tag_match_ids(query: str) -> list[int]:
    """Return IDs of pages whose meta.search_tags have any token overlap with query.

    search_tags bridge terminology gaps (e.g. 'НДС' in query → delivery page
    that uses 'счет-фактура'). BM25 rank alone can miss these pages when promo
    pages crowd out the top-N slots, so we guarantee their inclusion here.
    """
    if not DB_PATH.exists():
        return []
    tokens = set(_tokenize(query))
    if not tokens:
        return []
    import json as _json
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT id, meta FROM knowledge_base WHERE meta IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    matched = []
    for row_id, meta_str in rows:
        try:
            tags = _json.loads(meta_str).get("search_tags", "")
        except Exception:
            continue
        if tags and (tokens & set(_tokenize(tags))):
            matched.append(row_id)
    return matched


def _fetch_by_ids(ids: list[int]) -> list[dict]:
    """Fetch full records from knowledge_base. Full body — no truncation."""
    if not ids or not DB_PATH.exists():
        return []
    placeholders = ",".join("?" * len(ids))
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            f"SELECT id, type, title, body FROM knowledge_base WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
    finally:
        conn.close()

    # Preserve order from ids list; include id so callers can check source
    by_id = {r[0]: {"id": r[0], "type": r[1], "title": r[2], "body": r[3]} for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def _merge_ids(vector_ids: list[int], fts_ids: list[int]) -> list[int]:
    """Merge two ID lists preserving order, deduplicating."""
    seen: set[int] = set()
    merged = []
    for i in vector_ids + fts_ids:
        if i not in seen:
            seen.add(i)
            merged.append(i)
    return merged


def _format_context(items: list[dict], bm25_ids: "list[int] | None" = None) -> str:
    """Format records as readable context for the AI.

    Info/article items signal an info query — prioritise them and reduce
    product noise. Checks both top-5 vector results AND any BM25-found
    info/article pages so relevant pages aren't buried by product noise.
    """
    top5_types = {item["type"] for item in items[:5]}
    has_info_in_top = bool(top5_types & {"info", "article", "news", "promo"})

    # If BM25 found info/article that's not in top-5, still treat as info query
    if not has_info_in_top and bm25_ids:
        bm25_set = set(bm25_ids)
        has_info_in_top = any(
            it["type"] in ("info", "article") and it.get("id") in bm25_set
            for it in items
        )

    # Fewer products when the query is clearly about info
    max_prod = 4 if has_info_in_top else _MAX_PRODUCTS

    products, info_items = [], []
    for item in items:
        if item["type"] == "product" and len(products) < max_prod:
            products.append(item)
        elif item["type"] in ("info", "article", "news", "promo") and len(info_items) < _MAX_INFO:
            info_items.append(item)

    parts = []

    # Info first when it's the primary signal
    if has_info_in_top and info_items:
        parts.append("Информация:")
        for p in info_items:
            text = p["body"].replace("\n", " ")
            parts.append(f"• {p['title']}: {text}")

    if products:
        if parts:
            parts.append("")
        parts.append("Товары:")
        for p in products:
            parts.append(f"• {p['title']} — {p['body']}")

    # Info after products when query was product-focused
    if not has_info_in_top and info_items:
        parts.append("")
        parts.append("Информация:")
        for p in info_items:
            text = p["body"].replace("\n", " ")
            parts.append(f"• {p['title']}: {text}")

    return "\n".join(parts) if parts else "По данному запросу информация не найдена."


def _search_knowledge(query: str) -> str:
    vector_ids = _vector_search_ids(query)
    bm25_ids = _bm25_search_ids(query)
    tag_ids = _tag_match_ids(query)
    # tag_ids sit between vector and BM25 so tag-matched pages aren't crowded
    # out by BM25 noise when _MAX_INFO limits how many info items are shown
    merged_ids = _merge_ids(vector_ids + tag_ids, bm25_ids)
    items = _fetch_by_ids(merged_ids)
    return _format_context(items, bm25_ids=bm25_ids + tag_ids)


# ── GPT call ───────────────────────────────────────────────────────────────────

@retry(
    wait=wait_exponential(multiplier=1, min=1, max=5),
    stop=stop_after_attempt(2),
    retry=retry_if_exception_type(
        (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)
    ),
    reraise=True,
)
def _call_openai(messages: list[dict]) -> str:
    response = _get_openai_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=1024,
        temperature=0.3,
        timeout=12.0,
    )
    return response.choices[0].message.content or ""


_URL_RE = re.compile(r"https?://[^\s<>\"]+")


def format_for_telegram(text: str) -> str:
    """Escape HTML special chars and convert bare URLs to clickable links."""
    if not text:
        return ""
    parts = _URL_RE.split(text)
    urls = _URL_RE.findall(text)
    result = [html.escape(parts[0])]
    for url, part in zip(urls, parts[1:]):
        result.append(f'<a href="{html.escape(url)}">Ссылка</a>')
        result.append(html.escape(part))
    return "".join(result)


async def get_ai_response(user_message: str, history: list[dict]) -> str:
    loop = asyncio.get_running_loop()
    context = await loop.run_in_executor(None, _search_knowledge, user_message)
    system_prompt = _SYSTEM_PROMPT.format(context=context)
    messages = (
        [{"role": "system", "content": system_prompt}]
        + history[-10:]
        + [{"role": "user", "content": user_message}]
    )
    reply = await asyncio.wait_for(
        loop.run_in_executor(None, _call_openai, messages),
        timeout=_TIMEOUT_SECONDS,
    )
    return format_for_telegram(reply)
