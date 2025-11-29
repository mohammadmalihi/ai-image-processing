import json
import os
import sqlite3
from pathlib import Path
from typing import List

import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .core import load_image
from .similarity import encode_image, ensure_data_dir, rank_similar


BASE_PATH = Path(__file__).resolve().parent.parent
load_dotenv(BASE_PATH / ".env")
DATA_DIR, IMAGES_DIR = ensure_data_dir(BASE_PATH)
WEB_DIR = BASE_PATH / "web"
RULES_PATH = BASE_PATH / "rules.json"

SEARCH_MIN_SCORE: float = 0.0
SEARCH_MAX_RESULTS: int = 12
INSTAGRAM_BASE_URL: str = "https://graph.instagram.com"
INSTAGRAM_RECENT_LIMIT: int = 10
INSTAGRAM_ACCESS_TOKEN: str | None = None

if RULES_PATH.is_file():
    try:
        rules_data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        search_cfg = rules_data.get("search", {})
        SEARCH_MIN_SCORE = float(search_cfg.get("minSimilarityScore", SEARCH_MIN_SCORE))
        SEARCH_MAX_RESULTS = int(search_cfg.get("maxResults", SEARCH_MAX_RESULTS))
        instagram_cfg = rules_data.get("instagram", {})
        INSTAGRAM_BASE_URL = str(instagram_cfg.get("graphApiBaseUrl", INSTAGRAM_BASE_URL))
        INSTAGRAM_RECENT_LIMIT = int(instagram_cfg.get("recentPostsLimit", INSTAGRAM_RECENT_LIMIT))
        token_from_rules = str(instagram_cfg.get("accessToken", "")).strip()
        if token_from_rules:
            INSTAGRAM_ACCESS_TOKEN = token_from_rules
    except Exception:
        # fall back to defaults if rules parsing fails
        SEARCH_MIN_SCORE = 0.0
        SEARCH_MAX_RESULTS = 12
DB_PATH = DATA_DIR / "images.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            vector BLOB NOT NULL,
            category TEXT,
            source TEXT,
            instagram_username TEXT,
            external_url TEXT
        )
        """
    )
    # backward-compatible schema migration
    cur = conn.execute("PRAGMA table_info(images)")
    cols = [row[1] for row in cur.fetchall()]
    if "category" not in cols:
        conn.execute("ALTER TABLE images ADD COLUMN category TEXT")
    if "source" not in cols:
        conn.execute("ALTER TABLE images ADD COLUMN source TEXT")
    if "instagram_username" not in cols:
        conn.execute("ALTER TABLE images ADD COLUMN instagram_username TEXT")
    if "external_url" not in cols:
        conn.execute("ALTER TABLE images ADD COLUMN external_url TEXT")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS instagram_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE
        )
        """
    )
    return conn


def _get_instagram_token() -> str:
    token = os.getenv("IG_ACCESS_TOKEN") or INSTAGRAM_ACCESS_TOKEN
    if not token:
        raise HTTPException(status_code=500, detail="Instagram access token is not configured")
    return token


def _insert_image(
    filename: str,
    vector: np.ndarray,
    category: str,
    *,
    source: str = "manual",
    instagram_username: str | None = None,
    external_url: str | None = None,
) -> int:
    conn = _connect()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO images (filename, vector, category, source, instagram_username, external_url) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    filename,
                    vector.astype(np.float32).tobytes(),
                    category,
                    source,
                    instagram_username,
                    external_url,
                ),
            )
        return int(cur.lastrowid)
    finally:
        conn.close()


def _load_vectors() -> List[tuple[int, np.ndarray, str, str | None, str | None, str | None]]:
    conn = _connect()
    try:
        cur = conn.execute("SELECT id, filename, vector, category, source, instagram_username, external_url FROM images")
        rows = cur.fetchall()
    finally:
        conn.close()

    result: List[tuple[int, np.ndarray, str, str | None, str | None, str | None]] = []
    for image_id, filename, blob, category, source, instagram_username, external_url in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        result.append((int(image_id), vec, str(filename), category, source, external_url))
    return result


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=IMAGES_DIR), name="static")
if WEB_DIR.is_dir():
    app.mount("/web", StaticFiles(directory=WEB_DIR, html=True), name="web")


@app.get("/")
async def root() -> RedirectResponse:
    if WEB_DIR.is_dir():
        return RedirectResponse(url="/web/upload.html")
    return RedirectResponse(url="/docs")


def _download_and_index_instagram_media(username: str) -> int:
    access_token = _get_instagram_token()
    url = f"{INSTAGRAM_BASE_URL}/me/media"
    params = {
        "fields": "id,media_url,permalink,media_type",
        "access_token": access_token,
        "limit": INSTAGRAM_RECENT_LIMIT,
    }
    resp = requests.get(url, params=params, timeout=20)
    if resp.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Instagram API error: {resp.text}")
    data = resp.json()
    imported = 0

    for item in data.get("data", []):
        if item.get("media_type") not in ("IMAGE", "CAROUSEL_ALBUM"):
            continue
        media_id = item.get("id")
        media_url = item.get("media_url")
        permalink = item.get("permalink")
        if not media_id or not media_url or not permalink:
            continue
        img_resp = requests.get(media_url, timeout=20)
        if img_resp.status_code != 200:
            continue
        ext = ".jpg"
        filename = f"ig_{username}_{media_id}{ext}"
        target_path = IMAGES_DIR / filename
        target_path.write_bytes(img_resp.content)

        image = load_image(str(target_path))
        vec, category = encode_image(image)
        _insert_image(
            filename,
            vec,
            category,
            source="instagram",
            instagram_username=username,
            external_url=permalink,
        )
        imported += 1

    return imported


@app.post("/api/images")
async def upload_image(file: UploadFile = File(...)) -> JSONResponse:
    ext = Path(file.filename).suffix.lower()
    target_name = f"{Path(file.filename).stem}_{np.random.randint(0, 1_000_000)}{ext}"
    target_path = IMAGES_DIR / target_name

    content = await file.read()
    target_path.write_bytes(content)

    image = load_image(str(target_path))
    vec, category = encode_image(image)
    image_id = _insert_image(target_name, vec, category, source="manual")

    return JSONResponse(
        {
            "id": image_id,
            "filename": target_name,
            "category": category,
            "source": "manual",
            "externalUrl": None,
            "url": f"/static/{target_name}",
        }
    )


@app.post("/api/instagram/accounts")
async def register_instagram_account(payload: dict = Body(...)) -> JSONResponse:
    username = payload.get("username")
    if not username or not isinstance(username, str):
        raise HTTPException(status_code=400, detail="username is required")

    # ثبت کاربر در جدول اکانت‌ها (بدون نگه‌داشتن توکن)
    conn = _connect()
    try:
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO instagram_accounts (username) VALUES (?)",
                (username,),
            )
    finally:
        conn.close()

    imported = _download_and_index_instagram_media(username=username)

    return JSONResponse({"username": username, "imported": imported})


@app.post("/api/search")
async def search_similar(file: UploadFile = File(...)) -> JSONResponse:
    content = await file.read()
    temp_path = DATA_DIR / "_query_tmp"
    temp_path.write_bytes(content)

    image = load_image(str(temp_path))
    query_vec, query_category = encode_image(image)

    items = _load_vectors()
    # فقط روی همان category جستجو کن (اگر category نداریم، همه را در نظر بگیر)
    id_vec_pairs = []
    filtered_items: List[tuple[int, np.ndarray, str, str | None, str | None, str | None]] = []
    for image_id, vec, filename, category, source, external_url in items:
        if category is None or query_category is None or category == query_category:
            id_vec_pairs.append((image_id, vec))
            filtered_items.append((image_id, vec, filename, category, source, external_url))
    ranked = rank_similar(query_vec, id_vec_pairs, top_k=SEARCH_MAX_RESULTS)

    meta_by_id = {
        image_id: (filename, category, source, external_url)
        for image_id, _, filename, category, source, external_url in filtered_items
    }
    results = []
    for image_id, score in ranked:
        if score < SEARCH_MIN_SCORE:
            continue
        meta = meta_by_id.get(image_id)
        if not meta:
            continue
        filename, category, source, external_url = meta
        results.append(
            {
                "id": image_id,
                "score": score,
                "filename": filename,
                "category": category,
                "source": source,
                "externalUrl": external_url,
                "url": f"/static/{filename}",
            }
        )

    return JSONResponse({"results": results, "queryCategory": query_category})


