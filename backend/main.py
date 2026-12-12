# backend/main.py
import json
import os
import re
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .cache import get_from_cache, store_in_cache
from .ocr import extract_text_from_base64
from .prompts import SUBJECT_DETECTION_PROMPT, SUBJECTS, build_explanation_prompt

app = FastAPI(title="Kenya Explain")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"

# The API is open and every request costs OpenAI tokens, so cap the input
MAX_TEXT_CHARS = 4000
MAX_IMAGE_BASE64_CHARS = 7_000_000  # about 5 MB of image data


class ExplainRequest(BaseModel):
    text: Optional[str] = None
    image_base64: Optional[str] = None
    subject: Optional[str] = None


class ExplainResponse(BaseModel):
    english: str
    kiswahili: str
    sheng: str
    key_points: list[str]
    common_mistakes: str
    subject_detected: str


async def call_llm(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    # Read the key per request so it can be set after the server starts
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not set on the server.")

    headers = {"Authorization": f"Bearer {api_key}"}
    data = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if json_mode:
        data["response_format"] = {"type": "json_object"}

    try:
        async with httpx.AsyncClient(timeout=25) as client:
            r = await client.post(OPENAI_URL, json=data, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed ({e.response.status_code}).")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Could not reach the LLM service.")


def parse_subject(raw: str) -> str:
    """Map the classifier's reply to one of SUBJECTS ("other" if unclear)."""
    words = re.findall(r"[a-z]+", raw.lower())
    return next((w for w in words if w in SUBJECTS), "other")


def parse_json_reply(raw: str) -> dict:
    """Parse the model's JSON, tolerating ```json fences around it."""
    cleaned = raw.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


@app.get("/", include_in_schema=False)
async def index():
    # Serving the page from the API keeps it on the same origin, so the
    # browser does not block the request (opening index.html as a file did).
    return FileResponse(INDEX_HTML)


@app.post("/api/explain", response_model=ExplainResponse)
async def explain(req: ExplainRequest):

    # 0. Reject oversized input and unknown subjects before any paid call
    if req.text and len(req.text) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Question is too long (maximum {MAX_TEXT_CHARS} characters).",
        )
    if req.image_base64 and len(req.image_base64) > MAX_IMAGE_BASE64_CHARS:
        raise HTTPException(status_code=413, detail="Photo is too large (maximum about 5 MB).")
    if req.subject is not None and req.subject not in SUBJECTS:
        raise HTTPException(
            status_code=400, detail=f"Unknown subject. Use one of: {', '.join(SUBJECTS)}."
        )

    # 1. OCR fallback
    text = (req.text or "").strip()
    if req.image_base64 and not text:
        ocr = extract_text_from_base64(req.image_base64)
        if not ocr["success"]:
            raise HTTPException(status_code=400, detail="OCR failed.")
        text = ocr["text"][:MAX_TEXT_CHARS]

    if not text:
        raise HTTPException(status_code=400, detail="No text provided.")

    # 2. Cache check (the subject changes the answer, so it is part of the key)
    cache_key = f"{req.subject or ''}\n{text}"
    cached = get_from_cache(cache_key)
    if cached:
        return cached

    # 3. Detect subject if not provided
    subject = req.subject
    if not subject:
        subject = parse_subject(
            await call_llm(
                "You are a classifier. One-word answers only.",
                SUBJECT_DETECTION_PROMPT.format(question=text),
            )
        )

    # 4. Build prompt
    prompt = build_explanation_prompt(text, subject)

    # 5. Get explanation JSON
    raw = await call_llm("You are a JSON-only Kenyan tutor.", prompt, json_mode=True)

    try:
        parsed = parse_json_reply(raw)
    except ValueError:  # json.JSONDecodeError is a ValueError
        raise HTTPException(status_code=502, detail="Invalid JSON from LLM.")

    key_points = parsed.get("key_points", [])
    if isinstance(key_points, str):
        key_points = [key_points]
    elif not isinstance(key_points, list):
        key_points = []

    result = {
        "english": str(parsed.get("english", "")),
        "kiswahili": str(parsed.get("kiswahili", "")),
        "sheng": str(parsed.get("sheng", "")),
        "key_points": [str(p) for p in key_points],
        "common_mistakes": str(parsed.get("common_mistakes", "")),
        "subject_detected": subject,
    }

    store_in_cache(cache_key, result)
    return result
