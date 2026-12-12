# Kenya Explain 🇰🇪 (hackathon)

A study helper for Kenyan CBC learners. Type a homework question, or upload a photo of it,
and get the explanation three ways:

- **Simple English** with a Kenyan analogy
- **Kiswahili** following marking-scheme steps
- **Sheng**, the way a friend would explain it

Each answer also lists key points and common mistakes, and can be read aloud in the browser.

## How it works

| File | Role |
| --- | --- |
| `backend/main.py` | FastAPI app: serves the page at `/` and the `POST /api/explain` endpoint |
| `backend/prompts.py` | Subject-detection and explanation prompts |
| `backend/ocr.py` | Reads text from an uploaded photo with Tesseract |
| `backend/cache.py` | In-memory cache (6 hours) so repeated questions don't call the LLM again |
| `index.html` | The web page |

The backend asks an OpenAI model to detect the subject (mathematics, science, geography,
English, history or other), then requests the three explanations as JSON.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Windows: set OPENAI_API_KEY=sk-...    macOS/Linux: export OPENAI_API_KEY=sk-...
uvicorn backend.main:app --reload
```

Open http://localhost:8000. The page and the API share one server, so there are no CORS issues.

Optional settings:

- `OPENAI_MODEL`: model name (default `gpt-4.1-mini`)
- Photo questions need [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed and on your PATH.

## API

```http
POST /api/explain
Content-Type: application/json

{"text": "What is 3/4 + 1/8?"}
```

Send `image_base64` instead of `text` for a photo, and `subject` (one of mathematics,
science, geography, english, history or other) to skip detection. `text` may be up to
4,000 characters and a photo up to about 5 MB.
The response has `english`, `kiswahili`, `sheng`, `key_points`, `common_mistakes` and
`subject_detected`. Errors return `{"detail": "..."}`: 400 for bad input, 413 for input
over the limits, 502 when the LLM fails, and 500 when `OPENAI_API_KEY` is missing.

The endpoint has no login or rate limit, and every request uses the server's OpenAI key.
Put it behind authentication or a rate-limiting proxy before sharing a public URL.

## Tests

```bash
pip install pytest
pytest
```
