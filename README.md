# K-Electric AI Call Center

A WebSocket-based AI call center for K-Electric using:
- **FastAPI** – Backend + WebSocket proxy
- **OpenAI Realtime API** – Voice AI (gpt-4o-realtime-preview)
- **Pinecone** – Vector database for KE knowledge base
- **HTML/JS** – Browser UI with mic capture & audio playback

---

## Architecture

```
Browser (HTML/JS)
    │  WebSocket (/ws/call)
    ▼
FastAPI (main.py)
    ├── Scrapes ke.com.pk  ──► BeautifulSoup chunks
    ├── Embeds + stores    ──► Pinecone (text-embedding-ada-002)
    │
    └── WS proxy ──► OpenAI Realtime API (wss://)
                          │  function_call: search_knowledge_base
                          ▼
                      Pinecone (top_k=3 query)
                          │  results → injected into conversation
                          ▼
                      AI response (audio + text)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export OPENAI_API_KEY="sk-..."
export PINECONE_API_KEY="..."
export PINECONE_INDEX_NAME="ke-callcenter"   # optional, default shown
```

### 3. Run the server

```bash
python main.py
# OR
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Open the UI

Navigate to **http://localhost:8000**

### 5. Ingest data

Click **"⚡ Scrape & Ingest ke.com.pk"** — this will:
1. Crawl ~10 pages from ke.com.pk
2. Extract text chunks
3. Embed with `text-embedding-ada-002`
4. Upsert into Pinecone

*(Only needs to be done once, or whenever you want to refresh the KB)*

### 6. Start a call

Click **Start Call**, allow microphone access, and speak your query. The AI will:
- Transcribe your voice (Whisper)
- Search Pinecone (top_k=3) for relevant KE info
- Answer you via voice + text transcript

---

## Key files

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app: scraping, Pinecone, WS proxy |
| `index.html` | Browser UI with WebSocket client |
| `requirements.txt` | Python dependencies |

---

## Notes

- All browser ↔ server communication is **WebSocket only** (no REST except the ingest trigger)
- Audio format: **PCM16 @ 24kHz** (OpenAI Realtime requirement)
- The `search_knowledge_base` function call is handled server-side; results are streamed back to the UI as `kb.search` events
