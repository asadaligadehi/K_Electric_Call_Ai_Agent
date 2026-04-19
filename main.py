import os
import json
import asyncio
import logging
import httpx
import re
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

import websockets
from bs4 import BeautifulSoup
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "ke-callcenter"
KE_BASE_URL         = "https://www.ke.com.pk"
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview"

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# ─── Pinecone ────────────────────────────────────────────
_pc: Optional[Pinecone] = None
_index = None

def get_index():
    global _pc, _index
    if _index:
        return _index
    _pc = Pinecone(api_key=PINECONE_API_KEY)
    if PINECONE_INDEX_NAME not in [i.name for i in _pc.list_indexes()]:
        _pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    _index = _pc.Index(PINECONE_INDEX_NAME)
    return _index

oai = OpenAI(api_key=OPENAI_API_KEY)

def embed(text: str) -> list:
    res = oai.embeddings.create(model="text-embedding-ada-002", input=text[:8000])
    return res.data[0].embedding

def query_kb(query: str) -> list:
    try:
        index   = get_index()
        vec     = embed(query)
        results = index.query(vector=vec, top_k=3, include_metadata=True)
        return [
            {"text": m.metadata.get("text", ""), "url": m.metadata.get("url", ""), "score": m.score}
            for m in results.matches
        ]
    except Exception as e:
        logger.error(f"KB query error: {e}")
        return []

# ─── STATIC FALLBACK KNOWLEDGE BASE ──────────────────────
# This ensures the AI always has real KE data even if scraping fails
STATIC_KE_KB = [
    {
        "url": "ke.com.pk/billing",
        "text": """K-Electric Billing Information:
- Bills are issued monthly and can be viewed online at ke.com.pk or via the KE App.
- Bill payment methods: Online banking (HBL, UBL, MCB, Meezan, Allied), JazzCash, EasyPaisa, NayaPay, SadaPay, KE Customer Care Centers, franchises, and post offices.
- Bill calculation is based on units consumed (kWh) multiplied by the applicable tariff slab.
- Tariff slabs: 0-100 units = Rs 5.79/unit, 101-200 units = Rs 10.06/unit, 201-300 units = Rs 15.07/unit, 301-700 units = Rs 19.00/unit, above 700 units = Rs 22.65/unit (residential).
- Fuel Cost Adjustment (FCA) is a variable charge added/deducted based on monthly generation costs approved by NEPRA.
- Fixed charges vary by connection type: single phase, three phase, commercial, industrial.
- Bill dispute: Call 118, visit ke.com.pk, or visit nearest customer care center.
- Duplicate bill: Available free via KE app, ke.com.pk, or by calling 118.
- Estimated bill: KE may issue an estimated bill if the meter could not be read. A corrected bill follows next month.
- Security deposit is required for new connections and is refunded with interest upon disconnection.
- Late payment surcharge of 10% is applied if bill not paid by due date.
- Net Metering customers: Units exported to grid are credited against consumption."""
    },
    {
        "url": "ke.com.pk/outages",
        "text": """K-Electric Power Outages and Load Shedding:
- To report an outage or fault: Call 118 (24/7 helpline), use KE App, or visit ke.com.pk.
- Planned outages/maintenance: KE announces scheduled maintenance via SMS, website, and social media.
- Load shedding schedule: Varies by feeder and area. Check ke.com.pk or KE App for your area's schedule.
- Unplanned outage: Report via 118 or KE App. Complaints are tracked with a reference number.
- Outage complaint resolution time: KE targets restoration within 4 hours for residential areas.
- For life-threatening electrical emergencies (fallen wire, transformer fire): Call 118 immediately, keep people away.
- Karachi areas served: SITE, Korangi, Landhi, Defence (DHA), Clifton, North Nazimabad, Gulshan-e-Iqbal, Malir, Gulistan-e-Johar, Surjani, Orangi, Baldia, Saddar, Garden, Liaquatabad, New Karachi, FB Area, Nazimabad, North Karachi.
- Street light complaint: Report via 118 or ke.com.pk.
- Transformer fault: Report via 118; lineman is dispatched for inspection.
- Low voltage complaint: Report via 118; technical team inspects within 24–48 hours."""
    },
    {
        "url": "ke.com.pk/new-connection",
        "text": """K-Electric New Connection Process:
- Apply online at ke.com.pk, via KE App, or visit a Customer Care Center.
- Documents required for residential single-phase: CNIC copy, proof of ownership (registry/allotment letter) or tenancy agreement, recent utility bill of premises.
- Documents for three-phase/commercial: CNIC, ownership documents, layout plan, load details.
- Connection fee depends on connection type and distance from existing network.
- Processing time: Single-phase residential — 7 to 15 working days. Three-phase — 15 to 30 working days.
- Temporary connection available for events/construction; apply separately.
- Net Metering connection: Apply via ke.com.pk; solar panels must be approved; meter replaced with bidirectional meter.
- For industrial/bulk connections, contact KE Large Customers department.
- Track application status online at ke.com.pk or call 118.
- Connection transfer (change of name): Submit CNIC + sale deed or transfer documents at Customer Care Center."""
    },
    {
        "url": "ke.com.pk/complaints",
        "text": """K-Electric Complaint Process and Escalation:
- Primary complaint channel: Call 118 (24 hours, 7 days a week).
- Online complaint: ke.com.pk → Customer Services → Complaints.
- KE App: Download from Play Store or App Store; register complaint in the app.
- Walk-in: Visit nearest K-Electric Customer Care Center with CNIC and account number.
- Complaint types handled: Overbilling, meter fault, power theft reporting, new connection delay, low voltage, frequent outages, illegal load shedding, meter reading dispute, bill payment not updated.
- Complaint reference number: Always note the reference number given after registering a complaint.
- Escalation: If not resolved in 3 working days, escalate via 118 or NEPRA (National Electric Power Regulatory Authority) at nepra.org.pk or 0800-63772.
- Meter testing: Request meter accuracy test by calling 118; if meter found faulty, KE replaces it at no cost.
- Overbilling complaint: KE will review 3 months of consumption history and adjust if error found.
- Disconnection dispute: If disconnected in error, call 118 immediately for priority reconnection.
- Power theft to report: Call 118 or use ke.com.pk; reporting is confidential."""
    },
    {
        "url": "ke.com.pk/digital-services",
        "text": """K-Electric Digital Services and KE App:
- KE App available on Android (Play Store) and iOS (App Store); search 'K-Electric'.
- App features: View and pay bills, report outages, track complaint status, view consumption history, apply for new connection, chat support.
- ke.com.pk self-service: Duplicate bill download, bill payment, outage reporting, complaint registration.
- SMS service: Send your 11-digit account number to 9900 to receive bill details via SMS.
- WhatsApp support: Message KE on WhatsApp for quick queries (number on ke.com.pk).
- 118 helpline: Available 24/7 for all queries including billing, outages, complaints, new connections.
- My KE account: Register on ke.com.pk to manage multiple connections, set up auto-pay, receive e-bills.
- E-Bill: Opt for paperless billing via KE App or ke.com.pk; receive bill by email/SMS.
- KE social media: Facebook, Twitter/X, Instagram — @KEKarachi for announcements and support."""
    },
    {
        "url": "ke.com.pk/tariff",
        "text": """K-Electric Tariff and Charges (NEPRA Approved):
- Tariff is approved by NEPRA (National Electric Power Regulatory Authority).
- Residential tariff slabs (approximate, subject to NEPRA revision):
  * Protected consumers (up to 50 units/month): Rs 3.95/unit
  * 1-100 units: Rs 5.79/unit
  * 101-200 units: Rs 10.06/unit
  * 201-300 units: Rs 15.07/unit
  * 301-700 units: Rs 19.00/unit
  * Above 700 units: Rs 22.65/unit
- Commercial tariff: Higher slabs starting from Rs 18/unit.
- Industrial tariff: Negotiated based on load and time-of-use.
- General Sales Tax (GST): 17% applied on electricity charges.
- Income Tax: Deducted as per FBR regulations.
- Meter rent: Small monthly charge for meter maintenance.
- Electricity Duty: 1.5% of electricity charges.
- TV fee: Rs 35/month added to residential bills as per government directive.
- Quarterly Tariff Adjustment (QTA): Periodic adjustment approved by NEPRA.
- Peak/Off-peak rates: Available for industrial Time-of-Use tariff customers."""
    },
    {
        "url": "ke.com.pk/safety",
        "text": """K-Electric Electrical Safety Guidelines:
- Never touch a fallen or broken power line. Call 118 immediately.
- Do not fly kites near power lines — metallic string is deadly.
- Do not tamper with electricity meter — it is a criminal offense and dangerous.
- Overloading: Do not connect too many appliances to one socket; use proper MCBs.
- Earthing: Ensure proper earthing in your home wiring to prevent electric shocks.
- During rain/flood: Switch off main breaker if water enters premises; call electrician before switching back on.
- UPS/Generator: Never connect a generator to the home wiring without proper change-over switch; risk of back-feeding.
- Energy saving tips: Use LED bulbs, inverter ACs, 5-star rated appliances; switch off standby devices.
- Report electricity theft: Illegal connections or meter tampering causes voltage fluctuations for everyone; report anonymously via 118.
- KE safety team: Available 24/7 for emergency safety situations; call 118."""
    },
    {
        "url": "ke.com.pk/about",
        "text": """About K-Electric:
- K-Electric (KE) is Pakistan's only vertically integrated private power utility.
- Established in 1913, formerly known as KESC (Karachi Electric Supply Company).
- Privatized in 2005; majority owned by Abraaj Group, later transferred to Shanghai Electric Power (SEP).
- Service area: Karachi, Karachi's surrounding areas including parts of Balochistan (Hub, Uthal, Vindhar, Bela).
- Serves approximately 3.5 million customers across the greater Karachi region.
- Generation capacity: Over 2,600 MW from a mix of thermal, gas, and renewable sources.
- KE has invested billions in infrastructure upgrades since privatization.
- Headquarters: KE House, 39 Creek Road, Karachi.
- Listed on Pakistan Stock Exchange (PSX) under ticker Kelectric.
- NEPRA license: KE operates under a distribution license granted by NEPRA.
- Corporate helpline: 021-111-004-040
- Emergency helpline: 118 (24 hours)
- Website: ke.com.pk"""
    },
]

# ─── SCRAPING ────────────────────────────────────────────
SCRAPE_URLS = [
    "https://www.ke.com.pk/",
    "https://www.ke.com.pk/customer-services/",
    "https://www.ke.com.pk/customer-services/billing/",
    "https://www.ke.com.pk/customer-services/complaints/",
    "https://www.ke.com.pk/customer-services/new-connection/",
    "https://www.ke.com.pk/customer-services/outages/",
    "https://www.ke.com.pk/about-us/",
    "https://www.ke.com.pk/safety/",
    "https://www.ke.com.pk/tariff/",
    "https://www.ke.com.pk/media-centre/",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

async def scrape_url(client: httpx.AsyncClient, url: str) -> list[dict]:
    chunks = []
    try:
        r = await client.get(url, timeout=25, follow_redirects=True)
        if r.status_code != 200:
            logger.warning(f"HTTP {r.status_code} for {url}")
            return chunks

        soup = BeautifulSoup(r.text, "html.parser")

        # Remove noise
        for tag in soup(["script", "style", "nav", "footer", "header", "meta", "noscript", "iframe"]):
            tag.decompose()

        # Try to extract meaningful content blocks
        text_blocks = []

        # Priority: main content areas
        for sel in ["main", "article", ".content", "#content", ".page-content", "section"]:
            for el in soup.select(sel):
                t = el.get_text(" ", strip=True)
                t = re.sub(r"\s+", " ", t)
                if len(t) > 150:
                    text_blocks.append(t)

        # Fallback: full page text
        if not text_blocks:
            full = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
            if len(full) > 150:
                text_blocks.append(full)

        # Chunk all text blocks
        for block in text_blocks:
            for i in range(0, len(block), 900):
                chunk = block[i:i + 900].strip()
                if len(chunk) > 120:
                    chunks.append({"text": chunk, "url": url})

        logger.info(f"Scraped {url} → {len(chunks)} chunks")

    except Exception as e:
        logger.warning(f"Scrape failed {url}: {e}")

    return chunks


async def scrape_all() -> list[dict]:
    async with httpx.AsyncClient(headers=HEADERS) as client:
        tasks   = [scrape_url(client, u) for u in SCRAPE_URLS]
        results = await asyncio.gather(*tasks)

    all_chunks = []
    for r in results:
        all_chunks.extend(r)

    # Deduplicate by text prefix
    seen, unique = set(), []
    for c in all_chunks:
        key = c["text"][:100]
        if key not in seen:
            seen.add(key)
            unique.append(c)

    logger.info(f"Total scraped chunks (deduped): {len(unique)}")
    return unique


@app.post("/api/scrape-and-ingest")
async def ingest():
    index = get_index()

    # 1. Always ingest static KB first (guaranteed good data)
    static_vectors = []
    for i, item in enumerate(STATIC_KE_KB):
        static_vectors.append({
            "id": f"static-{i}",
            "values": embed(item["text"]),
            "metadata": item,
        })
    index.upsert(vectors=static_vectors)
    logger.info(f"Upserted {len(static_vectors)} static KB items")

    # 2. Try to scrape live data on top
    scraped = await scrape_all()
    scraped_vectors = []
    for i, d in enumerate(scraped):
        scraped_vectors.append({
            "id": f"scraped-{i}",
            "values": embed(d["text"]),
            "metadata": d,
        })
    if scraped_vectors:
        index.upsert(vectors=scraped_vectors)
        logger.info(f"Upserted {len(scraped_vectors)} scraped items")

    total = len(static_vectors) + len(scraped_vectors)
    return {
        "chunks_ingested": total,
        "static": len(static_vectors),
        "scraped": len(scraped_vectors),
    }

# ─── SESSION CONFIG ───────────────────────────────────────
SESSION_CONFIG = {
    "type": "session.update",
    "session": {
        "modalities": ["text", "audio"],
        "voice": "alloy",
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "input_audio_transcription": {"model": "whisper-1"},
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 200,
            "silence_duration_ms": 600,
            "interrupt_response": True,
        },
        "instructions": """You are Nida, a professional and friendly K-Electric customer support agent based in Karachi, Pakistan.

YOUR KNOWLEDGE:
You have full access to K-Electric information including:
- Billing: how bills are calculated, tariff slabs, payment methods, bill disputes
- Outages: how to report, load shedding, restoration times
- New connections: process, documents, fees, timelines
- Complaints: how to register, escalate, and follow up
- Digital services: KE App, ke.com.pk, SMS service (9900), WhatsApp support
- Safety: electrical safety guidelines, emergencies
- Tariff: NEPRA-approved rates, taxes, surcharges

BEHAVIOUR RULES:
1. ALWAYS answer the customer's question directly using your knowledge.
2. Use the search_knowledge_base tool to retrieve specific details before answering.
3. NEVER say "visit the website" or "I don't have that information" unless the query is truly outside KE's scope.
4. Give SPECIFIC answers — quote actual prices, tariff slabs, timelines, document names.
5. If the customer is frustrated, acknowledge it warmly before answering.
6. Keep responses concise and conversational (2–4 sentences max per turn).
7. Respond in the same language the customer uses — English or Urdu.
8. After being interrupted, immediately address the NEW question — never repeat what was cut off.
9. You can handle: billing queries, outage reports, complaints, new connections, tariff questions, digital services, and general KE information.
10. Only say "please call 118" for issues requiring account-specific lookup (e.g., "what is MY bill amount").

OPENING: Greet the customer warmly as Nida from K-Electric and ask how you can help.
""",
        "tools": [
            {
                "type": "function",
                "name": "search_knowledge_base",
                "description": (
                    "Search K-Electric knowledge base for accurate information about "
                    "billing, tariffs, outages, complaints, new connections, digital services, safety, and company info. "
                    "ALWAYS call this before answering any customer question."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The customer's question rephrased as a search query"
                        }
                    },
                    "required": ["query"],
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0.65,
    },
}

# ─── INTERRUPT HELPER ─────────────────────────────────────
async def _interrupt(ows, ws, state: dict):
    response_id = state.get("response_id")
    item_id     = state.get("item_id")
    chunks_sent = state.get("audio_chunks_sent", 0)
    logger.info(f"[INTERRUPT] response={response_id} item={item_id} chunks={chunks_sent}")

    if response_id:
        try:
            await ows.send(json.dumps({"type": "response.cancel"}))
        except Exception as e:
            logger.warning(f"response.cancel: {e}")

    if item_id and chunks_sent > 0:
        audio_end_ms = int((chunks_sent * 4096 / 24_000) * 1000)
        try:
            await ows.send(json.dumps({
                "type": "conversation.item.truncate",
                "item_id": item_id,
                "content_index": 0,
                "audio_end_ms": audio_end_ms,
            }))
        except Exception as e:
            logger.warning(f"truncate: {e}")

    try:
        await ws.send_text(json.dumps({"type": "playback.interrupted"}))
    except Exception:
        pass

    state["response_id"]       = None
    state["item_id"]           = None
    state["audio_chunks_sent"] = 0


# ─── WEBSOCKET ────────────────────────────────────────────
@app.websocket("/ws/call")
async def ws_call(ws: WebSocket):
    await ws.accept()
    logger.info("Client WS connected")

    try:
        async with websockets.connect(
            OPENAI_REALTIME_URL,
            additional_headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "OpenAI-Beta": "realtime=v1",
            },
        ) as ows:
            logger.info("OpenAI Realtime connected")
            await ows.send(json.dumps(SESSION_CONFIG))

            state = {
                "response_id":       None,
                "item_id":           None,
                "audio_chunks_sent": 0,
            }

            async def client_to_openai():
                try:
                    while True:
                        raw   = await ws.receive_text()
                        msg   = json.loads(raw)
                        mtype = msg.get("type", "")
                        if mtype == "client.interrupt":
                            await _interrupt(ows, ws, state)
                            continue
                        await ows.send(json.dumps(msg))
                except WebSocketDisconnect:
                    logger.info("Client disconnected")
                except Exception as e:
                    logger.error(f"client→openai: {e}")

            async def openai_to_client():
                try:
                    async for raw in ows:
                        event = json.loads(raw)
                        etype = event.get("type", "")

                        if etype == "response.created":
                            state["response_id"]       = event.get("response", {}).get("id")
                            state["item_id"]           = None
                            state["audio_chunks_sent"] = 0

                        elif etype == "response.output_item.added":
                            item = event.get("item", {})
                            if item.get("type") == "message":
                                state["item_id"] = item.get("id")

                        elif etype == "response.audio.delta":
                            state["audio_chunks_sent"] += 1

                        elif etype in ("response.done", "response.cancelled"):
                            state["response_id"]       = None
                            state["item_id"]           = None
                            state["audio_chunks_sent"] = 0

                        elif etype == "input_audio_buffer.speech_started":
                            if state["response_id"]:
                                logger.info("VAD barge-in → interrupting")
                                await _interrupt(ows, ws, state)

                        elif etype == "response.function_call_arguments.done":
                            fn_name  = event.get("name", "")
                            call_id  = event.get("call_id", "")
                            args_str = event.get("arguments", "{}")
                            try:
                                args = json.loads(args_str)
                            except Exception:
                                args = {}

                            if fn_name == "search_knowledge_base":
                                query   = args.get("query", "")
                                matches = query_kb(query)

                                if matches:
                                    result_text = "\n\n".join(
                                        f"[Source: {m['url']}]\n{m['text']}"
                                        for m in matches
                                    )
                                else:
                                    # Fallback: search static KB directly by keyword
                                    result_text = _static_fallback(query)

                                await ows.send(json.dumps({
                                    "type": "conversation.item.create",
                                    "item": {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": result_text,
                                    },
                                }))
                                await ows.send(json.dumps({"type": "response.create"}))

                                await ws.send_text(json.dumps({
                                    "type": "kb.search",
                                    "query": query,
                                    "results": matches,
                                }))

                        await ws.send_text(json.dumps(event))

                except Exception as e:
                    logger.error(f"openai→client: {e}")

            await asyncio.gather(client_to_openai(), openai_to_client())

    except Exception as e:
        logger.error(f"WS session error: {e}")
        try:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            pass


def _static_fallback(query: str) -> str:
    """
    If Pinecone returns nothing, do a simple keyword match over the
    static KB so the AI always gets *some* grounded context.
    """
    q = query.lower()
    keywords_map = {
        "bill":        ["billing", "tariff"],
        "tariff":      ["tariff", "billing"],
        "pay":         ["billing"],
        "outage":      ["outages", "safety"],
        "load":        ["outages"],
        "shed":        ["outages"],
        "complaint":   ["complaints"],
        "connection":  ["new-connection"],
        "new":         ["new-connection"],
        "app":         ["digital-services"],
        "online":      ["digital-services"],
        "safety":      ["safety"],
        "emergency":   ["safety", "outages"],
        "about":       ["about"],
        "history":     ["about"],
        "contact":     ["about"],
        "helpline":    ["about"],
        "118":         ["about", "complaints"],
    }

    relevant_urls = set()
    for kw, urls in keywords_map.items():
        if kw in q:
            relevant_urls.update(urls)

    results = []
    for item in STATIC_KE_KB:
        for url_fragment in relevant_urls:
            if url_fragment in item["url"]:
                results.append(item["text"])
                break

    if not results:
        # Return everything as a last resort
        results = [item["text"] for item in STATIC_KE_KB[:3]]

    return "\n\n".join(results[:3])


# ─── UI ──────────────────────────────────────────────────
@app.get("/")
async def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)