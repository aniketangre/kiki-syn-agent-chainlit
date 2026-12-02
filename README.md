# kiki-syn-agent

A conversational AI agent that bridges natural language with **Synera CAD** software and the **KIKI ML model**. Users describe what they want in plain language; a multi-agent system routes the request to the right specialist, calls the appropriate tool, and reports back the result.

**Part of:** KIKI project — WP 300 AI Optimization / WP 320 Dissemination

---

## What it does

```
User: "Recommend a lattice for an elderly patient, 60 kg"

  → Supervisor routes to KIKI agent
  → KIKI agent collects inputs, calls KIKI ML API (with HITL confirmation)
  → KIKI: "GYR lattice recommended — vol. fraction 0.25, rotation 17°/18°/10°"

  → Supervisor routes to Synera agent
  → Synera agent confirms parameters (HITL), calls reconstruct_lattice tool
  → Tool calls Synera API → syneraheadless.exe runs reconstruct_lattice.syn
  → Image saved to GCS, displayed inline in chat

User: "What hip contact forces occur during walking?"

  → Supervisor routes to Knowledge agent
  → Knowledge agent calls rag_search tool
  → rag_search retrieves relevant chunks from indexed research papers
  → Agent: "According to Bergmann et al. (2001), peak hip contact force during
             normal walking is 238% of body weight..."
```

---

## Architecture

Four specialised agents coordinated by a supervisor:

| Agent | Role | Tools |
|---|---|---|
| **Supervisor** | Reads conversation, routes to correct agent | None (structured output routing) |
| **KIKI agent** | Biomechanical optimisation — collects patient data and calls KIKI ML API | `kiki_recommend` |
| **Synera agent** | CAD geometry creation — runs Synera workflows | `reconstruct_lattice`, `create_pattern` |
| **Knowledge agent** | Answers questions from indexed research papers | `rag_search` |
| **Responder** | General questions and clarifications | None |

**UI:** Chainlit — conversational chat with history sidebar and inline image display.  
**LLM:** OpenAI `gpt-4o-mini` (primary) with Google Gemini `gemini-2.5-flash` automatic fallback on rate limits or connection errors.  
**HITL:** Human-in-the-loop confirmation before every tool call — the agent pauses and shows ✓ Yes / ✗ No / ✏ Change buttons.  
**Observability:** LangSmith tracing enabled via `.env`.  
**Conversation persistence:** PostgreSQL checkpointer (LangGraph) — full conversation history survives restarts.  
**History sidebar:** Chainlit SQLAlchemy data layer — past conversations listed and resumable from the sidebar.  
**Knowledge base:** PostgreSQL + pgvector — semantic search over indexed research papers.  
**Image storage:** Google Cloud Storage (`kiki-agent-data` bucket) — Synera output images persist across sessions.

---

## Deployment modes

The project supports two modes, switched via `.env`:

### Local mode
Everything runs on your machine. PostgreSQL via Docker, Synera exe called directly.

```
.env settings:
  POSTGRES_URI=postgresql://postgres:pw@localhost:5432/kiki_agent
  # SYNERA_API_URL=  ← leave commented out
```

### Cloud / hybrid mode
PostgreSQL on a GCP VM, Synera exe exposed via a local FastAPI + ngrok tunnel.

```
.env settings:
  POSTGRES_URI=postgresql://postgres:pw@<gcp-vm-ip>:5432/kiki_agent
  SYNERA_API_URL=https://sinuous-sassy-pyramid.ngrok-free.dev
```

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ | Tested on 3.11 |
| Docker Desktop | Required for local mode (PostgreSQL). Not needed in cloud mode. |
| Synera with headless license | `syneraheadless.exe` must be on PATH or set via `SYNERA_EXE` in `.env` |
| OpenAI API key | Primary LLM — get one at platform.openai.com |
| Google AI API key | Fallback LLM — free tier at aistudio.google.com |
| KIKI ML API running | Separate local FastAPI server at `http://127.0.0.1:8000` |
| GCS bucket (optional) | For image persistence across sessions — see `.env.example` for setup |

---

## Setup

**1. Create and activate a virtual environment**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**2. Install dependencies**

```powershell
pip install -r requirements.txt
```

**3. Configure `.env`**

```powershell
copy .env.example .env
```

Open `.env` and fill in your keys. At minimum you need:

```
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
POSTGRES_URI=postgresql://postgres:yourpassword@localhost:5432/kiki_agent
POSTGRES_PASSWORD=yourpassword
CHAINLIT_AUTH_SECRET=your-random-secret-string
```

Generate a value for `CHAINLIT_AUTH_SECRET` with any random string (e.g. `python -c "import secrets; print(secrets.token_hex(32))"`). It is required for the conversation history sidebar to work.

**4. Start the database**

*Local mode:*
```powershell
docker compose up -d
```

*Cloud mode:* PostgreSQL is already running on the GCP VM — skip this step.

**5. Set up the database (first time only)**

```powershell
python scripts/db_setup.py
```

Creates all required tables: LangGraph checkpointer tables, Chainlit data-layer tables, RAG tracking table, and conversation metadata tables.

**6. Index your research documents (first time only)**

Add PDFs to `tools/rag_search/documents/` then run:

```powershell
python tools/rag_search/ingest.py
```

Only new or changed files are re-embedded on subsequent runs (MD5 hash tracking).

**7. Start the Synera API (cloud mode only)**

Double-click `start_synera.bat` on the Desktop. This opens two windows:
- **Synera API** — uvicorn on port 8001, wraps syneraheadless.exe
- **Synera Tunnel** — ngrok permanent domain `sinuous-sassy-pyramid.ngrok-free.dev`

In local mode, skip this step — the agent calls syneraheadless.exe directly.

**8. Run the app**

```powershell
.\start.ps1
```

Then open `http://localhost:8080` in your browser.

---

## Daily usage

```powershell
.\start.ps1
```

**Cloud mode:** also double-click `start_synera.bat` on the Desktop before starting the app.

---

## Project structure

```
kiki-syn-agent-chainlit/
│
├── agent.py                    # Multi-agent supervisor with HITL and LLM fallback
├── app.py                      # Chainlit browser UI with GCS storage client
├── docker-compose.yml          # PostgreSQL 16 + pgvector (local mode)
├── start.ps1                   # One-command startup (Docker check + KIKI check + Chainlit)
├── requirements.txt            # All dependencies pinned to exact versions
├── .env                        # API keys and config (never commit — gitignored)
├── .env.example                # Template for new contributors
├── chainlit.md                 # Chainlit welcome screen content
│
├── synera_api/                 # FastAPI wrapper around syneraheadless.exe
│   ├── main.py                 # Endpoints: /health, /reconstruct_lattice, /create_pattern
│   ├── reconstruct_lattice/    # .syn workflow + input template for lattice tool
│   └── create_pattern/         # .syn workflow + input template for pattern tool
│
├── tools/                      # One subfolder per tool
│   ├── kiki_recommend/         # Calls the KIKI ML API
│   ├── reconstruct_lattice/    # Calls Synera API or exe directly
│   ├── create_pattern/         # Calls Synera API or exe directly
│   ├── create_sphere/          # Detached — tool files kept for reference
│   └── rag_search/             # Semantic search over research papers
│       ├── rag_search_tool.py  # LangChain tool — called by knowledge_agent
│       ├── ingest.py           # Incremental PDF indexing into pgvector
│       ├── evaluate.py         # RAG quality evaluation (21 test cases)
│       └── documents/          # Place research PDFs here (gitignored)
│
├── scripts/                    # Utility scripts
│   ├── db_setup.py             # One-time setup: all PostgreSQL tables
│   └── visualize_graph.py      # Saves LangGraph diagrams to diagrams/
│
├── config/                     # Shared configuration
│   └── presets.py              # Bone condition material presets for KIKI
│
└── tests/                      # Test suite
    ├── test_langsmith.py        # Verifies LangSmith connection
    └── test_fallback.py         # Verifies OpenAI → Gemini fallback
```

---

## Synera API

`synera_api/` is a self-contained FastAPI server that wraps `syneraheadless.exe`. It allows the agent to call Synera over HTTP, which is required when the agent runs in the cloud (GCP) while Synera remains on a local Windows machine.

**Start:**
```powershell
.venv\Scripts\uvicorn.exe synera_api.main:app --port 8001
```

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — verifies syneraheadless.exe is reachable |
| `POST` | `/reconstruct_lattice` | Runs reconstruct_lattice.syn, returns result + image as base64 |
| `POST` | `/create_pattern` | Runs create_pattern.syn, returns result + image as base64 |

**Switch:** Set `SYNERA_API_URL` in `.env` to route tool calls through the API. Leave it commented out to run the exe directly.

---

## Available tools

### `kiki_recommend`
Calls the KIKI ML API with patient data and returns the optimal lattice parameters.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `bone_preset` | str | Yes | `normal` | `osteoporotic`, `elderly`, `normal`, `athletic` |
| `body_wt` | float | Yes | 75.0 | Patient body weight in kg (55–95) |
| `max_disp` | float | No | 5.0 | Maximum allowable displacement in mm |
| `max_stress` | float | No | 50.0 | Maximum allowable stress in MPa |
| `vol_frac` | float | No | 0.25 | Volume fraction (0.20–0.48) |
| `vox_to_surf` | float | No | 100.0 | Voxel to surface distance in mm |

### `reconstruct_lattice`
Reconstructs a 3D lattice unit cell in Synera and exports `lattice_image.png`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `cell_type` | str | Yes | — | `GYR`, `BCC`, `FCC`, `SCH`, `DIA`, `FLU`, `OCT`, `KEV`, `DTPMS`, `SPP`, `SC`, `DDK2`, `HCG`, `PSM2`, `RDO`, `TEG3` |
| `vol_frac` | float | No | 0.25 | Volume fraction (0.0–1.0) |
| `x_rotation` | float | No | 0.0 | Rotation around X axis in degrees |
| `y_rotation` | float | No | 0.0 | Rotation around Y axis in degrees |
| `z_rotation` | float | No | 0.0 | Rotation around Z axis in degrees |

### `create_pattern`
Creates a 2D bio-inspired surface pattern in Synera and exports `pattern_image.png`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `pattern_type` | int | 1 | 0 = Curved Beam, 1 = Glass Sponge 1, 2 = Glass Sponge 2 |
| `u_spacing` | float | 0.5 | Spacing in U direction |
| `v_spacing` | float | 0.5 | Spacing in V direction |
| `u_size` | float | 1.0 | Pattern size in U direction |
| `v_size` | float | 1.0 | Pattern size in V direction |

### `rag_search`
Semantic search over indexed research papers using pgvector cosine similarity.

| Parameter | Type | Description |
|---|---|---|
| `query` | str | Plain-English question or search phrase |

Returns relevant excerpts with source filename. Filters low-relevance results via cosine distance threshold to prevent hallucination.

---

## Bone condition presets

| Preset | Patient profile |
|---|---|
| `osteoporotic` | Severely reduced bone density — very soft, compliant lattice |
| `elderly` | Age-related reduction (65+ years) — moderately soft lattice |
| `normal` | Healthy adult — default baseline values |
| `athletic` | Dense, high-stiffness bone — stiffer lattice |

---

## RAG knowledge base

### Adding documents

1. Drop PDFs into `tools/rag_search/documents/`
2. Run `python tools/rag_search/ingest.py`

Only new or modified files are re-embedded — unchanged files are skipped.

### Testing retrieval quality

```powershell
python tools/rag_search/evaluate.py
```

Runs 21 test cases derived from real facts in the indexed papers and reports an overall quality score.

---

## Database

### Local (Docker)

```powershell
docker compose up -d        # start
docker compose down         # stop (data preserved)
docker compose down -v      # stop and delete ALL data
docker ps                   # check container status
docker logs kiki_postgres   # view database logs
```

### Backup

```powershell
# Local
docker exec kiki_postgres pg_dump -U postgres kiki_agent > backup.sql

# GCP VM (cloud mode)
pg_dump -h <gcp-vm-ip> -U postgres kiki_agent > backup.sql
```

---

## Running tests

```powershell
python tests/test_langsmith.py       # verify LangSmith connection
python tests/test_fallback.py        # verify OpenAI → Gemini fallback
python tools/rag_search/evaluate.py  # verify RAG retrieval quality
```

---

## Common errors

| Error | Cause | Fix |
|---|---|---|
| `OPENAI_API_KEY is not set` | Missing key in `.env` | Copy `.env.example` to `.env` and fill in keys |
| `CHAINLIT_AUTH_SECRET is not set` | Missing in `.env` | Generate with `python -c "import secrets; print(secrets.token_hex(32))"` |
| `syneraheadless.exe not found` | Not on PATH | Set `SYNERA_EXE` in `.env` to the full path |
| `docker: command not found` | Docker not in PATH | Open a new terminal after Docker Desktop starts |
| `POSTGRES_URI is not set` | Missing in `.env` | Add `POSTGRES_URI=postgresql://postgres:pw@localhost:5432/kiki_agent` |
| `Knowledge base unavailable` | Container not running | Run `docker compose up -d` (local mode) |
| `KIKI API connection refused` | KIKI FastAPI server not running | Start the KIKI server separately before running the agent |
| Rate limit error | OpenAI quota hit | Gemini fallback fires automatically — no action needed |
| `Synera API error: connection refused` | Synera API not running | Double-click `start_synera.bat` on Desktop |
| `ERR_NGROK_3200` | ngrok tunnel offline | Run `start_synera.bat` to restart the tunnel |
| GCS `credentials error` | Bad or missing GCS key in `.env` | Check `GCS_CLIENT_EMAIL` and `GCS_PRIVATE_KEY` in `.env` |
