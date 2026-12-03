# AI Invoice Auditor

Drop an invoice (PDF, Word or scanned image, in English, Spanish or German) into a folder. The agent:

1. reads it (pdfplumber / python-docx / Tesseract OCR),
2. translates it to English,
3. pulls out the fields,
4. fetches the matching PO, vendor and SKUs from the ERP,
5. checks the invoice against them.

Each invoice ends with a recommendation of **approve**, **review** or **reject** and a JSON + HTML report. An auditor can correct fields in the web UI and re-validate. Anyone can ask questions about processed invoices in plain English, answered with RAG over Qdrant.

The whole stack runs from one command as six Docker containers. The LLM is either **Amazon Nova Lite on AWS Bedrock** (section 3) or a **local model on your Mac** through Ollama, with no AWS account (section 3b).

---

## 1. Architecture

```mermaid
flowchart LR
    U([Auditor's browser]) -->|:8501| UI[streamlit-ui]
    F[(./data/incoming<br/>invoice files)] --> AG
    UI -->|HTTP agent:8000<br/>corrections, ask, revalidate| AG[agent<br/>LangGraph + FastAPI]
    UI -.->|read-only SQL| PG
    AG -->|HTTP mock-erp:8000| ERP[mock-erp<br/>FastAPI]
    ERP -->|read-only SQL<br/>erp schema| PG[(postgres<br/>erp · audit · langgraph)]
    AG -->|audit rows + checkpoints| PG
    AG -->|vectors| QD[(qdrant)]
    AG -->|LLM + embedding cache| RD[(redis)]
    AG -->|LLM_PROVIDER=bedrock<br/>Nova Lite, Titan embeddings| BR{{AWS Bedrock}}
    AG -.->|LLM_PROVIDER=ollama<br/>host.docker.internal:11434| OL{{Ollama on your Mac<br/>qwen2.5, bge-m3}}
    AG --> R[(./data/reports<br/>JSON + HTML)]
```

### Processing graph

`agent/workflow.py`, one file per node in `agent/nodes/`:

```
monitor → extract_pdf | extract_docx | extract_image → translate → parse_fields
        → fetch_erp → data_validation → business_validation → report → index
re-validation:  load_for_revalidation → fetch_erp → …
any error:      → fail
```

### Question graph

`agent/rag/`:

```
router ──sql──→ sql_answer
   └──rag──→ retrieve → augment → generate → reflect ─(score > 0.7 or 3 tries)→ done
                 ↑                                │
                 └──────────── rewrite ←──────────┘
```

Every step of both graphs is checkpointed in PostgreSQL (`langgraph` schema, `durability="sync"`). An agent that crashes mid-invoice continues from its last finished step on restart.

Full design: [`agent/LLD.md`](agent/LLD.md).

### Services

| Service | Image | Host port → container | Role | Data |
|---|---|---|---|---|
| `postgres` | `postgres:16.14-bookworm` | 5432 → 5432 | ERP tables, audit trail, LangGraph checkpoints | volume `pgdata` |
| `qdrant` | `qdrant/qdrant:v1.19.1` | 6333 → 6333 | vector search for RAG | volume `qdrant_data` (derived, rebuildable) |
| `redis` | `redis:7.4.10-bookworm` | 6379 → 6379 | LLM / embedding cache | none on purpose (cache only) |
| `mock-erp` | built from `mock_erp/` | **8001** → 8000 | read-only ERP API over the `erp` schema | — |
| `agent` | built from `agent/` | 8000 → 8000 | pipeline, RAG, HTTP API | `./data/incoming`, `./data/reports` |
| `streamlit-ui` | built from `streamlit_ui/` | 8501 → 8501 | auditor web UI | `./data/reports` (read-only) |

Containers talk to each other by **service name and container port** (`postgres:5432`, `mock-erp:8000`, `agent:8000`), never `localhost`. Host ports are only for your browser and tools.

### Where the data lives

| PostgreSQL schema | Written by | Contents |
|---|---|---|
| `erp` | `db/init/01_erp_schema.sql` (first start) | vendors, sku_master, purchase_orders, po_line_items. mock-erp reads it; nothing writes it. |
| `audit` | agent only | invoice_audit, invoice_line_items, file_events, validation_runs, discrepancies, human_feedback |
| `langgraph` | agent (PostgresSaver) | every graph checkpoint |

Each schema has a single writer:

- **Agent:** has no access to the `erp` schema. It reaches ERP data only through `mock-erp`.
- **Streamlit UI:** uses a read-only database session. Every change goes through the agent API.
- **Human corrections:** stored as new rows. The original extraction is never overwritten.

---

## 2. Project layout

```
invoice-auditor/
├── compose.yaml              # the 6 services
├── .env.example              # copy to .env for AWS Bedrock (never commit .env)
├── .env.mac.example          # or this one: local model on your Mac with Ollama
├── db/
│   ├── init/01_erp_schema.sql    # ERP tables + your ERP_mockdata rows
│   ├── init/02_audit_schema.sql  # audit + langgraph schemas
│   └── tools/json_to_erp_sql.py  # regenerates 01_ from the ERP JSON files
├── mock_erp/                 # FastAPI: /po, /po/{po}, /vendor/{id}, /sku/{code}, /health
├── agent/
│   ├── app.py  workflow.py  state.py  LLD.md
│   ├── config/   settings.py, rules.yaml, prompts.yaml, rules.py, logging_setup.py
│   ├── database/ connection.py, audit_repo.py, checkpointer.py
│   ├── nodes/    one file per graph node
│   ├── services/ OCR, PDF/DOCX, LLM, ERP client, checks, decision, reports, Qdrant, …
│   ├── rag/      graph.py, state.py, nodes/ (router, retrieve, augment, generate, reflect, rewrite, sql_answer)
│   ├── schemas/  API request models
│   ├── templates/report.html.j2
│   └── tests/    87 unit tests + sample invoices + check_extract_image.py
├── streamlit_ui/             # app.py, views/ (overview, invoices, ask, system), ui/ (db, agent_client, components)
└── data/
    ├── incoming/             # drop invoices here
    ├── reports/              # generated reports appear here
    └── samples/              # 5 test invoices (EN/ES/DE, PDF/DOCX/scans)
```

---

## 3. Run it

**Prerequisites**

- Docker with Compose v2.
- An AWS account with Bedrock access to **Amazon Nova Lite** and **Titan Text Embeddings V2**, enabled in the Bedrock console under *Model access*. No AWS account? Use the Mac setup in **section 3b** instead.

**Steps**

1. Create your `.env` and fill it in:

   ```bash
   cp .env.example .env
   ```

   Set `POSTGRES_PASSWORD`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION_NAME`. On Linux, also set `APP_UID=$(id -u)`.

2. Build and start the stack:

   ```bash
   docker compose up --build -d
   ```

3. Wait until all six services show `healthy`. The first start takes 1–2 minutes while the database loads.

   ```bash
   docker compose ps
   ```

4. Process the sample invoices:

   ```bash
   cp data/samples/* data/incoming/
   ```

   The watcher polls every 5 seconds.

5. Open **http://localhost:8501**.

**Expected results for the samples**

| File | Language / type | Expected | Why |
|---|---|---|---|
| `INV_EN_001.pdf` | English PDF | approve | matches PO, vendor and GST |
| `INV_ES_002.docx` | Spanish Word | approve | no vendor id printed, so it is taken from the PO |
| `INV_DE_003.pdf` | German PDF | review | unit price 8% above the PO (tolerance 5%) |
| `INV_EN_005_scan.png` | scanned image | review | GST 18% vs 10% in the SKU master |
| `INV_EN_006_scan.png` | scanned image | review | vendor name doesn't match the ERP |

Supported files: `.pdf .docx .png .jpg .jpeg .tif .tiff`.

### What you can do in the UI

| Page | What it does |
|---|---|
| **Overview** | Counts by outcome, the invoices that need attention, and the latest invoices. |
| **Invoices** | Filter and pick an invoice, then switch between its views (see below). |
| **Ask** | Questions such as "Why was INV-DE-003 flagged?" or "How many invoices need review?". Counting questions are answered from SQL; *why/what* questions use RAG with a quality score and sources. |
| **System** | Service status, rebuild the Qdrant index from PostgreSQL, resume interrupted runs, recent file events. |

The views on the Invoices page are:

- **Issues**
- **Line items**
- **Correct fields:** stage corrections, then *Save and re-validate*.
- **Extracted text**
- **ERP evidence**
- **History:** runs, corrections and the checkpoint trail.
- **Report**

### Agent API (also at http://localhost:8000/docs)

```bash
curl localhost:8000/health
curl -X POST localhost:8000/process -H 'content-type: application/json' -d '{"file_name":"INV_EN_001.pdf"}'
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Why was INV-DE-003 flagged?"}'
curl localhost:8000/invoices/<invoice_id>/checkpoints        # every saved step of that invoice's run
curl -X POST localhost:8000/admin/reindex                    # rebuild Qdrant from PostgreSQL
curl localhost:8001/po/PO-1004                               # mock-erp from the host (port 8001)
```

---

## 3b. On a Mac with a local model (no AWS)

The LLM and the embeddings run in **Ollama** directly on your Mac, while the six containers stay exactly the same. Ollama runs on the Mac, not in Docker, because Docker on a Mac cannot use the Apple GPU. Inside a container the model would run on the CPU only and be several times slower.

**You need**

- Docker Desktop for Mac (Apple Silicon or Intel). Every image used here has an Apple Silicon (arm64) build.
- Ollama: download it from https://ollama.com/download.
- Memory: 16 GB is comfortable with `qwen2.5:7b`. On an 8 GB Mac use `qwen2.5:3b`.
- About 6 GB of disk for the two models.

**Steps**

1. Install Ollama and open it (a llama icon appears in the menu bar). Check it from Terminal:

   ```bash
   curl localhost:11434/api/version
   ```

2. Download the chat model and the embedding model (once):

   ```bash
   ollama pull qwen2.5:7b      # 8 GB Mac: ollama pull qwen2.5:3b, and set LLM_MODEL=qwen2.5:3b in .env
   ollama pull bge-m3
   ```

3. Create `.env` from the Mac template, then change `POSTGRES_PASSWORD` in it:

   ```bash
   cp .env.mac.example .env
   ```

4. Start the stack and wait for six `healthy` services:

   ```bash
   docker compose up --build -d
   docker compose ps
   ```

5. Drop the samples and open **http://localhost:8501**. The **System** page shows `ollama: Up` and the model in use.

   ```bash
   cp data/samples/* data/incoming/
   ```

**What is different from Bedrock**

| | AWS Bedrock (`.env.example`) | Mac (`.env.mac.example`) |
|---|---|---|
| Chat model | `amazon.nova-lite-v1:0` | `qwen2.5:7b` (`LLM_MODEL`) |
| Embeddings | Titan Text Embeddings V2, 1024 | `bge-m3` (multilingual), 1024 |
| Needs | AWS account and keys | nothing after the downloads; works offline |
| Speed | fast | slower; the first call after a pause also loads the model into memory |
| UI wait for answers | 180 s | 600 s (`AGENT_TIMEOUT_SECONDS`) |

**How it works**

- **Routing.** With `LLM_PROVIDER=ollama`, LiteLLM sends every call to Ollama at `host.docker.internal:11434`, which is how a container reaches your Mac.
- **JSON steps.** Translation, field parsing, routing and answer scoring use Ollama's JSON mode, so a small local model still returns valid JSON.
- **Context window.** It is raised to 8192 tokens (`OLLAMA_NUM_CTX`). Ollama's default is smaller and would silently cut long invoices.
- **Startup check.** The agent checks that Ollama is running and that both models are downloaded. If one is missing, it stops and `docker compose logs agent` shows the exact `ollama pull …` command.
- **Switching.** To switch between Bedrock and Ollama, change `.env` and run `docker compose up -d`.
  - Each embedding model gets its own Qdrant collection (`invoice_chunks__bge-m3`, `invoice_chunks__amazon.titan-embed-text-v2-0`).
  - The first start on a new model rebuilds that collection from PostgreSQL in the background.
  - Cached LLM answers are kept per model, so nothing from the other provider is reused.

**Quality.** A 7B local model translates and extracts less reliably than Nova Lite. The checks and the approve/review/reject decision are deterministic code and never depend on the LLM, and a regex parser catches failed extractions. Still, run the five samples and compare them with the expected table in section 3.

**Teammates on Linux or Windows** can use the same `.env.mac.example` with Ollama installed on their machine. On Linux, Ollama must listen on all interfaces so containers can reach it: set `OLLAMA_HOST=0.0.0.0` for the Ollama service.

---

## 4. Verification checks

Run these from the project root after `docker compose up --build -d`.

**1. Clean start.** All six services come up `healthy`, and logs go to stdout.

```bash
docker compose ps
docker compose logs agent | tail -20
```

**2. End-to-end processing.** Drop the samples, then look at the stored outcomes and the report files.

```bash
cp data/samples/* data/incoming/    # wait about a minute (OCR + LLM); a few minutes with a local model
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c \
  "SELECT invoice_number, recommendation, processing_status FROM audit.invoice_audit ORDER BY detected_at"'
ls data/reports/
```

**3. Data survives `down` / `up`.** The same rows are still there, because named volumes are kept.

```bash
docker compose down
docker compose up -d
# rerun the SELECT from check 2
```

**4. `down -v` deletes the data.** The volumes are removed, so the audit tables are empty again. The init scripts re-run on the fresh volume, so the ERP data comes back.

```bash
docker compose down -v
docker compose up -d
# rerun the SELECT from check 2: 0 rows
```

**5. No secrets in the images.** This prints nothing. Secrets reach containers only at run time from `.env`, and every `.dockerignore` excludes `.env`.

```bash
for i in agent mock-erp streamlit-ui; do
  docker history --no-trunc invoice-auditor/$i:1.0 | grep -iE 'AWS_|SECRET|PASSWORD=' ;
done
docker image ls invoice-auditor/agent   # must be under 1.5 GB
```

**6. Service-name resolution from inside the agent.** The first command prints the IPs of the four other services; the second prints `b'{"status":"ok"}'`.

```bash
docker compose exec agent bash -c 'getent hosts postgres qdrant redis mock-erp'
docker compose exec agent python -c "import urllib.request as u; print(u.urlopen('http://mock-erp:8000/health').read())"
# Mac / Ollama only: the agent reaches Ollama on your Mac
docker compose exec agent python -c "import urllib.request as u; print(u.urlopen('http://host.docker.internal:11434/api/version').read())"
```

### Restart policies

- **Data stores (`unless-stopped`):** always come back, unless you stopped them yourself.
- **App services (`on-failure:3`):** retry a crash three times, then stop. A wrong password or missing credential then shows up as a stopped container with a clear log line, not an endless restart loop.

### Startup order

`depends_on: condition: service_healthy` controls the order:

- **postgres** turns healthy only after the ERP schema is loaded.
- **mock-erp** waits for postgres.
- **agent** waits for postgres, qdrant, redis and mock-erp (and for Ollama on the host when `LLM_PROVIDER=ollama`).
- **streamlit-ui** waits for postgres and the agent.

As a second safeguard, the agent also waits up to 60 s for each dependency itself, then exits with a log line naming the one that is down.

---

## 5. Run the tests without Docker

From the project root:

```bash
(cd agent && pip install -r requirements.txt pytest && pytest -q)          # 87 tests, no services, AWS or Ollama needed
(cd streamlit_ui && pip install -r requirements.txt pytest && pytest -q)   # 5 UI tests (AppTest, faked backends)
(cd mock_erp && pip install -r requirements.txt pytest && pytest -q)       # 5 tests; need a Postgres loaded with
                                                                           # db/init/01_erp_schema.sql (skipped otherwise)
(cd agent && python tests/check_extract_image.py ../data/samples/INV_EN_005_scan.png)   # OCR one image, nothing else
```

The OCR check needs `tesseract` installed locally. Use a separate virtualenv per service if versions clash.

**On a Mac** (Homebrew), set up the agent once:

```bash
brew install python@3.11 tesseract tesseract-lang poppler
cd agent && python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
```

Then, from `agent/` with the virtualenv active:

```bash
pytest -q
python tests/check_extract_image.py ../data/samples/INV_EN_005_scan.png
```

---

## 6. Changing things

- **ERP data.** Put your updated `vendors.json`, `sku_master.json` and `PO Records.json` in one folder, regenerate the seed, then reset the database:

  ```bash
  python db/tools/json_to_erp_sql.py path/to/ERP_mockdata > db/init/01_erp_schema.sql
  docker compose down -v && docker compose up -d
  ```

  Init scripts only run on an **empty** volume, which is why the reset is needed.

- **Tolerances and policies.** Edit `agent/config/rules.yaml`, then rebuild the agent:

  ```bash
  docker compose up -d --build agent
  ```

- **Prompts.** Edit `agent/config/prompts.yaml`.

- **Model.**
  - `LLM_PROVIDER` picks `bedrock` or `ollama`.
  - `LLM_MODEL` sets the one model used for translation, parsing, summaries and RAG answers: `amazon.nova-lite-v1:0` on Bedrock, `qwen2.5:7b` on Ollama.
  - `TRANSLATION_MODEL` and `RAG_MODEL` optionally override it per task; the spec suggests Cohere Command R+ for those two on Bedrock.
  - With Ollama, any chat model you have pulled works, for example `LLM_MODEL=llama3.1:8b`.
  - If you change `EMBEDDING_MODEL`, set `EMBEDDING_DIM` to its vector size.

- **More OCR languages.** Add the Tesseract pack to `OCR_LANG_PACKS` and the code to `OCR_LANGUAGES` in `compose.yaml`; the two must match. Then rebuild the agent.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `port is already allocated` (5432/6379/8000/…) | Something on your machine already uses it (often a local Postgres; on a Mac, Postgres.app or Homebrew Postgres). Change the **left** number in `compose.yaml` ports, e.g. `"5433:5432"`. Containers are unaffected. |
| agent is `unhealthy` or exited | `docker compose logs agent`: the first lines name the dependency it couldn't reach or the missing setting. |
| Bedrock `AccessDeniedException` | Enable model access for Nova Lite and Titan Embeddings V2 in that region, and check the AWS keys in `.env`. |
| Bedrock says the model needs an *inference profile* | Use `LLM_MODEL=us.amazon.nova-lite-v1:0` (or `apac.` / `eu.` for your region). |
| A file in `incoming/` is never processed | Check the extension is supported and look at **System → Recent file activity**. On Linux, set `APP_UID=$(id -u)` in `.env` and rebuild so the container can read and write the bind-mounted folders. |
| UI sidebar says *Agent unreachable* | The agent is still starting (OCR model load and dependency wait). Check `docker compose ps`. |
| `connection refused` to `localhost:8000` **from a container** | Use the service name: `http://agent:8000`, `http://mock-erp:8000`. `localhost` inside a container is that container itself. |
| mock-erp from the host | It is on **8001** (`localhost:8001`). Inside the network it is `mock-erp:8000`. |
| Changed SQL in `db/init/` has no effect | Init scripts run only on an empty volume. Run `docker compose down -v` to reset. |
| Mac: agent exits with `dependencies unreachable …: ollama` | Ollama isn't running. Open the Ollama app, check `curl localhost:11434/api/version` on the Mac, then `docker compose up -d`. |
| Mac: agent exits with `these models are not downloaded` | Run the `ollama pull …` command printed in `docker compose logs agent`, then `docker compose up -d`. |
| Mac: questions or re-validation time out in the UI | Local models are slower. Raise `AGENT_TIMEOUT_SECONDS` in `.env` and run `docker compose up -d`, or use the smaller `qwen2.5:3b`. |
| Mac becomes slow or the fan spins hard | The model and Docker compete for memory. Use `qwen2.5:3b`, close other apps, or lower Docker Desktop's memory in Settings → Resources. |
| RAG answers "no matching documents" | The invoice isn't indexed yet. Use **System → Rebuild search index from the database** or `POST /admin/reindex`. |

---

## 8. Notes and assumptions

- **Vendor names in `01_erp_schema.sql`.** These were completed from cropped screenshots of `vendors.json`. Regenerate the file from the real JSON before you demo (section 6).
- **One model everywhere.** One LLM handles all calls: Nova Lite as the team decided, or a local Ollama model on a Mac. The LLM never does arithmetic: amounts are parsed as `Decimal`, and every check and decision is deterministic code driven by `rules.yaml`.
- **Scaling.** mock-erp and streamlit-ui are stateless and can scale out. The agent runs one worker because the folder watcher must run once. To scale it, replace the folder with object storage or queue events. See `agent/LLD.md` §10.
- **Secrets.** Never commit or submit `.env`. It is excluded by `.gitignore` and by every `.dockerignore`, and no credential is written in `compose.yaml` or any Dockerfile. Only the agent receives the AWS keys (the Mac setup needs none); postgres, mock-erp and the UI get just the database variables, and `docker compose` refuses to start if `POSTGRES_USER` or `POSTGRES_PASSWORD` is missing.
