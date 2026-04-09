# Claims Processing Pipeline

A FastAPI + LangGraph service that processes medical-claim PDFs through a multi-agent extraction workflow.

---

## Architecture

```
POST /api/process
       │
       ▼
  ┌──────────────────────────────────────────────────────┐
  │                  LangGraph Pipeline                  │
  │                                                      │
  │  START                                               │
  │    │                                                 │
  │    ▼                                                 │
  │  [Segregator Agent] ── classifies every page         │
  │    │            └─ into 9 document types             │
  │    │                                                 │
  │    ├──────────────────┬──────────────────┐           │
  │    ▼                  ▼                  ▼           │
  │  [ID Agent]  [Discharge Agent]  [Itemized Agent]     │
  │  identity_   discharge_         itemized_bill        │
  │  document    summary pages      pages only           │
  │  pages only  only                                    │
  │    │                  │                  │           │
  │    └──────────────────┴──────────────────┘           │
  │                        │                             │
  │                        ▼                             │
  │                 [Aggregator Node]                    │
  │                        │                             │
  │                       END                            │
  └──────────────────────────────────────────────────────┘
```

### Node responsibilities

| Node | Input | Output |
|------|-------|--------|
| **Segregator** | Full PDF | `page_classification` dict + routing lists |
| **ID Agent** | Only `identity_document` pages | Patient name, DOB, IDs, policy details |
| **Discharge Agent** | Only `discharge_summary` pages | Diagnosis, admit/discharge dates, physician |
| **Itemized Agent** | Only `itemized_bill` pages | Line items, costs, total amount |
| **Aggregator** | All agent results | Merged final JSON |

### Supported document types (Segregator)

`claim_forms` · `cheque_or_bank_details` · `identity_document` · `itemized_bill` · `discharge_summary` · `prescription` · `investigation_report` · `cash_receipt` · `other`

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/your-username/claims-pipeline.git
cd claims-pipeline

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Gemini API key
echo "GEMINI_API_KEY=AIza..." >> .env
```

### 3. Run

```bash
uvicorn app.main:app --reload
```

Server starts on `http://localhost:8000`

---

## API

### `POST /api/process`

| Field | Type | Description |
|-------|------|-------------|
| `claim_id` | string (form) | Unique identifier for this claim |
| `file` | PDF (multipart) | The PDF claim document |

#### Example (curl)

```bash
curl -X POST http://localhost:8000/api/process \
  -F "claim_id=CLM-001" \
  -F "file=@/path/to/claim.pdf"
```

#### Example response

```json
{
  "claim_id": "CLM-001",
  "processed_at": "2024-01-15T10:30:00+00:00",
  "page_classification": {
    "1": "identity_document",
    "2": "discharge_summary",
    "3": "itemized_bill",
    "4": "itemized_bill"
  },
  "agent_routing": {
    "id_pages": [1],
    "discharge_pages": [2],
    "itemized_pages": [3, 4]
  },
  "extracted_data": {
    "identity": {
      "patient_name": "John Doe",
      "date_of_birth": "1985-04-20",
      "policy_details": {
        "policy_number": "POL-987654",
        "insurer": "Star Health Insurance"
      }
    },
    "discharge_summary": {
      "primary_diagnosis": "Type 2 Diabetes Mellitus",
      "admission_date": "2024-01-08",
      "discharge_date": "2024-01-12",
      "attending_physician": { "name": "Dr. Priya Sharma" }
    },
    "itemized_bill": {
      "total_amount": 45200.00,
      "currency": "INR",
      "items": [
        { "description": "Room charges (4 days)", "amount": 20000 },
        { "description": "Consultation fee", "amount": 2500 },
        { "description": "Lab tests", "amount": 8700 },
        { "description": "Medicines", "amount": 14000 }
      ]
    }
  },
  "errors": []
}
```

---

## Docker

```bash
docker build -t claims-pipeline .
docker run -p 8000:8000 -e GEMINI_API_KEY=AIza... claims-pipeline
```

---

## Deployment (Render)

1. Push the repo to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set environment variable `ANTHROPIC_API_KEY`
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API framework | FastAPI |
| Orchestration | LangGraph |
| LLM | Google Gemini 1.5 Flash |
| PDF text extraction | pdfplumber |
| PDF rasterisation | PyMuPDF (fitz) |
| Deployment | Docker / Render |

---

## Project Structure

```
claims-pipeline/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── agents/
│   │   ├── segregator.py        # Page classification + routing
│   │   ├── id_agent.py          # Identity extraction
│   │   ├── discharge_agent.py   # Discharge summary extraction
│   │   ├── itemized_agent.py    # Itemized bill extraction
│   │   └── aggregator.py        # Result merger
│   ├── graph/
│   │   ├── state.py             # Shared pipeline state (dataclass)
│   │   └── pipeline.py          # LangGraph graph definition + async runner
│   └── utils/
│       ├── pdf_utils.py         # PDF text + image helpers
│       └── llm.py               # Anthropic client wrapper
├── requirements.txt
├── Dockerfile
└── README.md
```
