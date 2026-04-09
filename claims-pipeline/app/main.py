import uuid
import tempfile
import os
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.graph.pipeline import run_pipeline

app = FastAPI(
    title="Claims Processing Pipeline",
    description="LangGraph-powered PDF claims extraction service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"status": "ok", "service": "Claims Processing Pipeline"}


@app.post("/api/process")
async def process_claim(
    claim_id: str = Form(...),
    file: UploadFile = File(...),
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save upload to a temp file so pdfplumber / PyMuPDF can open it by path
    suffix = f"_{uuid.uuid4().hex}.pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = await run_pipeline(claim_id=claim_id, pdf_path=tmp_path)
    finally:
        os.unlink(tmp_path)

    return result
