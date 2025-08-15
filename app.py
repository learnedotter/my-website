"""
ROR Draft — Minimal, privacy-first FastAPI app

Run locally:
1) python -m venv .venv && source .venv/bin/activate
2) pip install -r requirements.txt
3) cp .env.example .env  # then put your OpenAI key in .env
4) uvicorn app:app --reload

Open http://127.0.0.1:8000/ and submit the form with a text-based PDF.

Notes:
- No DB, no persistence. Files are kept in memory or temp only and deleted after response.
- Only application/pdf accepted; max 25 MB.
- If extracted text < 300 chars, you will get HTTP 400 (likely scanned; OCR to be added later).
"""

import io
import json
import os
import re
import tempfile
import hashlib
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from pydantic_settings import BaseSettings, SettingsConfigDict
from pypdf import PdfReader
from docx import Document

try:
	from openai import OpenAI
except Exception as e:
	OpenAI = None  # type: ignore


class Settings(BaseSettings):
	model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
	openai_api_key: str | None = None


settings = Settings()


SYSTEM_PROMPT = """
You are a coverage attorney drafting Reservation of Rights letters.

STRUCTURE
1) Intro with claim identifiers and non-waiver.
2) Brief facts (only from supplied inputs; no inventions).
3) Insuring Agreement summary: short quotes or labeled paraphrases with section/endorsement names.
4) Potentially applicable exclusions/endorsements (each subheading): what it says; why it may apply; facts that matter.
5) Duty-to-defend posture for the given jurisdiction (high level; no citations).
6) Conditions potentially implicated (notice, cooperation, other insurance) if relevant.
7) Closing with reservation language and contact.

RULES
- Do not fabricate policy text; cite section/endorsement names when paraphrasing.
- Neutral, partner-facing tone; concise; no final indemnity conclusion.
- Output ONLY strict JSON with keys:
  letter_body (plain text),
  exposure_summary (string, 5–9 sentences),
  open_questions (array of strings).
"""


MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

app = FastAPI()


def load_index_html() -> str:
	index_path = Path(__file__).parent / "templates" / "index.html"
	if not index_path.exists():
		raise HTTPException(status_code=500, detail="Missing template: templates/index.html")
	return index_path.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
	return HTMLResponse(content=load_index_html())


async def _read_pdf_to_bytes_with_hash(upload: UploadFile) -> tuple[bytes, str]:
	if upload.content_type != "application/pdf":
		raise HTTPException(status_code=415, detail="Only application/pdf is accepted")

	sha256 = hashlib.sha256()
	buffer = io.BytesIO()
	total = 0
	while True:
		chunk = await upload.read(CHUNK_SIZE)
		if not chunk:
			break
		total += len(chunk)
		if total > MAX_UPLOAD_BYTES:
			raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB limit")
		sha256.update(chunk)
		buffer.write(chunk)

	pdf_bytes = buffer.getvalue()
	hash_hex = sha256.hexdigest()
	await upload.close()
	return pdf_bytes, hash_hex


def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
	try:
		reader = PdfReader(io.BytesIO(pdf_bytes))
		texts: List[str] = []
		for page in reader.pages:
			try:
				page_text = page.extract_text() or ""
				if page_text.strip():
					texts.append(page_text)
			except Exception:
				continue
		combined = "\n\n".join(texts).strip()
		return combined
	except Exception:
		raise HTTPException(status_code=400, detail="Unable to read PDF; ensure it is not encrypted or corrupted")


def _ensure_min_text_length(text: str) -> None:
	if len(text) < 300:
		raise HTTPException(status_code=400, detail="Extracted text too short; PDF is likely scanned or empty. OCR to be added later.")


def _build_user_content(
	matter_name: str,
	jurisdiction: str,
	line_of_coverage: str,
	duty_to_defend: str,
	exclusions: str,
	notes: str,
	extracted_policy_text: str,
) -> str:
	return (
		f"""
Matter: {matter_name}
Jurisdiction: {jurisdiction}
Line of coverage: {line_of_coverage}
Duty to defend: {duty_to_defend}
Selected exclusions: {exclusions}
Notes: {notes}
----
POLICY / MEMO TEXT:
{extracted_policy_text}
""".strip()
	)


def _get_openai_client() -> OpenAI:
	if OpenAI is None:
		raise HTTPException(status_code=500, detail="OpenAI SDK not available")
	api_key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
	if not api_key:
		raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")
	return OpenAI(api_key=api_key)


def _call_openai_json(user_content: str) -> dict:
	client = _get_openai_client()
	try:
		response = client.chat.completions.create(
			model="gpt-4o",
			messages=[
				{"role": "system", "content": SYSTEM_PROMPT},
				{"role": "user", "content": user_content},
			],
			response_format={"type": "json_object"},
			temperature=0.2,
			max_tokens=3000,
		)
		content = response.choices[0].message.content or ""
		data = json.loads(content)
		expected = {"letter_body", "exposure_summary", "open_questions"}
		missing = expected.difference(data.keys())
		if missing:
			raise HTTPException(status_code=502, detail=f"Model output missing keys: {', '.join(sorted(missing))}")
		return data
	except HTTPException:
		raise
	except json.JSONDecodeError:
		raise HTTPException(status_code=502, detail="Model returned invalid JSON")
	except Exception as e:
		raise HTTPException(status_code=502, detail="Upstream model error")


def _generate_docx(letter_body: str, exposure_summary: str, open_questions: List[str]) -> str:
	doc = Document()
	# Title
	doc.add_heading("Reservation of Rights", level=1)
	# Letter body paragraphs
	for para in re.split(r"\n\s*\n", letter_body.strip()):
		if para.strip():
			doc.add_paragraph(para.strip())
	# Exposure Summary
	doc.add_heading("Exposure Summary", level=2)
	for para in re.split(r"\n\s*\n", exposure_summary.strip() or ""):
		if para.strip():
			doc.add_paragraph(para.strip())
	# Open Questions
	doc.add_heading("Open Questions", level=2)
	for item in open_questions:
		clean = str(item).strip()
		if clean:
			doc.add_paragraph(clean, style="List Bullet")
	# Save to temp file
	tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
	try:
		doc.save(tmp.name)
		return tmp.name
	finally:
		tmp.close()


def _safe_filename_from_matter(matter_name: str) -> str:
	base = re.sub(r"[^A-Za-z0-9._-]+", "_", matter_name.strip()) or "matter"
	return f"ROR_{base}.docx"


@app.post("/draft")
async def draft(
	background_tasks: BackgroundTasks,
	matter_name: str = Form(...),
	email: Optional[str] = Form(None),
	jurisdiction: str = Form(...),
	line_of_coverage: str = Form(...),
	duty_to_defend: str = Form(...),
	exclusions: Optional[str] = Form(""),
	notes: Optional[str] = Form(""),
	pdf: UploadFile = File(...),
):
	if duty_to_defend not in {"Yes", "No"}:
		raise HTTPException(status_code=400, detail="duty_to_defend must be 'Yes' or 'No'")

	pdf_bytes, file_hash = await _read_pdf_to_bytes_with_hash(pdf)
	text = _extract_text_from_pdf(pdf_bytes)
	_ensure_min_text_length(text)

	user_content = _build_user_content(
		matter_name=matter_name,
		jurisdiction=jurisdiction,
		line_of_coverage=line_of_coverage,
		duty_to_defend=duty_to_defend,
		exclusions=exclusions or "",
		notes=notes or "",
		extracted_policy_text=text,
	)

	data = _call_openai_json(user_content)
	letter_body = str(data.get("letter_body", "")).strip()
	exposure_summary = str(data.get("exposure_summary", "")).strip()
	open_questions = data.get("open_questions", [])
	if not isinstance(open_questions, list):
		raise HTTPException(status_code=502, detail="open_questions must be an array")

	docx_path = _generate_docx(letter_body, exposure_summary, open_questions)
	filename = _safe_filename_from_matter(matter_name)

	background_tasks.add_task(lambda p: os.path.exists(p) and os.remove(p), docx_path)

	return FileResponse(
		path=docx_path,
		media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
		filename=filename,
		headers={
			"X-File-Hash": file_hash,
			"X-Work-Product": "true",
		},
	)