"""QuizForge - AI quiz and flashcard generator (FastAPI backend)."""
import io
import json
import os
from typing import Optional

from google import genai
from google.genai import errors, types
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader

load_dotenv()

MODEL = os.getenv("MODEL", "gemini-3.5-flash")
MAX_SOURCE_CHARS = 12000

app = FastAPI(title="QuizForge")

SYSTEM_PROMPT = """You are an expert teacher who writes high-quality multiple-choice quizzes.
Return ONLY valid JSON (no markdown fences, no commentary) in exactly this shape:
{
  "title": "short quiz title",
  "questions": [
    {
      "question": "question text",
      "options": ["option A", "option B", "option C", "option D"],
      "answer_index": 0,
      "explanation": "1-3 sentences on why the correct answer is right",
      "hint": "a short nudge that does not reveal the answer"
    }
  ]
}
Rules:
- Exactly 4 options per question, exactly one correct.
- Wrong options must be plausible, not obviously silly.
- Vary the position of the correct answer.
- Questions must be answerable from the source material if it is provided.
- Do not repeat questions."""

def get_client() -> genai.Client:
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(500, "GEMINI_API_KEY is not set. Add it to your .env file.")
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def extract_text(upload: UploadFile, data: bytes) -> str:
    name = (upload.filename or "").lower()
    if name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            raise HTTPException(400, "Could not read that PDF.")
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    raise HTTPException(400, "Unsupported file type. Upload a PDF, .txt or .md file.")


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found")
    return json.loads(raw[start : end + 1])


def clean_quiz(data: dict) -> dict:
    questions = []
    for q in data.get("questions", []):
        options = q.get("options", [])
        idx = q.get("answer_index")
        if (
            isinstance(q.get("question"), str)
            and isinstance(options, list)
            and len(options) == 4
            and isinstance(idx, int)
            and 0 <= idx < 4
        ):
            questions.append(
                {
                    "question": q["question"],
                    "options": [str(o) for o in options],
                    "answer_index": idx,
                    "explanation": str(q.get("explanation", "")),
                    "hint": str(q.get("hint", "")),
                }
            )
    if not questions:
        raise ValueError("Model returned no valid questions")
    return {"title": str(data.get("title", "Quiz")), "questions": questions}


@app.post("/api/generate")
async def generate(
    topic: str = Form(""),
    text: str = Form(""),
    num_questions: int = Form(5),
    difficulty: str = Form("medium"),
    file: Optional[UploadFile] = File(None),
):
    source = text.strip()
    if file is not None and file.filename:
        source += "\n" + extract_text(file, await file.read())
    source = source.strip()[:MAX_SOURCE_CHARS]
    topic = topic.strip()

    if not topic and not source:
        raise HTTPException(400, "Enter a topic, paste some text, or upload a file.")

    num_questions = max(1, min(num_questions, 15))
    if difficulty not in {"easy", "medium", "hard"}:
        difficulty = "medium"

    user_prompt = f"Create {num_questions} {difficulty}-difficulty multiple-choice questions."
    if topic:
        user_prompt += f"\nTopic: {topic}"
    if source:
        user_prompt += f"\n\nSource material:\n\"\"\"\n{source}\n\"\"\""

    client = get_client()
    last_error = None
    for _ in range(2):  # one retry if the model returns malformed JSON
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                ),
            )
            return clean_quiz(parse_json(response.text))
        except errors.APIError as e:
            raise HTTPException(502, f"LLM API error: {e}")
        except (ValueError, json.JSONDecodeError) as e:
            last_error = e

# Serve the frontend (must be mounted last)
app.mount("/", StaticFiles(directory="static", html=True), name="static")