from fastapi import APIRouter, UploadFile, File, Form
from vision.image_analyzer import analyze_image
from vision.document_analyzer import analyze_document
import tempfile
import os

router = APIRouter()


@router.post("/image")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    question: str = Form(default="Describe this image in detail"),
    language: str = Form(default="ar"),
):
    """Analyze an uploaded image file."""
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = analyze_image(tmp_path, question=question, language=language)
        return {"analysis": result, "language": language, "question": question}
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/document")
async def analyze_document_endpoint(
    file: UploadFile = File(...),
    question: str = Form(default="Summarize this document"),
    language: str = Form(default="ar"),
):
    """Analyze an uploaded document (PDF, txt, md)."""
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = analyze_document(tmp_path, question=question, language=language)
        return {
            "summary": result["summary"],
            "key_points": result["key_points"],
            "document_type": result["document_type"],
            "language": language,
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
