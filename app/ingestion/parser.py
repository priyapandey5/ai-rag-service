import io
import re
from pypdf import PdfReader
from PIL import Image

try:
    import pytesseract
except ImportError:
    pytesseract = None


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving English and Hindi (Devanagari) characters."""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(text: str) -> str:
    """Simple script-based language detector for English, Hindi, or Mixed."""
    has_hindi = bool(re.search(r"[\u0900-\u097F]", text))
    has_english = bool(re.search(r"[A-Za-z]", text))
    if has_hindi and has_english:
        return "hi-en"
    if has_hindi:
        return "hi"
    return "en"


def parse_document_bytes(filename: str, data: bytes, ocr_lang: str = "eng+hin") -> dict:
    """Extract text from PDF, image (OCR), or plain text files for English & Hindi."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    extracted = ""
    method = "text"

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        extracted = "\n".join(pages)
        method = "pypdf"
    elif ext in {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}:
        if pytesseract is None:
            raise RuntimeError("pytesseract is not installed.")
        img = Image.open(io.BytesIO(data))
        extracted = pytesseract.image_to_string(img, lang=ocr_lang)
        method = f"ocr:{ocr_lang}"
    else:
        extracted = data.decode("utf-8", errors="ignore")
        method = "utf8_text"

    cleaned = clean_text(extracted)
    return {
        "filename": filename,
        "text": cleaned,
        "language": detect_language(cleaned),
        "extraction_method": method,
        "char_count": len(cleaned),
    }