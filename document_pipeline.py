import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz
import pytesseract
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


CATEGORIES = {
    "identity_document": ["identity card", "passport", "residence permit"],
    "employment_contract": ["employment contract", "hiring letter"],
    "payslip": ["payslip", "salary slip"],
    "invoice": ["invoice"],
    "tax_form": ["tax form", "cud", "single certification"],
    "other": ["unclassifiable"],
}

CATEGORY_FIELDS = {
    "identity_document": [
        "first_name",
        "last_name",
        "date_of_birth",
        "document_number",
        "expiry_date",
    ],
    "employment_contract": [
        "employee_name",
        "employer_name",
        "start_date",
        "contract_type",
        "salary",
        "signing_date",
    ],
    "payslip": [
        "employee_name",
        "employer_name",
        "pay_period",
        "gross_pay",
        "net_pay",
        "payment_date",
    ],
    "invoice": [
        "issuer",
        "recipient",
        "invoice_number",
        "invoice_date",
        "total_amount",
        "currency",
    ],
    "tax_form": [
        "taxpayer_name",
        "tax_year",
        "tax_id",
        "total_income",
        "withholding_tax",
        "form_number",
    ],
    "other": [],
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
DEFAULT_DATA_DIR = Path(r"C:\myProject\simpleversion\data")
SUPPORTED_EXTENSIONS = {".pdf", *IMAGE_EXTENSIONS}


class PipelineError(Exception):
    pass


def resolve_input_path(input_arg: Optional[str]) -> Path:
    if input_arg:
        candidate = Path(input_arg)
        if candidate.is_dir():
            files = sorted(
                [
                    path
                    for path in candidate.iterdir()
                    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
                ]
            )
            if not files:
                raise PipelineError(f"No supported files found in directory: {candidate}")
            return files[0]
        return candidate

    preferred_dir = DEFAULT_DATA_DIR
    fallback_dir = Path(__file__).resolve().parent / "data"

    for directory in [preferred_dir, fallback_dir]:
        if not directory.exists() or not directory.is_dir():
            continue

        pdf_files = sorted(
            [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"]
        )
        if pdf_files:
            return pdf_files[0]

        other_supported = sorted(
            [
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        if other_supported:
            return other_supported[0]

    raise PipelineError(
        "No input provided and no supported file found in data folder. "
        f"Checked: {preferred_dir} and {fallback_dir}"
    )


def extract_text_from_pdf(file_path: Path, min_text_chars: int = 80) -> Tuple[str, Dict[str, Any]]:
    """Extract text from PDF with PyMuPDF, with OCR fallback for scan-heavy documents."""
    doc = fitz.open(file_path)

    extracted_pages: List[str] = []
    page_text_lengths: List[int] = []

    for page in doc:
        text = page.get_text("text").strip()
        extracted_pages.append(text)
        page_text_lengths.append(len(text))

    direct_text = "\n\n".join([x for x in extracted_pages if x])

    metadata: Dict[str, Any] = {
        "source_type": "pdf",
        "page_count": len(doc),
        "direct_text_chars": len(direct_text),
        "ocr_used": False,
    }

    if len(direct_text) >= min_text_chars:
        return direct_text, metadata

    ocr_pages: List[str] = []
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        ocr_text = pytesseract.image_to_string(img)
        ocr_pages.append(ocr_text.strip())

    ocr_text_all = "\n\n".join([x for x in ocr_pages if x])

    if len(ocr_text_all) > len(direct_text):
        metadata["ocr_used"] = True
        metadata["ocr_text_chars"] = len(ocr_text_all)
        return ocr_text_all, metadata

    metadata["ocr_used"] = True
    metadata["ocr_text_chars"] = len(ocr_text_all)
    return direct_text, metadata


def extract_text_from_image(file_path: Path) -> Tuple[str, Dict[str, Any]]:
    """Extract text from image with Tesseract OCR."""
    image = Image.open(file_path)
    text = pytesseract.image_to_string(image)

    metadata = {
        "source_type": "image",
        "ocr_used": True,
        "direct_text_chars": 0,
        "ocr_text_chars": len(text),
    }
    return text, metadata


def classify_and_extract_with_llm(
    text: str,
    model: str = "llama-3.3-70b-versatile",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    groq_api_key = api_key or os.getenv("GROQ_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if groq_api_key:
        client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")
    elif openai_api_key:
        client = OpenAI(api_key=openai_api_key)
    else:
        raise PipelineError("Missing API key. Set GROQ_API_KEY (preferred) or OPENAI_API_KEY.")

    fields_description = {
        category: fields for category, fields in CATEGORY_FIELDS.items() if fields
    }

    prompt = {
        "task": "Classify and extract key fields from a document text.",
        "allowed_categories": list(CATEGORIES.keys()),
        "field_schema": fields_description,
        "rules": [
            "Choose exactly one category.",
            "Extract only values explicitly present or strongly implied.",
            "If a field is missing, use null.",
            "Return JSON only. No markdown.",
        ],
        "output_schema": {
            "category": "one of allowed_categories",
            "fields": "object with keys from selected category only",
            "evidence_keywords": "list of short text snippets that support category",
            "classification_consistent": "boolean",
        },
        "document_text": text[:20000],
    }

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an information extraction engine. Output valid JSON only.",
            },
            {
                "role": "user",
                "content": json.dumps(prompt, ensure_ascii=False),
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw = (response.choices[0].message.content or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"LLM did not return valid JSON. Raw output: {raw}") from exc

    category = parsed.get("category", "other")
    if category not in CATEGORIES:
        parsed["category"] = "other"

    allowed_fields = set(CATEGORY_FIELDS.get(parsed["category"], []))
    extracted_fields = parsed.get("fields", {}) or {}

    if allowed_fields:
        parsed["fields"] = {
            key: extracted_fields.get(key)
            for key in CATEGORY_FIELDS[parsed["category"]]
        }
    else:
        parsed["fields"] = {}

    parsed.setdefault("evidence_keywords", [])
    parsed.setdefault("classification_consistent", False)
    return parsed



def compute_confidence(
    category: str,
    fields: Dict[str, Any],
    text: str,
    classification_consistent: bool,
) -> Dict[str, Any]:
    expected_fields = CATEGORY_FIELDS.get(category, [])
    expected_count = len(expected_fields)

    if expected_count == 0:
        field_coverage = 0.0
        filled_count = 0
    else:
        filled_count = 0
        for field in expected_fields:
            value = fields.get(field)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            filled_count += 1
        field_coverage = filled_count / expected_count

    text_length = len(text.strip())

    if category == "other":
        if text_length < 40:
            score = "low"
        elif text_length < 120:
            score = "medium"
        else:
            score = "medium" if classification_consistent else "low"
    else:
        if field_coverage >= 0.7 and text_length >= 150 and classification_consistent:
            score = "high"
        elif field_coverage >= 0.4 and text_length >= 80:
            score = "medium"
        else:
            score = "low"

    return {
        "confidence": score,
        "heuristic_details": {
            "text_length": text_length,
            "expected_fields": expected_count,
            "filled_fields": filled_count,
            "field_coverage": round(field_coverage, 2),
            "classification_consistent": bool(classification_consistent),
        },
    }


def process_document(input_path: Path, model: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    if not input_path.exists():
        raise PipelineError(f"Input file does not exist: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        text, extraction_meta = extract_text_from_pdf(input_path)
    elif suffix in IMAGE_EXTENSIONS:
        text, extraction_meta = extract_text_from_image(input_path)
    else:
        raise PipelineError(
            "Unsupported file type. Supported: PDF, PNG, JPG, JPEG, TIFF, BMP, WEBP"
        )

    llm_result = classify_and_extract_with_llm(text=text, model=model, api_key=api_key)

    confidence_result = compute_confidence(
        category=llm_result["category"],
        fields=llm_result["fields"],
        text=text,
        classification_consistent=llm_result.get("classification_consistent", False),
    )

    return {
        "input_file": str(input_path),
        "extraction_metadata": extraction_meta,
        "category": llm_result["category"],
        "fields": llm_result["fields"],
        "evidence_keywords": llm_result.get("evidence_keywords", []),
        "confidence": confidence_result["confidence"],
        "heuristic_details": confidence_result["heuristic_details"],
        "text_preview": text[:600],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text, classify document, and extract key fields."
    )
    parser.add_argument(
        "--input",
        required=False,
        help=(
            "Path to PDF/image file or directory. If omitted, the script searches "
            "C:/myProject/simpleversion/data first, then ./data"
        ),
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile")),
        help=(
            "Model name (default: LLM_MODEL env var, then OPENAI_MODEL, "
            "then llama-3.3-70b-versatile)"
        ),
    )
    parser.add_argument(
        "--output",
        default="result.json",
        help="Path to output JSON file (default: result.json)",
    )
    parser.add_argument(
        "--api-key",
        required=False,
        help="LLM API key. If provided, it overrides GROQ_API_KEY and OPENAI_API_KEY.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)

    result = process_document(input_path=input_path, model=args.model, api_key=args.api_key)

    output_path = Path(args.output)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
