import io
import json
import re
import sqlite3
from datetime import datetime

import fitz  # PyMuPDF
import numpy as np
import pytesseract
import streamlit as st
from PIL import Image

try:
    from pyzbar.pyzbar import decode
    BARCODE_AVAILABLE = True
except Exception:
    decode = None
    BARCODE_AVAILABLE = False

try:
    pytesseract.get_tesseract_version()
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

try:
    from rapidocr_onnxruntime import RapidOCR
    RAPIDOCR_AVAILABLE = True
except Exception:
    RapidOCR = None
    RAPIDOCR_AVAILABLE = False


DB_NAME = "documents.db"


@st.cache_resource
def get_rapidocr_engine():
    if not RAPIDOCR_AVAILABLE:
        return None
    return RapidOCR()


def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS extracted_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT,
            file_type TEXT,
            invoice_number TEXT,
            amount TEXT,
            doc_date TEXT,
            vendor TEXT,
            emails TEXT,
            barcodes TEXT,
            raw_text TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def ocr_from_image(pil_image: Image.Image) -> str:
    # OCR uchun oddiy va ishonchli yo'l
    if TESSERACT_AVAILABLE:
        return pytesseract.image_to_string(pil_image)

    if RAPIDOCR_AVAILABLE:
        engine = get_rapidocr_engine()
        if engine is None:
            return ""
        result, _ = engine(np.array(pil_image))
        if not result:
            return ""
        # result: [ [box, text, score], ... ]
        return "\n".join([row[1] for row in result if len(row) >= 2 and row[1]])

    return ""


def get_pdf_preview_and_text(file_bytes: bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page = doc[0]

    # Preview uchun first page ni rasmga aylantiramiz
    pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8))
    preview_image = Image.open(io.BytesIO(pix.tobytes("png")))

    # Agar PDF ichida text bo'lsa to'g'ridan-to'g'ri olamiz
    direct_text = "".join([p.get_text() for p in doc]).strip()

    # Text bo'lmasa, OCR qilamiz
    if direct_text:
        full_text = direct_text
    else:
        full_text = ocr_from_image(preview_image)

    doc.close()
    return preview_image, full_text


def extract_fields(text: str):
    cleaned = " ".join(text.split())

    invoice_patterns = [
        r"(?:invoice|inv)[\s#:\-]*([A-Z0-9\-]{4,})",
        r"(?:receipt)[\s#:\-]*([A-Z0-9\-]{4,})",
    ]
    invoice_number = ""
    for p in invoice_patterns:
        m = re.search(p, cleaned, flags=re.IGNORECASE)
        if m:
            invoice_number = m.group(1)
            break

    amount_patterns = [
        r"(?:total|amount due|grand total)[\s:]*([$€£]?\s?\d[\d,]*(?:\.\d{1,2})?)",
        r"([$€£]?\s?\d[\d,]*(?:\.\d{1,2})?)\s?(?:usd|eur|uzs|sum)?",
    ]
    amount = ""
    for p in amount_patterns:
        m = re.search(p, cleaned, flags=re.IGNORECASE)
        if m:
            amount = m.group(1).strip()
            break

    date_patterns = [
        r"\b(\d{4}[./-]\d{1,2}[./-]\d{1,2})\b",
        r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b",
        r"\b([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})\b",
    ]
    doc_date = ""
    for p in date_patterns:
        m = re.search(p, cleaned)
        if m:
            doc_date = m.group(1)
            break

    email_list = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    emails = sorted(list(set(email_list)))

    vendor = ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:7]:
        if not re.search(r"(invoice|receipt|date|total|amount)", line, flags=re.IGNORECASE):
            vendor = line
            break

    return {
        "invoice_number": invoice_number,
        "amount": amount,
        "date": doc_date,
        "vendor": vendor,
        "emails": emails,
    }


def decode_barcodes(pil_image: Image.Image):
    if not BARCODE_AVAILABLE:
        return []

    results = []
    for item in decode(pil_image):
        results.append(
            {
                "type": item.type,
                "value": item.data.decode("utf-8", errors="ignore"),
            }
        )
    return results


def save_to_db(file_name: str, file_type: str, extracted: dict, barcodes: list, raw_text: str):
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO extracted_docs (
            file_name, file_type, invoice_number, amount, doc_date, vendor,
            emails, barcodes, raw_text, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            file_name,
            file_type,
            extracted.get("invoice_number", ""),
            extracted.get("amount", ""),
            extracted.get("date", ""),
            extracted.get("vendor", ""),
            json.dumps(extracted.get("emails", []), ensure_ascii=False),
            json.dumps(barcodes, ensure_ascii=False),
            raw_text,
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def main():
    st.set_page_config(page_title="Invoice & Receipt OCR", layout="wide")
    st.title("📄 Intelligent Invoice & Receipt OCR Agent")
    st.write("PDF yoki rasm yuklang. Tizim invoice/receipt ma'lumotlarini avtomatik ajratadi.")
    if not TESSERACT_AVAILABLE and not RAPIDOCR_AVAILABLE:
        st.warning(
            "OCR engine topilmadi. Image OCR ishlamaydi, faqat textli PDF ishlashi mumkin."
        )
    elif not TESSERACT_AVAILABLE and RAPIDOCR_AVAILABLE:
        st.info("Tesseract topilmadi. Image OCR uchun RapidOCR fallback ishlatiladi.")

    init_db()

    uploaded_file = st.file_uploader(
        "File upload qiling (PDF/Image)",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
    )

    if not uploaded_file:
        st.info("Iltimos, PDF yoki image yuklang.")
        return

    file_name = uploaded_file.name
    file_bytes = uploaded_file.read()
    file_ext = file_name.split(".")[-1].lower()

    try:
        if file_ext == "pdf":
            preview_image, text = get_pdf_preview_and_text(file_bytes)
            file_type = "pdf"
        else:
            preview_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            text = ocr_from_image(preview_image)
            file_type = "image"
    except Exception as e:
        st.error(f"Faylni o'qishda xatolik: {e}")
        return

    st.subheader("Preview")
    st.image(preview_image, caption=file_name, use_container_width=True)

    extracted = extract_fields(text)
    barcodes = decode_barcodes(preview_image)
    extracted["barcodes"] = barcodes

    if not BARCODE_AVAILABLE:
        st.warning("Barcode kutubxonasi (zbar) topilmadi. Barcode qismi vaqtincha o'chirilgan.")
    if not TESSERACT_AVAILABLE and not RAPIDOCR_AVAILABLE and file_type == "image":
        st.warning("OCR engine topilmagani uchun image OCR natijasi bo'sh bo'lishi mumkin.")

    st.subheader("Metric Cards")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Invoice Number", extracted.get("invoice_number") or "Topilmadi")
    c2.metric("Amount", extracted.get("amount") or "Topilmadi")
    c3.metric("Date", extracted.get("date") or "Topilmadi")
    c4.metric("Emails", str(len(extracted.get("emails", []))))

    st.subheader("Formatted Fields")
    st.write(f"**Vendor:** {extracted.get('vendor') or 'Topilmadi'}")
    st.write(f"**Invoice Number:** {extracted.get('invoice_number') or 'Topilmadi'}")
    st.write(f"**Amount:** {extracted.get('amount') or 'Topilmadi'}")
    st.write(f"**Date:** {extracted.get('date') or 'Topilmadi'}")
    st.write(f"**Emails:** {', '.join(extracted.get('emails', [])) or 'Topilmadi'}")

    if barcodes:
        st.success(f"{len(barcodes)} ta barcode topildi.")
    else:
        st.warning("Barcode topilmadi.")

    st.subheader("JSON Output")
    st.json(extracted)

    if st.button("Save to database"):
        try:
            save_to_db(file_name, file_type, extracted, barcodes, text)
            st.success("Ma'lumotlar database'ga muvaffaqiyatli saqlandi ✅")
        except Exception as e:
            st.error(f"Database'ga saqlashda xatolik: {e}")


if __name__ == "__main__":
    main()
