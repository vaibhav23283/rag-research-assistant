import fitz  # PyMuPDF
import os

def extract_text_from_pdf(pdf_path: str) -> list:
    """
    Extract text from each page of a PDF.
    Returns a list of dicts: {text, page_num, source}
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text")

        # Skip empty pages
        if not text.strip():
            continue

        pages.append({
            "text":     text,
            "page_num": page_num + 1,
            "source":   os.path.basename(pdf_path)
        })

    doc.close()
    return pages


def extract_from_multiple_pdfs(pdf_paths: list) -> list:
    """Process multiple PDFs and combine all pages."""
    all_pages = []

    for path in pdf_paths:
        try:
            pages = extract_text_from_pdf(path)
            all_pages.extend(pages)
            print(f"Extracted {len(pages)} pages from {os.path.basename(path)}")
        except Exception as e:
            print(f"ERROR extracting {path}: {e}")

    return all_pages