import fitz  # PyMuPDF


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Pulls text out of a PDF, preserving rough reading order.

    Reused from the resume-screener project: blocks are sorted top-to-bottom,
    left-to-right so multi-column resumes don't come out scrambled.
    """
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        text_blocks = []
        for page in doc:
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: (b[1], b[0]))
            for b in blocks:
                if b[4].strip():
                    text_blocks.append(b[4].replace("\xa0", " "))
        return " ".join(text_blocks)
