import re

import fitz


def load_pdf(path: str) -> str:
    doc = fitz.open(path)
    pages = [page.get_text() for page in doc]
    doc.close()
    text = "\n".join(pages)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
