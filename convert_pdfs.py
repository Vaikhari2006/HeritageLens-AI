"""Converts every PDF in the  pdfs  folder into a .txt file in the  data  folder."""
import os
from pypdf import PdfReader

os.makedirs("pdfs", exist_ok=True)
os.makedirs("data", exist_ok=True)

found = False
for f in os.listdir("pdfs"):
    if f.lower().endswith(".pdf"):
        found = True
        reader = PdfReader(os.path.join("pdfs", f))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        out = os.path.join("data", f[:-4] + ".txt")
        open(out, "w", encoding="utf-8").write(text)
        print("converted", f, "->", len(text.split()), "words")

if not found:
    print("No PDFs found. Put your downloaded PDF files inside the 'pdfs' folder first.")
