"""Render submission/report.md to a self-contained HTML file and a PDF.

    python code/render_report.py
    python code/render_report.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"

Needs the `markdown` package. The PDF is printed by a headless Chromium browser
(Edge or Chrome); images are embedded in the HTML, so it can be shared on its own.
"""
from __future__ import annotations

import argparse
import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parents[1]
BROWSERS = [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       color: #1a1a1a; max-width: 180mm; margin: 0 auto; }
h1 { font-size: 17pt; margin: 0 0 6pt; line-height: 1.2; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #ddd; padding-bottom: 2pt; }
p, li { margin: 4pt 0; }
ul, ol { padding-left: 18pt; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f1; padding: 0 2pt; border-radius: 2px; }
pre { background: #f3f3f1; padding: 6pt 8pt; border-radius: 3px; margin: 6pt 0; white-space: pre-wrap;
      page-break-inside: avoid; }
pre code { padding: 0; background: none; font-size: 8.5pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6pt 0; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #e1e0d9; padding: 3pt 5pt; text-align: right; }
th:first-child, td:first-child { text-align: left; white-space: nowrap; }
h2 { break-after: avoid; page-break-after: avoid; }
thead th { border-bottom: 1.5px solid #888; }
tr:last-child td { border-top: 1.5px solid #888; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt; page-break-inside: avoid; }
p:has(> img) { page-break-inside: avoid; }
"""


def embed_images(html: str, base: Path) -> str:
    def repl(m):
        src = m.group(1)
        path = (base / src).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode()
        return f'src="data:{mime};base64,{data}"'
    return re.sub(r'src="([^"]+)"', repl, html)


def find_browser(given: str | None) -> str:
    for b in ([given] if given else BROWSERS):
        if Path(b).exists() or shutil.which(b):
            return b
    raise SystemExit("No Edge/Chrome found; pass --browser")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(REPO / "submission" / "report.md"))
    ap.add_argument("--browser")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)

    src = Path(args.src)
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)   # R Markdown front matter
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    body = markdown.markdown(text, extensions=["tables", "sane_lists", "fenced_code"])
    body = embed_images(body, src.parent)
    html = (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f"<title>{title}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n")
    out_html = src.with_suffix(".html")
    out_html.write_text(html, encoding="utf-8")
    print("Wrote", out_html.relative_to(REPO))

    if args.no_pdf:
        return
    out_pdf = src.with_suffix(".pdf")
    browser = find_browser(args.browser)
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)
    print("Wrote", out_pdf.relative_to(REPO))


if __name__ == "__main__":
    main()
