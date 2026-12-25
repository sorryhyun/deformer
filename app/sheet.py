"""MusicXML -> sheet music as PDF (optional `transcribe` group): Verovio engraves the pages as SVG, Typst sets them on A4.

Both are self-contained wheels, so no MuseScore, LilyPond or cairo is needed. Title, tempo and page numbers are Typst's:
Verovio would write them in fonts that are not in the PDF (the tempo's note symbol came out as an empty box).
"""
import importlib.util
import re
import threading
from pathlib import Path

# A4 in mm. The music fills the page between the two bands, whose height is the same on every page (Verovio's pages are).
TOP, BOTTOM, SIDE = 22, 14, 13
PAGE = """#set page(paper: "a4", margin: 0pt)
#set text(size: 9pt, fill: luma(90))
#let side = {side}mm
#let quarter = box(width: 5pt, height: 11pt, baseline: 1pt, {{
  place(bottom + left, rotate(-20deg, ellipse(width: 4.6pt, height: 3.4pt, fill: black)))
  place(bottom + left, dx: 4.1pt, dy: -1.6pt, line(angle: -90deg, length: 9pt, stroke: .6pt))
}})
#let sheet(n) = {{
  if n > 1 {{ pagebreak() }}
  if n == 1 {{
    context {{                                    // a long title is set smaller, on one line
      let line(size) = text(size, black, weight: "bold", sys.inputs.title)
      let size = calc.max(8pt, 17pt * calc.min(1, (210mm - 2 * side) / measure(line(17pt)).width))
      place(top + center, dy: 9mm, block(width: 210mm - 2 * side, height: 7mm, clip: true, line(size)))
    }}
    place(top + left, dx: side, dy: 17.5mm, text(10pt, black, sys.inputs.part))
    if sys.inputs.bpm != "" {{ place(top + right, dx: -side, dy: 17mm, text(10pt, black)[#quarter #h(1pt) = #sys.inputs.bpm]) }}
  }} else {{
    place(top + left, dx: side, dy: 11mm, block(width: 150mm, height: 4mm, clip: true, sys.inputs.title))
    place(top + right, dx: -side, dy: 11mm, sys.inputs.part)
  }}
  place(top + left, dy: {top}mm, image("p" + str(n) + ".svg", width: 210mm))
  place(bottom + center, dy: -7mm)[#n / {pages}]
}}
#for n in range(1, {pages} + 1) {{ sheet(n) }}
"""
_lock = threading.Lock()   # Verovio keeps its fonts in global state


def installed() -> bool:
    return all(importlib.util.find_spec(m) for m in ("verovio", "typst"))


def engrave(xml: str, scale: int) -> list[str]:
    """One SVG per page."""
    import verovio
    with _lock:
        tk = verovio.toolkit(False)
        # Its default path is per thread and set by the import alone, and the server's requests come on many threads
        if not tk.setResourcePath(str(Path(verovio.__file__).parent / "data")):
            raise RuntimeError("Verovio's fonts are missing")
        tk.setOptions({"pageWidth": 2100, "pageHeight": 10 * (297 - TOP - BOTTOM), "pageMarginLeft": 10 * SIDE, "pageMarginRight": 10 * SIDE,
                       "pageMarginTop": 20, "pageMarginBottom": 20, "scale": scale, "scaleToPageSize": True, "svgViewBox": True,
                       "header": "none", "footer": "none", "breaks": "auto", "justifyVertically": True})
        if not tk.loadData(xml):
            raise ValueError("Verovio could not read the MusicXML")
        return [tk.renderToSVG(i + 1) for i in range(tk.getPageCount())]


def to_pdf(xml: str, title: str, part: str = "") -> bytes:
    """xml: score.to_musicxml's. part: written under the title."""
    import typst
    bpm = re.search(r"<per-minute>(.*?)</per-minute>", xml)
    xml = re.sub(r"<direction [^>]*>.*?</direction>", "", xml)            # only the tempo, which PAGE writes
    full = xml.count("<score-part ") > 1
    if not full:                                                          # its name is in the header already
        xml = re.sub(r"<part-abbreviation>.*?</part-abbreviation>", "", re.sub(r"<part-name>.*?</part-name>", "<part-name/>", xml))
    pages = engrave(xml, 75 if full else 100)                             # many staves: smaller
    files = {f"p{i}.svg": svg.encode() for i, svg in enumerate(pages, 1)}
    files["main.typ"] = PAGE.format(side=SIDE, top=TOP, pages=len(pages)).encode()
    return typst.compile(files, sys_inputs={"title": title, "part": part, "bpm": bpm[1] if bpm else ""})
