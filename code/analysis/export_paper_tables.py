"""Export the numbered BBOT tables at the precision displayed in the manuscript."""
from pathlib import Path
import csv
import re
import sys


SOURCE, AUX, DEST = (Path(path) for path in sys.argv[1:])
CAPTION = re.compile(r"\\caption(?:of\{table\})?\{([^{}]+)\}\\label\{(tab:[^{}]+)\}")
NUMBER = re.compile(r"\\newlabel\{(tab:[^{}]+)\}\{\{([^{}]+)\}\{(\d+)\}")
MULTICOLUMN = re.compile(r"^\\multicolumn\{(\d+)\}\{(?:[^{}]|\{\})*\}\{(.*)\}$")


def readable(cell):
    cell = cell.strip().replace(r"\textperiodcentered{}", "·")
    cell = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", cell)
    cell = re.sub(r"\\ensuremath\{(-)\}", r"\1", cell)
    cell = re.sub(r"\\\(([\d.]+)\\times\\\)", r"\1×", cell)
    cell = re.sub(r"\\shortstack\[c\]\{(.*?)\}", lambda m: m[1].replace("\\\\", " / "), cell)
    return cell.replace(r"\(\downarrow\)", "?").replace(r"\(\uparrow\)", "?").replace(r"\%", "%").replace("~", " ")


def csv_rows(block):
    wrote_symbol_header = False
    for line in block.splitlines():
        line = line.strip()
        if line.startswith(r"\caption") or not re.search(r"\\\\\*?$", line):
            continue
        cells = []
        for cell in re.sub(r"\\\\\*?$", "", line).split("&"):
            span = MULTICOLUMN.fullmatch(cell.strip())
            if span:
                cells.extend([readable(span[2])] + [""] * (int(span[1]) - 1))
            else:
                cells.append(readable(cell))
        if cells != ["Symbol", "Definition"] or not wrote_symbol_header:
            yield cells
        if cells == ["Symbol", "Definition"]:
            wrote_symbol_header = True


text = SOURCE.read_text(encoding="utf-8")
numbers = {label: (number, page) for label, number, page in NUMBER.findall(AUX.read_text(encoding="utf-8"))}
DEST.mkdir()
manifest = []
notes = []
for capture in CAPTION.finditer(text):
    caption, label = capture.groups()
    number, page = numbers[label]
    if label == "tab:1":
        tail = text[capture.end():text.index(r"\end{longtable}", capture.end())]
        interior = tail[tail.index(r"\toprule"):]
    else:
        table_start = re.search(r"\\begin\{(tabular\*?)\}", text[capture.end():])
        assert table_start is not None, label
        start = capture.end() + table_start.start()
        finish = text.index(r"\end{" + table_start[1] + "}", start)
        interior = text[start:finish]
        tail = text[finish:]
        match_note = re.match(
            r"\\end\{tabular\*?\}\s*\\BBOTDisplayNote(?:\[[^\]]+\])?\{([^\n]*)\}\s*", tail
        )
        if match_note:
            notes.append((number, readable(match_note[1])))
    name = "Table_" + number + "_" + re.sub(r"\W+", "_", caption.lower()).strip("_") + ".csv"
    rows = list(csv_rows(interior))
    assert rows and all(len(row) == len(rows[0]) for row in rows), (label, rows)
    with (DEST / name).open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerows(rows)
    manifest.append((number, caption, name, label, page))

assert [row[0] for row in manifest] == ["1", "2", "3", "4", "5", "6", "A.1", "D.1", "D.2", "D.3", "D.4"]
with (DEST / "index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.writer(stream)
    writer.writerow(("paper_table", "caption", "file", "tex_label", "pdf_page"))
    writer.writerows(manifest)
with (DEST / "notes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.writer(stream)
    writer.writerow(("paper_table", "note"))
    writer.writerows(notes)
print(f"Exported {len(manifest)} tables and {len(notes)} notes.")
