from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
import re


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"w": W, "r": R}
A = "{" + W + "}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROPOSAL_ROOT = PROJECT_ROOT / "docs" / "proposal"
TEMPLATE = PROPOSAL_ROOT / "template" / "Template-ProposalSkripsi-v3.0.docx"
DRAFT = PROPOSAL_ROOT / "drafts" / "draft_proposal_bab1-3.docx"
OUTPUT = PROPOSAL_ROOT / "output" / "proposal_bab1-3_aligned_template.docx"


def q(tag):
    return A + tag


def attr(element, name):
    return element.get(q(name)) if element is not None else None


def text_of(element):
    return "".join((node.text or "") for node in element.iter(q("t")))


def make(tag, **attrs):
    element = ET.Element(q(tag))
    for key, value in attrs.items():
        element.set(q(key), str(value))
    return element


def set_style(paragraph, style_id):
    ppr = paragraph.find(q("pPr"))
    if ppr is None:
        ppr = ET.Element(q("pPr"))
        paragraph.insert(0, ppr)
    pstyle = ppr.find(q("pStyle"))
    if pstyle is None:
        pstyle = make("pStyle")
        ppr.insert(0, pstyle)
    pstyle.set(q("val"), style_id)


def clear_paragraph_content(paragraph):
    ppr = paragraph.find(q("pPr"))
    for child in list(paragraph):
        if child is not ppr:
            paragraph.remove(child)


def add_run(paragraph, value, *, italic=False, bold=False):
    run = make("r")
    if italic or bold:
        rpr = make("rPr")
        if italic:
            rpr.append(make("i"))
            rpr.append(make("iCs"))
        if bold:
            rpr.append(make("b"))
            rpr.append(make("bCs"))
        run.append(rpr)
    text = make("t")
    if value.startswith(" ") or value.endswith(" "):
        text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    text.text = value
    run.append(text)
    paragraph.append(run)


def markup_runs(value):
    """Convert the small Markdown residue in the draft into Word run formatting."""
    value = value.replace("**", "")
    result = []
    buffer = []
    italic = False
    index = 0
    while index < len(value):
        if value[index] == "`":
            index += 1
            continue
        if value[index] == "*":
            if buffer:
                result.append(("".join(buffer), italic))
                buffer = []
            italic = not italic
            index += 1
            continue
        buffer.append(value[index])
        index += 1
    if buffer:
        result.append(("".join(buffer), italic))
    if not result:
        result = [("", False)]
    return result


def add_text_with_markup(paragraph, value):
    for chunk, italic in markup_runs(value):
        if not chunk:
            continue
        # Keep unresolved decisions visible but visually distinct for review.
        cursor = 0
        for match in re.finditer(r"\[PERLU DIKONFIRMASI[^\]]*\]", chunk):
            if match.start() > cursor:
                add_run(paragraph, chunk[cursor:match.start()], italic=italic)
            add_run(paragraph, match.group(0), italic=True)
            cursor = match.end()
        if cursor < len(chunk):
            add_run(paragraph, chunk[cursor:], italic=italic)


def make_paragraph(style_id, value="", *, page_break=False, alignment=None):
    paragraph = make("p")
    ppr = make("pPr")
    ppr.append(make("pStyle", val=style_id))
    if page_break:
        ppr.append(make("pageBreakBefore"))
    if alignment:
        ppr.append(make("jc", val=alignment))
    paragraph.append(ppr)
    if value:
        add_text_with_markup(paragraph, value)
    return paragraph


def field_run(instruction, fallback):
    runs = []
    begin = make("r")
    begin.append(make("fldChar", fldCharType="begin"))
    runs.append(begin)
    instr = make("r")
    instr_text = make("instrText")
    instr_text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    instr_text.text = " " + instruction + " "
    instr.append(instr_text)
    runs.append(instr)
    separate = make("r")
    separate.append(make("fldChar", fldCharType="separate"))
    runs.append(separate)
    result = make("r")
    result_text = make("t")
    result_text.text = fallback
    result.append(result_text)
    runs.append(result)
    end = make("r")
    end.append(make("fldChar", fldCharType="end"))
    runs.append(end)
    return runs


def make_field_paragraph(style_id, instruction, fallback=""):
    paragraph = make_paragraph(style_id)
    for run in field_run(instruction, fallback):
        paragraph.append(run)
    return paragraph


def make_caption(label, title, chapter, sequence):
    paragraph = make_paragraph("Caption")
    add_run(paragraph, label + " ")
    for run in field_run(r"STYLEREF 1 \s", str(chapter)):
        paragraph.append(run)
    add_run(paragraph, ".")
    for run in field_run(rf"SEQ {label} \* ARABIC \s 1", str(sequence)):
        paragraph.append(run)
    add_run(paragraph, " ")
    add_text_with_markup(paragraph, title)
    return paragraph


def replace_text(paragraph, value, style_id=None):
    if style_id:
        set_style(paragraph, style_id)
    clear_paragraph_content(paragraph)
    add_text_with_markup(paragraph, value)


def direct_paragraph_style(paragraph):
    ppr = paragraph.find(q("pPr"))
    return attr(ppr.find(q("pStyle")), "val") if ppr is not None else None


def strip_manual_heading_number(value):
    value = re.sub(r"^BAB\s+\d+\s+", "", value.strip(), flags=re.I)
    value = re.sub(r"^\d+(?:\.\d+)+\s+", "", value.strip())
    return value.strip()


def set_cell_paragraph_style(paragraph, style_id="BodyText"):
    set_style(paragraph, style_id)
    ppr = paragraph.find(q("pPr"))
    # Tables should not inherit a first-line indent.
    if ppr is not None:
        ind = ppr.find(q("ind"))
        if ind is not None:
            ppr.remove(ind)


def set_run_bold(paragraph):
    for run in paragraph.findall(q("r")):
        rpr = run.find(q("rPr"))
        if rpr is None:
            rpr = make("rPr")
            run.insert(0, rpr)
        if rpr.find(q("b")) is None:
            rpr.append(make("b"))
        if rpr.find(q("bCs")) is None:
            rpr.append(make("bCs"))


def set_table_borders(table):
    tblpr = table.find(q("tblPr"))
    if tblpr is None:
        tblpr = make("tblPr")
        table.insert(0, tblpr)
    tblw = tblpr.find(q("tblW"))
    if tblw is None:
        tblw = make("tblW")
        tblpr.insert(0, tblw)
    tblw.set(q("type"), "pct")
    tblw.set(q("w"), "5000")
    layout = tblpr.find(q("tblLayout"))
    if layout is None:
        layout = make("tblLayout")
        tblpr.append(layout)
    layout.set(q("type"), "autofit")
    borders = tblpr.find(q("tblBorders"))
    if borders is None:
        borders = make("tblBorders")
        tblpr.append(borders)
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        edge = borders.find(q(side))
        if edge is None:
            edge = make(side)
            borders.append(edge)
        edge.set(q("val"), "single")
        edge.set(q("sz"), "4")
        edge.set(q("space"), "0")
        edge.set(q("color"), "000000")


def normalize_table(table):
    table = deepcopy(table)
    set_table_borders(table)
    rows = table.findall(q("tr"))
    for row_index, row in enumerate(rows):
        if row_index == 0:
            trpr = row.find(q("trPr"))
            if trpr is None:
                trpr = make("trPr")
                row.insert(0, trpr)
            if trpr.find(q("tblHeader")) is None:
                trpr.append(make("tblHeader", val="true"))
        for cell in row.findall(q("tc")):
            for paragraph in cell.findall(q("p")):
                set_cell_paragraph_style(paragraph)
                if row_index == 0:
                    set_run_bold(paragraph)
    return table


def cell_paragraph(value, *, bold=False, center=True, shading=None):
    paragraph = make_paragraph("BodyText", value, alignment="center" if center else "left")
    if bold:
        set_run_bold(paragraph)
    return paragraph


def flowchart_table():
    table = make("tbl")
    tblpr = make("tblPr")
    tblpr.append(make("tblW", type="pct", w="5000"))
    borders = make("tblBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        borders.append(make(side, val="nil"))
    tblpr.append(borders)
    table.append(tblpr)
    stages = [
        "Studi literatur dan konstruksi kasus",
        "Persiapan etik dan audit dataset UB–IIUM",
        "Quality control, deduplikasi, dan pemeriksaan unit pasien",
        "Patient-level split, preprocessing, dan augmentasi training",
        "Pelatihan EfficientNet-B4 dan ResNet-50",
        "Evaluasi internal serta cross-dataset UB→IIUM dan IIUM→UB",
        "Analisis error, metadata, kinerja komputasi, dan Grad-CAM",
        "Sintesis hasil, keterbatasan, dan kesimpulan",
    ]
    for index, stage in enumerate(stages):
        row = make("tr")
        cell = make("tc")
        tcpr = make("tcPr")
        tcpr.append(make("shd", val="clear", fill="EAF2F8"))
        tcpr.append(make("tcW", type="pct", w="5000"))
        tcBorders = make("tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            tcBorders.append(make(side, val="single", sz="8", color="4472C4"))
        tcpr.append(tcBorders)
        cell.append(tcpr)
        cell.append(cell_paragraph(stage, bold=True, center=True))
        row.append(cell)
        table.append(row)
        if index < len(stages) - 1:
            arrow = make("tr")
            arrow_cell = make("tc")
            arrow_cell.append(cell_paragraph("↓", bold=True, center=True))
            arrow.append(arrow_cell)
            table.append(arrow)
    return table


def ensure_update_fields(settings_root):
    update = settings_root.find(q("updateFields"))
    if update is None:
        update = make("updateFields")
        settings_root.insert(0, update)
    update.set(q("val"), "true")


def apply_list_restarts(elements):
    """Give each logical top-level list its own template-compatible numId."""
    # These IDs are the template's top-level decimal list definitions.
    restart_ids = iter([19, 20, 42, 43, 44, 46, 47, 48, 19, 20])
    in_list = False
    for element in elements:
        if element.tag != q("p"):
            in_list = False
            continue
        style = direct_paragraph_style(element)
        if style != "ListNumber":
            in_list = False
            continue
        if in_list:
            continue
        ppr = element.find(q("pPr"))
        if ppr is None:
            ppr = make("pPr")
            element.insert(0, ppr)
        old = ppr.find(q("numPr"))
        if old is not None:
            ppr.remove(old)
        numpr = make("numPr")
        numpr.append(make("ilvl", val="0"))
        numpr.append(make("numId", val=str(next(restart_ids))))
        ppr.append(numpr)
        in_list = True


def clone_cover(template_body):
    paragraphs = template_body.findall(q("p"))
    cover = [deepcopy(paragraphs[index]) for index in range(0, 25)]
    replacements = {
        0: ("JUDUL PROPOSAL SKRIPSI", "Evaluasi Lintas Cohort EfficientNet-B4 untuk Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa", "Title"),
        1: ("PROPOSAL SKRIPSI", "PROPOSAL SKRIPSI", "AcademicLevel"),
        5: ("Disusun oleh:", "Disusun oleh:", "Author"),
        6: ("Nama Mahasiswa", "Fatoni Murfid Syaafii", "Author"),
        7: ("NIM: 123456789", "NIM: 235150207111014", "Author"),
        18: ("NAMA PROGRAM STUDI", "PROGRAM STUDI TEKNIK INFORMATIKA", "Institution"),
        19: ("NAMA JURUSAN", "JURUSAN TEKNIK INFORMATIKA", "Institution"),
        20: ("FAKULTAS ILMU KOMPUTER", "FAKULTAS ILMU KOMPUTER", "Institution"),
        21: ("UNIVERSITAS BRAWIJAYA", "UNIVERSITAS BRAWIJAYA", "Institution"),
        22: ("MALANG", "MALANG", "Institution"),
        23: ("TAHUN", "[TAHUN PENGAJUAN]", "Institution"),
    }
    for index, (_, value, style) in replacements.items():
        replace_text(cover[index], value, style)
    return cover


def build_front_matter(template_body):
    elements = clone_cover(template_body)
    elements.append(make_paragraph("DefaultHeading", "DAFTAR ISI", page_break=True))
    elements.append(make_field_paragraph(
        "TOC1",
        r'TOC \h \z \t "Heading 1,1,Heading 2,2,Heading 3,3,Reference Heading,1,Default Heading,1"',
        "Perbarui daftar isi dengan Ctrl+A, F9.",
    ))
    elements.append(make_paragraph("DefaultHeading", "DAFTAR TABEL", page_break=True))
    elements.append(make_field_paragraph("TOC1", r'TOC \h \z \c "Tabel"', "Perbarui daftar tabel dengan Ctrl+A, F9."))
    elements.append(make_paragraph("DefaultHeading", "DAFTAR GAMBAR", page_break=True))
    elements.append(make_field_paragraph("TOC1", r'TOC \h \z \c "Gambar"', "Perbarui daftar gambar dengan Ctrl+A, F9."))

    template_paragraphs = template_body.findall(q("p"))
    section_break = deepcopy(template_paragraphs[74])
    elements.append(section_break)
    return elements


def transform_body(draft_body, template_body):
    body_elements = build_front_matter(template_body)
    paragraph_index = 0
    table_index = 0
    for child in list(draft_body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            original = child
            current_index = paragraph_index
            paragraph_index += 1
            if current_index < 9:
                continue
            original_style = direct_paragraph_style(original)
            value = text_of(original).strip()
            if current_index == 97:
                body_elements.append(flowchart_table())
                body_elements.append(make_caption("Gambar", "Diagram Alir Penelitian", 3, 1))
                continue
            if current_index == 148:
                body_elements.append(make_paragraph("ReferenceHeading", "DAFTAR REFERENSI", page_break=True))
                continue
            if current_index == 84:
                body_elements.append(make_caption("Tabel", "Rancangan sintesis penelitian terdahulu", 2, 1))
                continue
            if current_index == 147:
                body_elements.append(make_paragraph("BodyTextFirstIndent", value))
                body_elements.append(make_caption("Tabel", "Jadwal Penelitian", 3, 1))
                continue
            if current_index >= 149:
                body_elements.append(make_paragraph("References", value))
                continue
            if original_style in {"Heading1", "Heading2", "Heading3"}:
                clean = strip_manual_heading_number(value)
                if clean.upper() in {"PENDAHULUAN", "LANDASAN KEPUSTAKAAN", "METODOLOGI"}:
                    style = "Heading1"
                elif re.match(r"^3\.7\.", value):
                    style = "Heading3"
                else:
                    style = "Heading2"
                body_elements.append(make_paragraph(style, clean))
                continue
            if original_style and original_style.startswith("List"):
                body_elements.append(make_paragraph("ListNumber", value))
                continue
            if original_style == "Caption":
                body_elements.append(make_paragraph("Caption", value))
                continue
            body_elements.append(make_paragraph("BodyTextFirstIndent", value))
        elif tag == "tbl":
            if table_index == 0:
                body_elements.append(normalize_table(child))
            elif table_index == 1:
                body_elements.append(normalize_table(child))
            table_index += 1

    return body_elements


def main():
    ET.register_namespace("w", W)
    ET.register_namespace("r", R)
    with ZipFile(TEMPLATE) as template_zip, ZipFile(DRAFT) as draft_zip:
        template_document = ET.fromstring(template_zip.read("word/document.xml"))
        draft_document = ET.fromstring(draft_zip.read("word/document.xml"))
        template_body = template_document.find(q("body"))
        draft_body = draft_document.find(q("body"))
        final_elements = transform_body(draft_body, template_body)
        apply_list_restarts(final_elements)
        final_body = ET.Element(q("body"))
        for element in final_elements:
            final_body.append(element)
        final_body.append(deepcopy(template_body.find(q("sectPr"))))
        template_document.remove(template_body)
        template_document.append(final_body)

        settings = ET.fromstring(template_zip.read("word/settings.xml"))
        ensure_update_fields(settings)

        with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as output_zip:
            for item in template_zip.infolist():
                if item.filename in {"word/document.xml", "word/settings.xml"}:
                    continue
                output_zip.writestr(item, template_zip.read(item.filename))
            output_zip.writestr("word/document.xml", ET.tostring(template_document, encoding="utf-8", xml_declaration=True))
            output_zip.writestr("word/settings.xml", ET.tostring(settings, encoding="utf-8", xml_declaration=True))
    print(OUTPUT)


if __name__ == "__main__":
    main()
