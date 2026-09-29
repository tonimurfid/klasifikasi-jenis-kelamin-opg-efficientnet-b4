"""Generate a cell-formula-connected, synthetic small EfficientNet workbook.

The workbook models one tiny MBConv, not all numeric blocks of EfficientNet-B4.
Every forward and backward operation from input to loss is a spreadsheet
formula; no intermediate feature map or gradient is imported as a value.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import openpyxl
import xlsxwriter

import verify_manualisasi_efficientnet as reference_module


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (ROOT / "docs/project/assets/manualisasi_mbconv_20260929"
                  / "manualisasi_efficientnet_b4_rumus_lengkap.xlsx")
OriginalScalar = reference_module.Scalar


class GraphScalar(OriginalScalar):
    nodes: list[GraphScalar] = []

    def __init__(self, value, parents=(), operation=None):
        super().__init__(value, parents)
        self.operation = operation
        self.index = len(type(self).nodes)
        type(self).nodes.append(self)

    def __add__(self, other):
        other = reference_module.as_scalar(other)
        return GraphScalar(self.value + other.value,
                           ((self, 1.0), (other, 1.0)), ("add", self, other))

    __radd__ = __add__

    def __mul__(self, other):
        other = reference_module.as_scalar(other)
        return GraphScalar(self.value * other.value,
                           ((self, other.value), (other, self.value)),
                           ("mul", self, other))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -reference_module.as_scalar(other)

    def __truediv__(self, other):
        return self * reference_module.as_scalar(other) ** -1

    def __pow__(self, power):
        return GraphScalar(self.value ** power,
                           ((self, power * self.value ** (power - 1)),),
                           ("pow", self, power))

    def exp(self):
        value = math.exp(self.value)
        return GraphScalar(value, ((self, value),), ("exp", self))

    def log(self):
        return GraphScalar(math.log(self.value), ((self, 1 / self.value),),
                           ("log", self))


def trace_nodes(value, prefix):
    if isinstance(value, list):
        for i, child in enumerate(value):
            yield from trace_nodes(child, f"{prefix}[{i}]")
    elif isinstance(value, GraphScalar):
        yield prefix, value


def check_graph(graph_result, reference_result):
    for name, node in graph_result["_node_references"]["leaves"].items():
        expected = reference_result["leaf_grads"][name]
        if not math.isclose(node.grad, expected, rel_tol=2e-10, abs_tol=1e-12):
            raise AssertionError((name, node.grad, expected))
    for name, node in graph_result["_node_references"]["params"].items():
        expected = reference_result["parameter_grads"][name]
        if not math.isclose(node.grad, expected, rel_tol=2e-10, abs_tol=1e-12):
            raise AssertionError((name, node.grad, expected))
    for name in reference_result["trace"]:
        if graph_result["trace"][name] != reference_result["trace"][name]:
            # Floating summation order is identical; this guards source drift.
            raise AssertionError(f"Forward mismatch at {name}")


def build(output: Path) -> dict:
    reference_result = reference_module.run()
    verification = reference_module.verify(reference_result)
    GraphScalar.nodes = []
    reference_module.Scalar = GraphScalar
    try:
        graph_result = reference_module.run(return_nodes=True)
    finally:
        reference_module.Scalar = OriginalScalar
    check_graph(graph_result, reference_result)
    nodes = GraphScalar.nodes
    refs = graph_result["_node_references"]
    named_leaves = {id(node): name for name, node in refs["leaves"].items()}
    by_name = dict(refs["leaves"])
    roots = {name: node for name, node in trace_nodes(refs["trace"], "")}
    trace_map = [(name, node) for key, value in refs["trace"].items()
                 for name, node in trace_nodes(value, key)]

    book = xlsxwriter.Workbook(str(output))
    book.set_calc_mode("auto")
    title = book.add_format({"bold": True, "font_size": 14,
                             "font_color": "white", "bg_color": "#17365D"})
    head = book.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
    num = book.add_format({"num_format": "0.000000000000", "border": 1})
    yellow = book.add_format({"num_format": "0.000000000000", "border": 1,
                               "bg_color": "#FFF2CC"})
    note = book.add_format({"text_wrap": True, "valign": "top"})
    formula_count = 0

    def formula(sheet, cell, expression, value, style=num):
        nonlocal formula_count
        sheet.write_formula(cell, expression, style, value)
        formula_count += 1

    def sheet(name, first_width=35):
        ws = book.add_worksheet(name)
        ws.write("A1", name, title)
        ws.freeze_panes(4, 1)
        ws.set_column("A:A", first_width)
        ws.set_column("B:D", 19)
        return ws

    guide = sheet("Panduan", 28)
    guide.set_column("B:B", 100)
    guide_rows = [
        ("STATUS", "LENGKAP untuk satu contoh kecil terhubung: input → stem → ekspansi → depthwise → SE → proyeksi → residual → konvolusi akhir → kepala → BCE → gradien sampai input."),
        ("BATAS ARSITEKTUR", "Bukan perhitungan angka seluruh 32 blok EfficientNet-B4. Satu MBConv rasio ekspansi 2 dipilih untuk memperlihatkan jenis operasi; B4 sebenarnya memakai konfigurasi berbeda per tahap."),
        ("Inputs", "125 daun model = 48 masukan + 77 parameter. Sel kuning boleh diubah. Nilai default sintetis; bukan radiograf atau bobot terlatih."),
        ("Forward", "Setiap node primitif memakai rumus referensi sel untuk +, ×, pangkat, EXP, atau LN. Sel konstanta bernilai tetap; semua masukan dan parameter terhubung ke Inputs."),
        ("Backward", "Untuk setiap node, gradien adalah jumlah kontribusi anak menggunakan aturan rantai dengan referensi Forward dan Backward. Dua jalur SE/residual dan ketergantungan BN tercakup oleh graf."),
        ("Jejak", "Peta nilai antar-lapisan merujuk Forward; bukan nilai impor. Gunakan Filter atau cari nama tahap."),
        ("Adam", "Satu langkah pada bobot kernel stem dan kepala memakai gradien Backward yang terhubung."),
        ("Prediksi/GradCAM", "Kepala inferensi LOKAL pada peta fitur A yang dihitung saat contoh training. Ini bukan forward ulang penuh dengan statistik BN eval."),
        ("Metrik", "Sepuluh skor sintetis TERPISAH, bukan hasil prediksi dari satu citra contoh."),
        ("Pemeriksaan", "Jejak dan Check dibandingkan dengan verifier numerik independen. Cache formula disimpan; kalkulasi ulang di Excel/LibreOffice tetap perlu dilakukan."),
        ("Reproducibility", "Mask dropout [1,0] dan stochastic depth 1 ditetapkan; BN memakai varians populasi empat lokasi; gradien input tidak berarti citra dioptimalkan."),
    ]
    for row, (key, value) in enumerate(guide_rows, 3):
        guide.write(row, 0, key, head)
        guide.write(row, 1, value, note)
        guide.set_row(row, 44)

    inputs = sheet("Inputs", 28)
    inputs.write_row("A4", ["Nama", "Nilai sintetis", "Jenis"], head)
    input_address = {}
    for idx, (name, node) in enumerate(refs["leaves"].items(), 5):
        inputs.write(f"A{idx}", name)
        inputs.write_number(f"B{idx}", node.value, yellow)
        inputs.write(f"C{idx}", "input" if name.startswith("input.") else "parameter")
        input_address[id(node)] = f"Inputs!$B${idx}"
    assert len(input_address) == 125

    forward = sheet("Forward", 28)
    forward.write_row("A4", ["Node", "Nama keluaran", "Operasi", "Nilai / rumus", "Operand"], head)
    forward.set_column("D:D", 23)
    forward.set_column("E:E", 42)
    node_label = {id(node): name for name, node in trace_map}

    def fref(node):
        return f"Forward!D{node.index+5}"

    def bref(node):
        return f"Backward!D{node.index+5}"

    for node in nodes:
        row = node.index + 5
        forward.write_number(f"A{row}", node.index)
        forward.write(f"B{row}", named_leaves.get(id(node), node_label.get(id(node), "")))
        operation = node.operation
        if id(node) in input_address:
            forward.write(f"C{row}", "input/parameter")
            formula(forward, f"D{row}", f"={input_address[id(node)]}", node.value)
        elif operation is None:
            forward.write(f"C{row}", "konstanta")
            forward.write_number(f"D{row}", node.value, yellow)
        else:
            kind, *args = operation
            forward.write(f"C{row}", kind)
            if kind == "add":
                expression = f"={fref(args[0])}+{fref(args[1])}"
            elif kind == "mul":
                expression = f"={fref(args[0])}*{fref(args[1])}"
            elif kind == "pow":
                expression = f"={fref(args[0])}^{args[1]}"
            elif kind == "exp":
                expression = f"=EXP({fref(args[0])})"
            elif kind == "log":
                expression = f"=LN({fref(args[0])})"
            else:
                raise AssertionError(kind)
            formula(forward, f"D{row}", expression, node.value)
            forward.write(f"E{row}", ", ".join(fref(a) for a in args if isinstance(a, GraphScalar)))

    backward = sheet("Backward", 28)
    backward.write_row("A4", ["Node", "Nama keluaran", "Kontribusi anak", "dL/dnode"], head)
    backward.set_column("C:C", 23)
    backward.set_column("D:D", 23)
    child_terms: dict[int, list[str]] = defaultdict(list)
    for child in nodes:
        if child.operation is None:
            continue
        kind, *args = child.operation
        if kind == "add":
            for parent in args:
                child_terms[id(parent)].append(bref(child))
        elif kind == "mul":
            a, b = args
            child_terms[id(a)].append(f"{bref(child)}*{fref(b)}")
            child_terms[id(b)].append(f"{bref(child)}*{fref(a)}")
        elif kind == "pow":
            parent, power = args
            child_terms[id(parent)].append(
                f"{bref(child)}*({power})*{fref(parent)}^({power-1})")
        elif kind == "exp":
            parent = args[0]
            child_terms[id(parent)].append(f"{bref(child)}*{fref(child)}")
        elif kind == "log":
            parent = args[0]
            child_terms[id(parent)].append(f"{bref(child)}/{fref(parent)}")
    loss_node = refs["trace"]["loss"]
    for node in nodes:
        row = node.index + 5
        backward.write_number(f"A{row}", node.index)
        backward.write(f"B{row}", named_leaves.get(id(node), node_label.get(id(node), "")))
        if node is loss_node:
            expression = "=1"
        else:
            terms = child_terms[id(node)]
            expression = "=SUM(" + ",".join(terms) + ")" if terms else "=0"
        backward.write_number(f"C{row}", len(child_terms[id(node)]))
        formula(backward, f"D{row}", expression, node.grad)

    trace = sheet("Jejak", 31)
    trace.write_row("A4", ["Tahap dan indeks", "Nilai terhubung", "Gradien terhubung"], head)
    for row, (name, node) in enumerate(trace_map, 5):
        trace.write(f"A{row}", name)
        formula(trace, f"B{row}", f"={fref(node)}", node.value)
        formula(trace, f"C{row}", f"={bref(node)}", node.grad)

    adam = sheet("Adam", 30)
    adam.write_row("A4", ["Parameter", "θ0", "g1", "β1", "β2", "η", "ε", "m1", "v1",
                          "m̂1", "v̂1", "θ1"], head)
    adam.set_column("B:L", 19)
    for row, name in ((5, "stem.0.1.1"), (6, "head.0")):
        node = by_name[name]
        adam.write(f"A{row}", name)
        formula(adam, f"B{row}", f"={fref(node)}", node.value)
        formula(adam, f"C{row}", f"={bref(node)}", node.grad)
        for col, value in (("D", .9), ("E", .999), ("F", 1e-4), ("G", 1e-8)):
            adam.write_number(f"{col}{row}", value, yellow)
        formula(adam, f"H{row}", f"=(1-D{row})*C{row}", .1*node.grad)
        formula(adam, f"I{row}", f"=(1-E{row})*C{row}^2", .001*node.grad**2)
        formula(adam, f"J{row}", f"=H{row}/(1-D{row})", node.grad)
        formula(adam, f"K{row}", f"=I{row}/(1-E{row})", node.grad**2)
        update = node.value - 1e-4*node.grad/(abs(node.grad)+1e-8)
        formula(adam, f"L{row}", f"=B{row}-F{row}*J{row}/(SQRT(K{row})+G{row})", update)

    h = refs["trace"]["h"]
    head0, head1, bias = (by_name["head.0"], by_name["head.1"], by_name["head.bias"])
    pred = sheet("Prediksi", 35)
    pred.write_row("A4", ["Besaran", "Nilai / rumus", "Keterangan"], head)
    local_z = head0.value*h[0].value + head1.value*h[1].value + bias.value
    local_p = 1/(1+math.exp(-local_z))
    for row, label in ((5,"h1 dari contoh training"),(6,"h2 dari contoh training"),
                       (7,"w1"),(8,"w2"),(9,"bias"),(10,"logit lokal tanpa dropout"),
                       (11,"probabilitas kelas 1"),(12,"ambang"),(13,"prediksi label")):
        pred.write(f"A{row}", label)
    for row, node in ((5,h[0]),(6,h[1]),(7,head0),(8,head1),(9,bias)):
        formula(pred, f"B{row}", f"={fref(node)}", node.value)
    formula(pred, "B10", "=B5*B7+B6*B8+B9", local_z)
    formula(pred, "B11", "=1/(1+EXP(-B10))", local_p)
    pred.write_number("B12", .5, yellow)
    formula(pred, "B13", "=IF(B11>=B12,1,0)", int(local_p >= .5))
    pred.write("A16", "Bukan inferensi ulang BN; hanya kepala lokal pada fitur contoh training.", note)

    cam = sheet("GradCAM", 31)
    cam.write_row("A4", ["Lokasi", "A1", "A2", "α1", "α2", "Peta mentah",
                         "ReLU", "Normalisasi"], head)
    cam.write("A11", "Target kelas (1=laki-laki, 0=perempuan)")
    cam.write_number("B11", 1, yellow)
    a = refs["trace"]["A"]
    raw_cam = []
    for i in range(4):
        row = i+5
        r, c = divmod(i, 2)
        cam.write(f"A{row}", f"({r+1},{c+1})")
        for col, node in (("B",a[0][r][c]),("C",a[1][r][c])):
            formula(cam, f"{col}{row}", f"={fref(node)}", node.value)
        formula(cam, f"D{row}", f"=IF($B$11=1,{fref(head0)}/4,-{fref(head0)}/4)", head0.value/4)
        formula(cam, f"E{row}", f"=IF($B$11=1,{fref(head1)}/4,-{fref(head1)}/4)", head1.value/4)
        raw = head0.value/4*a[0][r][c].value + head1.value/4*a[1][r][c].value
        raw_cam.append(raw)
        formula(cam, f"F{row}", f"=B{row}*D{row}+C{row}*E{row}", raw)
        formula(cam, f"G{row}", f"=MAX(0,F{row})", max(0,raw))
    maximum = max(0,max(raw_cam))
    for i,raw in enumerate(raw_cam):
        row = i+5
        formula(cam, f"H{row}", f"=IF(MAX($G$5:$G$8)=0,0,G{row}/MAX($G$5:$G$8))",
                max(0,raw)/maximum if maximum else 0)
    cam.write("A13", "Skor target lokal")
    formula(cam, "B13", "=IF(B11=1,Prediksi!B10,-Prediksi!B10)", local_z)
    cam.write("A15", "Gradien skor target = ± bobot head / 4; bukan gradien BCE.", note)

    metrics = sheet("Metrik", 31)
    metrics.write_row("A4", ["Sampel", "Label", "Skor kelas 1", "Prediksi",
                             "Kategori"], head)
    labels = [1,1,1,1,0,0,0,0,0,0]
    scores = [.9,.8,.7,.3,.6,.55,.4,.2,.1,.05]
    for i,(label,score) in enumerate(zip(labels,scores),5):
        metrics.write(f"A{i}", f"S{i-4}")
        metrics.write_number(f"B{i}", label, yellow)
        metrics.write_number(f"C{i}", score, yellow)
        guess = int(score >= .5)
        cat = "TP" if label and guess else "FN" if label else "FP" if guess else "TN"
        formula(metrics, f"D{i}", f"=IF(C{i}>=0.5,1,0)", guess)
        formula(metrics, f"E{i}", f'=IF(B{i}=1,IF(D{i}=1,"TP","FN"),IF(D{i}=1,"FP","TN"))', cat)
    for row,label in ((18,"TP"),(19,"FN"),(20,"FP"),(21,"TN")):
        metrics.write(f"A{row}", label)
        formula(metrics, f"B{row}", f'=COUNTIF(E5:E14,"{label}")',
                {"TP":3,"FN":1,"FP":2,"TN":4}[label])
    for row,label in ((23,"Accuracy"),(24,"Balanced accuracy"),(25,"Precision"),
                      (26,"Recall"),(27,"Specificity"),(28,"F1"),(29,"AUC pairs")):
        metrics.write(f"A{row}", label)
    for row,expr,value in (
        (23,"=(B18+B21)/SUM(B18:B21)",.7),
        (24,"=(B18/(B18+B19)+B21/(B21+B20))/2",(3/4+4/6)/2),
        (25,"=B18/(B18+B20)",.6),
        (26,"=B18/(B18+B19)",.75),
        (27,"=B21/(B21+B20)",4/6),
        (28,"=2*B18/(2*B18+B20+B19)",2/3),
        (29,"=AVERAGE(Pasangan_AUC!D5:D28)",.875),
    ):
        formula(metrics, f"B{row}", expr, value)

    pairs = sheet("Pasangan_AUC", 26)
    pairs.write_row("A4", ["Pasangan", "Skor positif", "Skor negatif", "Menang/tie"], head)
    pair_values=[]
    k=0
    for i in range(5,9):
        for j in range(9,15):
            k+=1
            row=k+4
            pairs.write(f"A{row}", f"P{k}")
            formula(pairs, f"B{row}", f"=Metrik!C{i}", scores[i-5])
            formula(pairs, f"C{row}", f"=Metrik!C{j}", scores[j-5])
            val = float(scores[i-5]>scores[j-5])+.5*float(scores[i-5]==scores[j-5])
            pair_values.append(val)
            formula(pairs, f"D{row}", f"=IF(B{row}>C{row},1,IF(B{row}=C{row},0.5,0))", val)
    assert len(pair_values)==24 and sum(pair_values)/24==.875

    check = sheet("Check", 33)
    check.write_row("A4", ["Besaran", "Rumus workbook", "Rujukan terverifikasi",
                            "Selisih absolut", "Status"], head)
    checks=[]
    representative = ("stem_raw[0][0][0]", "stem_bn[0][0][0]", "B[0][0][0]",
                      "expand_raw[0][0][0]", "E[0][0][0]", "depthwise_raw[0][0][0]",
                      "D[0][0][0]", "squeeze[0]", "se_reduce_raw", "gates[0]",
                      "T[0][0][0]", "project_raw[0][0][0]", "Q[0][0][0]",
                      "R[0][0][0]", "final_raw[0][0][0]", "A[0][0][0]",
                      "h[0]", "h_drop[0]", "z", "p", "loss")
    trace_lookup = dict(trace_map)
    for name in representative:
        node=trace_lookup[name]
        checks.append((name,fref(node),node.value))
    for name in ("stem.0.1.1", "expand.0", "depthwise.0.1.1", "se_reduce.0",
                 "se_expand.0", "project.0", "final.0", "head.0", "head.bias"):
        node=by_name[name]
        checks.append(("grad " + name,bref(node),node.grad))
    checks += [("Adam stem","Adam!L5",reference_result["adam_stem_center"]),
               ("BA contoh","Metrik!B24",(3/4+4/6)/2),
               ("AUC contoh","Metrik!B29",.875)]
    for row,(label,source,value) in enumerate(checks,5):
        check.write(f"A{row}",label)
        formula(check,f"B{row}",f"={source}",value)
        check.write_number(f"C{row}",value,yellow)
        formula(check,f"D{row}",f"=ABS(B{row}-C{row})",0.)
        formula(check,f"E{row}",f'=IF(D{row}<1E-9,"OK","CEK")',"OK",head)
    book.close()

    formulas = openpyxl.load_workbook(output, read_only=True, data_only=False)
    values = openpyxl.load_workbook(output, read_only=True, data_only=True)
    counted = sum(cell.data_type == "f" for ws in formulas for row in ws for cell in row)
    if counted != formula_count:
        raise AssertionError((counted, formula_count))
    for row in range(5,5+len(checks)):
        if values["Check"][f"E{row}"].value != "OK":
            raise AssertionError(f"Check row {row}")
    for sheet_name,cell in (("Forward","D5"),("Backward","D5"),
                            ("Adam","L5"),("Prediksi","B10"),
                            ("Metrik","B24"),("GradCAM","F5")):
        if formulas[sheet_name][cell].data_type != "f":
            raise AssertionError((sheet_name,cell))
    return {"output":str(output), "graph_nodes":len(nodes), "formula_count":counted,
            "crosschecks":len(checks), "independent_gradient_checks":
            verification["leaf_gradients_checked"],
            "max_gradient_error":verification["max_absolute_gradient_error"],
            "scope":"one small connected training-mode MBConv; not all B4 blocks"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing workbook: {args.output}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=build(args.output)
    print(report)


if __name__ == "__main__":
    main()
