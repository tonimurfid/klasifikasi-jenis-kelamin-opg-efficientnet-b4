"""Build a PARTIAL, formula-driven workbook for the synthetic Bab IV example.

Only the stem forward and classification-head forward/backward are computed in
cells. The intervening MBConv/final-convolution feature map and the stem-kernel
gradient are explicitly imported from verify_manualisasi_efficientnet.py.
"""

import json
import math
from pathlib import Path

import openpyxl
import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell

from verify_manualisasi_efficientnet import run, verify


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (ROOT / "docs/project/assets/manualisasi_mbconv_20260928"
          / "manualisasi_efficientnet_b4_contoh.xlsx")


def close(actual, expected, label, atol=2e-12):
    if not math.isclose(actual, expected, rel_tol=2e-11, abs_tol=atol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def main():
    reference = run()
    verification = verify(reference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # This independent calculation supplies formula caches; the spreadsheet
    # itself contains cell-reference formulas and recalculates when edited.
    x = [[[float((4 * r + s + 1) / 10) for s in range(4)]
          for r in range(4)] for _ in range(3)]
    kernel = [[[1 / 30 for _ in range(3)] for _ in range(3)]
              for _ in range(3)]
    raw = []
    for r in range(2):
        row = []
        for s in range(2):
            row.append(sum(kernel[c][i][j] * x[c][2*r+i-1][2*s+j-1]
                           for c in range(3) for i in range(3)
                           for j in range(3)
                           if 0 <= 2*r+i-1 < 4 and 0 <= 2*s+j-1 < 4))
        raw.append(row)
    flat_raw = [v for row in raw for v in row]
    mean = sum(flat_raw) / 4
    variance = sum((v-mean)**2 for v in flat_raw) / 4
    norm = [(v-mean)/math.sqrt(variance+1e-5) for v in flat_raw]
    stem = [v/(1+math.exp(-v)) for v in norm]
    for j in range(4):
        close(flat_raw[j], reference['trace']['stem_raw'][0][j//2][j%2], 'stem raw')
        close(norm[j], reference['trace']['stem_bn'][0][j//2][j%2], 'stem BN')
        close(stem[j], reference['trace']['B'][0][j//2][j%2], 'stem SiLU')

    features = reference['trace']['A']  # Intentionally imported boundary.
    h = [sum(v for row in plane for v in row)/4 for plane in features]
    mask = [1, 0]
    keep = .6
    dropped = [h[c]*mask[c]/keep for c in range(2)]
    weights = [.8, -.5]
    bias = .1
    z = sum(dropped[c]*weights[c] for c in range(2)) + bias
    p = 1/(1+math.exp(-z))
    y = 1
    loss = max(z, 0)-y*z+math.log1p(math.exp(-abs(z)))
    dz = p-y
    dw = [dz*d for d in dropped]
    ddrop = [dz*w for w in weights]
    dh = [ddrop[c]*mask[c]/keep for c in range(2)]
    for label, actual, expected in (
        ('h1', h[0], reference['trace']['h'][0]),
        ('h2', h[1], reference['trace']['h'][1]),
        ('z', z, reference['trace']['z']),
        ('p', p, reference['trace']['p']),
        ('loss', loss, reference['trace']['loss']),
        ('dw1', dw[0], reference['parameter_grads']['head.0']),
        ('dw2', dw[1], reference['parameter_grads']['head.1']),
        ('db', dz, reference['parameter_grads']['head.bias']),
        ('dh1', dh[0], reference['trace_grads']['h'][0]),
        ('dh2', dh[1], reference['trace_grads']['h'][1]),
    ):
        close(actual, expected, label)

    book = xlsxwriter.Workbook(str(OUTPUT))
    book.set_calc_mode('auto')
    title = book.add_format({'bold': True, 'font_size': 16, 'bg_color': '#17365D',
                             'font_color': 'white'})
    header = book.add_format({'bold': True, 'bg_color': '#D9EAF7', 'border': 1})
    number = book.add_format({'num_format': '0.000000000000', 'border': 1})
    input_fmt = book.add_format({'num_format': '0.000000000000', 'border': 1,
                                 'bg_color': '#FFF2CC'})
    note = book.add_format({'text_wrap': True, 'valign': 'top'})
    formula_count = 0

    def formula(ws, cell, expression, value, fmt=number):
        nonlocal formula_count
        ws.write_formula(cell, expression, fmt, value)
        formula_count += 1

    def sheet(name, width=19):
        ws = book.add_worksheet(name)
        ws.freeze_panes(4, 1)
        ws.set_column('A:A', 25)
        ws.set_column('B:N', width)
        ws.write('A1', name, title)
        return ws

    guide = sheet('Panduan')
    guide.set_column('A:A', 27)
    guide.set_column('B:B', 93)
    rows = [
        ('STATUS', 'PARSIAL — bukan manualisasi forward/backward MBConv penuh.'),
        ('Sumber', 'Contoh sintetis Bab IV: §4.2 draf lama, disiapkan untuk §4.9 draf baru; pembanding numerik scripts/verify_manualisasi_efficientnet.py.'),
        ('Rumus aktif', 'Forward stem: konvolusi stride 2/pad 1, BN training, SiLU; kepala: pooling, dropout, logit, BCE; backward kepala; Adam langkah pertama.'),
        ('Batas 1', 'Fitur_Head berisi A (2×2×2) yang DIIMPOR dari verifier. Tidak ada rumus ekspansi, depthwise, SE, proyeksi, residual, stochastic depth, atau konvolusi akhir di workbook.'),
        ('Batas 2', 'Grad_Rujukan memuat gradien kernel pusat stem yang DIIMPOR dari verifier. Tidak ada backward dari kepala melalui MBConv, BN/SiLU akhir, atau BN/SiLU stem.'),
        ('Batas 3', 'Adam baris bobot kepala memakai gradien rumus workbook; baris kernel stem memakai gradien impor. Statistik BN evaluasi, Grad-CAM, metrik, dan jaringan B4 penuh tidak dimanualisasi.'),
        ('Perubahan input', 'Input stem dapat diubah dan stem menghitung ulang. Perubahan itu TIDAK merambat ke Fitur_Head; nilai crosscheck hanya valid untuk input default.'),
        ('Warna', 'Kuning = masukan/nilai impor; biru = judul/label; sel keluaran berisi rumus Excel.'),
        ('Crosscheck', 'Selisih dibanding jejak default verifier. Buka di Excel/LibreOffice untuk menghitung ulang setelah mengedit input.'),
    ]
    for row, (key, value) in enumerate(rows, 3):
        guide.write(row, 0, key, header)
        guide.write(row, 1, value, note)
        guide.set_row(row, 48 if row in (6, 7, 8) else 31)

    inp = sheet('Input_Stem')
    inp.write_row('A4', ['Nama', 'Nilai', 'Keterangan'], header)
    input_cell = {}
    current_row = 4  # zero-based; first value appears at Excel row 5.

    def add_input(name, value, description):
        nonlocal current_row
        cell = xl_rowcol_to_cell(current_row, 1, row_abs=True, col_abs=True)
        inp.write(current_row, 0, name)
        inp.write_number(current_row, 1, value, input_fmt)
        inp.write(current_row, 2, description)
        input_cell[name] = f'Input_Stem!{cell}'
        current_row += 1

    for c in range(3):
        for r in range(4):
            for s in range(4):
                add_input(f'input.{c}.{r}.{s}', x[c][r][s], 'tensor sintetis')
    for c in range(3):
        for i in range(3):
            for j in range(3):
                add_input(f'stem.{c}.{i}.{j}', kernel[c][i][j], 'kernel 3×3')
    for name, value, desc in (
        ('bn_stem.gamma.0', 1., 'BN training'),
        ('bn_stem.beta.0', 0., 'BN training'),
        ('bn_epsilon', 1e-5, 'varians populasi + epsilon'),
        ('dropout_keep', keep, 'inverted dropout'),
        ('dropout_mask.0', 1., 'mask tetap'),
        ('dropout_mask.1', 0., 'mask tetap'),
        ('head.0', weights[0], 'bobot kepala'),
        ('head.1', weights[1], 'bobot kepala'),
        ('head.bias', bias, 'bias kepala'),
        ('label', y, '1 = laki-laki'),
        ('adam_lr', 1e-4, 'learning rate'),
        ('adam_beta1', .9, 'momen pertama'),
        ('adam_beta2', .999, 'momen kedua'),
        ('adam_epsilon', 1e-8, 'penyebut'),
    ):
        add_input(name, value, desc)
    inp.set_column('C:C', 30)

    stem_ws = sheet('Stem')
    stem_ws.write_row('A4', ['Lokasi', 'Konvolusi', 'BN affine', 'SiLU'], header)
    for r in range(2):
        for s in range(2):
            j = 2*r+s
            excel_row = 5+j
            stem_ws.write(f'A{excel_row}', f'({r+1},{s+1})')
            terms = []
            for c in range(3):
                for i in range(3):
                    for k in range(3):
                        ri, sj = 2*r+i-1, 2*s+k-1
                        if 0 <= ri < 4 and 0 <= sj < 4:
                            terms.append(f'{input_cell[f"stem.{c}.{i}.{k}"]}*'
                                         f'{input_cell[f"input.{c}.{ri}.{sj}"]}')
            formula(stem_ws, f'B{excel_row}', '=' + '+'.join(terms), flat_raw[j])
            formula(stem_ws, f'C{excel_row}',
                    f'=$B$13*(B{excel_row}-$B$10)/SQRT($B$11+$B$12)+$B$14', norm[j])
            formula(stem_ws, f'D{excel_row}',
                    f'=C{excel_row}/(1+EXP(-C{excel_row}))', stem[j])
    stem_ws.write('A10', 'Rerata BN')
    formula(stem_ws, 'B10', '=AVERAGE(B5:B8)', mean)
    stem_ws.write('A11', 'Varians populasi')
    formula(stem_ws, 'B11', '=SUM((B5-$B$10)^2,(B6-$B$10)^2,(B7-$B$10)^2,(B8-$B$10)^2)/4', variance)
    for cell, label, name, value in (
        ('B12', 'epsilon', 'bn_epsilon', 1e-5),
        ('B13', 'gamma', 'bn_stem.gamma.0', 1.),
        ('B14', 'beta', 'bn_stem.beta.0', 0.),
    ):
        stem_ws.write(f'A{cell[1:]}', label)
        formula(stem_ws, cell, f'={input_cell[name]}', value)
    stem_ws.write('A17', 'Padding di luar 4×4 = 0; kernel tidak dibalik.', note)

    feature_ws = sheet('Fitur_Head')
    feature_ws.write_row('A4', ['Lokasi', 'A kanal 1 (impor)', 'A kanal 2 (impor)'], header)
    for j in range(4):
        feature_ws.write(4+j, 0, f'({j//2+1},{j%2+1})')
        for c in range(2):
            feature_ws.write_number(4+j, c+1, features[c][j//2][j%2], input_fmt)
    feature_ws.write('A10', 'BATAS: fitur dari verifier, bukan hasil rumus Stem.', note)

    fw = sheet('Head_Forward')
    fw.write_row('A4', ['Kanal', 'Pooling h', 'Mask', 'Keep', 'Dropout h~',
                        'Bobot', 'Kontribusi'], header)
    for c in range(2):
        rr = 5+c
        fw.write(f'A{rr}', c+1)
        source_col = 'B' if c == 0 else 'C'
        formula(fw, f'B{rr}', f'=AVERAGE(Fitur_Head!{source_col}5:{source_col}8)', h[c])
        formula(fw, f'C{rr}', f'={input_cell[f"dropout_mask.{c}"]}', mask[c])
        formula(fw, f'D{rr}', f'={input_cell["dropout_keep"]}', keep)
        formula(fw, f'E{rr}', f'=B{rr}*C{rr}/D{rr}', dropped[c])
        formula(fw, f'F{rr}', f'={input_cell[f"head.{c}"]}', weights[c])
        formula(fw, f'G{rr}', f'=E{rr}*F{rr}', dropped[c]*weights[c])
    local_z = sum(h[c]*weights[c] for c in range(2))+bias
    for rr, label in ((10, 'Logit train z'), (11, 'Probabilitas p'),
                      (12, 'Label y'), (13, 'BCE logit stabil'),
                      (14, 'Logit kepala inferensi lokal')):
        fw.write(f'A{rr}', label)
    formula(fw, 'B10', f'=SUM(G5:G6)+{input_cell["head.bias"]}', z)
    formula(fw, 'B11', '=1/(1+EXP(-B10))', p)
    formula(fw, 'B12', f'={input_cell["label"]}', y)
    formula(fw, 'B13', '=MAX(B10,0)-B12*B10+LN(1+EXP(-ABS(B10)))', loss)
    formula(fw, 'B14', f'=SUMPRODUCT(B5:B6,F5:F6)+{input_cell["head.bias"]}', local_z)
    fw.write('A16', 'Inferensi lokal memakai A impor yang sama; bukan evaluasi seluruh jaringan.', note)

    bw = sheet('Head_Backward')
    bw.write_row('A4', ['Kanal', 'h~', 'Bobot', 'Mask', 'dL/dw',
                        'dL/dh~', 'dL/dh', 'dL/dA tiap piksel'], header)
    for c in range(2):
        rr = 5+c
        bw.write(f'A{rr}', c+1)
        formula(bw, f'B{rr}', f'=Head_Forward!E{rr}', dropped[c])
        formula(bw, f'C{rr}', f'=Head_Forward!F{rr}', weights[c])
        formula(bw, f'D{rr}', f'=Head_Forward!C{rr}', mask[c])
        formula(bw, f'E{rr}', f'=$B$10*B{rr}', dw[c])
        formula(bw, f'F{rr}', f'=$B$10*C{rr}', ddrop[c])
        formula(bw, f'G{rr}', f'=F{rr}*D{rr}/Head_Forward!D{rr}', dh[c])
        formula(bw, f'H{rr}', f'=G{rr}/4', dh[c]/4)
    bw.write('A10', 'dL/dz = p-y')
    formula(bw, 'B10', '=Head_Forward!B11-Head_Forward!B12', dz)
    bw.write('A11', 'dL/dbias')
    formula(bw, 'B11', '=B10', dz)
    bw.write('A13', 'Berhenti pada A; tidak ada backward MBConv dalam workbook.', note)

    imported = sheet('Grad_Rujukan')
    imported.write_row('A4', ['Parameter', 'Gradien impor', 'Sumber'], header)
    stem_grad = reference['parameter_grads']['stem.0.1.1']
    imported.write('A5', 'stem.0.1.1')
    imported.write_number('B5', stem_grad, input_fmt)
    imported.write('C5', 'verify_manualisasi_efficientnet.py: parameter_grads')
    imported.set_column('C:C', 56)

    adam = sheet('Adam')
    adam.write_row('A4', ['Parameter', 'theta0', 'g1', 'm0', 'v0', 'beta1',
                          'beta2', 'eta', 'epsilon', 'm1', 'v1',
                          'm_hat', 'v_hat', 'theta1'], header)
    adam.set_column('B:N', 18)
    for rr, label, theta_source, grad_source, theta0, grad in (
        (5, 'head.0 (terhubung)', input_cell['head.0'], 'Head_Backward!E5',
         weights[0], dw[0]),
        (6, 'stem.0.1.1 (grad impor)', input_cell['stem.0.1.1'],
         'Grad_Rujukan!B5', 1/30, stem_grad),
    ):
        adam.write(f'A{rr}', label)
        for col, expr, val in (
            ('B', f'={theta_source}', theta0), ('C', f'={grad_source}', grad),
            ('D', '=0', 0.), ('E', '=0', 0.),
            ('F', f'={input_cell["adam_beta1"]}', .9),
            ('G', f'={input_cell["adam_beta2"]}', .999),
            ('H', f'={input_cell["adam_lr"]}', 1e-4),
            ('I', f'={input_cell["adam_epsilon"]}', 1e-8),
            ('J', f'=F{rr}*D{rr}+(1-F{rr})*C{rr}', .1*grad),
            ('K', f'=G{rr}*E{rr}+(1-G{rr})*C{rr}^2', .001*grad**2),
            ('L', f'=J{rr}/(1-F{rr}^1)', grad),
            ('M', f'=K{rr}/(1-G{rr}^1)', grad**2),
            ('N', f'=B{rr}-H{rr}*L{rr}/(SQRT(M{rr})+I{rr})',
             theta0-1e-4*grad/(abs(grad)+1e-8)),
        ):
            formula(adam, f'{col}{rr}', expr, val)
    close(1/30-1e-4*stem_grad/(abs(stem_grad)+1e-8),
          reference['adam_stem_center'], 'Adam kernel pusat')
    adam.write('A9', 't = 1; m0 = v0 = 0; tanpa weight decay.', note)

    check = sheet('Crosscheck')
    check.write_row('A4', ['Besaran', 'Rumus workbook', 'Rujukan verifier',
                           '|selisih|', 'Status'], header)
    cases = []
    for j in range(4):
        rr = j+5
        cases.extend([
            (f'stem raw {j+1}', f'Stem!B{rr}', flat_raw[j], reference['trace']['stem_raw'][0][j//2][j%2]),
            (f'stem BN {j+1}', f'Stem!C{rr}', norm[j], reference['trace']['stem_bn'][0][j//2][j%2]),
            (f'stem SiLU {j+1}', f'Stem!D{rr}', stem[j], reference['trace']['B'][0][j//2][j%2]),
        ])
    cases.extend([
        ('mean stem', 'Stem!B10', mean, reference['bn_stats']['bn_stem'][0]['mean']),
        ('variance stem', 'Stem!B11', variance, reference['bn_stats']['bn_stem'][0]['variance']),
        ('h1', 'Head_Forward!B5', h[0], reference['trace']['h'][0]),
        ('h2', 'Head_Forward!B6', h[1], reference['trace']['h'][1]),
        ('h~1', 'Head_Forward!E5', dropped[0], reference['trace']['h_drop'][0]),
        ('h~2', 'Head_Forward!E6', dropped[1], reference['trace']['h_drop'][1]),
        ('z', 'Head_Forward!B10', z, reference['trace']['z']),
        ('p', 'Head_Forward!B11', p, reference['trace']['p']),
        ('BCE', 'Head_Forward!B13', loss, reference['trace']['loss']),
        ('dL/dz', 'Head_Backward!B10', dz, reference['trace_grads']['z']),
        ('dL/dw1', 'Head_Backward!E5', dw[0], reference['parameter_grads']['head.0']),
        ('dL/dw2', 'Head_Backward!E6', dw[1], reference['parameter_grads']['head.1']),
        ('dL/db', 'Head_Backward!B11', dz, reference['parameter_grads']['head.bias']),
        ('dL/dh1', 'Head_Backward!G5', dh[0], reference['trace_grads']['h'][0]),
        ('dL/dh2', 'Head_Backward!G6', dh[1], reference['trace_grads']['h'][1]),
        ('Adam stem', 'Adam!N6', 1/30-1e-4*stem_grad/(abs(stem_grad)+1e-8),
         reference['adam_stem_center']),
    ])
    max_delta = 0.
    for idx, (label, source, actual, expected) in enumerate(cases, 5):
        close(actual, expected, label)
        delta = abs(actual-expected)
        max_delta = max(max_delta, delta)
        check.write(f'A{idx}', label)
        formula(check, f'B{idx}', f'={source}', actual)
        check.write_number(f'C{idx}', expected, input_fmt)
        formula(check, f'D{idx}', f'=ABS(B{idx}-C{idx})', delta)
        formula(check, f'E{idx}', f'=IF(D{idx}<1E-10,"OK","CEK")', 'OK', header)
    check.write('A39', 'Rujukan adalah konstanta snapshot; status default saja.', note)
    book.close()

    # Inspect the saved OOXML: actual formulas and cached values must survive.
    formulas_book = openpyxl.load_workbook(OUTPUT, data_only=False, read_only=True)
    values_book = openpyxl.load_workbook(OUTPUT, data_only=True, read_only=True)
    counted = sum(cell.data_type == 'f' for ws in formulas_book
                  for row in ws for cell in row)
    assert counted == formula_count, (counted, formula_count)
    assert counted >= 100, counted
    for idx in range(5, 5+len(cases)):
        assert values_book['Crosscheck'][f'E{idx}'].value == 'OK'
        assert values_book['Crosscheck'][f'D{idx}'].value < 1e-10
    assert formulas_book['Stem']['B5'].value.startswith('=')
    assert formulas_book['Head_Forward']['B13'].value.startswith('=')
    assert formulas_book['Head_Backward']['E5'].value.startswith('=')
    assert formulas_book['Adam']['N5'].value.startswith('=')
    print(json.dumps({'workbook': str(OUTPUT), 'sheets': formulas_book.sheetnames,
                      'formula_count': counted, 'crosschecks': len(cases),
                      'max_crosscheck_delta': max_delta,
                      'verifier': verification, 'status': 'PARSIAL'},
                     indent=2))


if __name__ == '__main__':
    main()
