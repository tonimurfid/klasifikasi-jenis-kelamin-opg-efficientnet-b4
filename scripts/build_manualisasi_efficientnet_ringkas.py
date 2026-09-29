"""Build a short, formula-linked teaching example for EfficientNet-B4 operations.

One 5x5 synthetic input and ONE illustrative MBConv only. Backward stops at
the classifier/GAP; the older detailed workbook covers the full tiny graph.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import openpyxl
import xlsxwriter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = (ROOT / "docs/project/assets/manualisasi_mbconv_ringkas_20260929"
           / "manualisasi_efficientnet_contoh_ringkas_5x5.xlsx")


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def conv_same(a, kernel):
    radius = len(kernel) // 2
    n = len(a)
    return [[sum(kernel[i][j] * a[r+i-radius][c+j-radius]
                 for i in range(len(kernel)) for j in range(len(kernel))
                 if 0 <= r+i-radius < n and 0 <= c+j-radius < n)
             for c in range(n)] for r in range(n)]


def bn_silu(a):
    flat = [x for row in a for x in row]
    mean = sum(flat) / len(flat)
    var = sum((x - mean)**2 for x in flat) / len(flat)
    result = [[silu((x-mean)/math.sqrt(var+1e-5)) for x in row] for row in a]
    return mean, var, result


def build(destination: Path) -> dict:
    x = [[(5*r+c+1)/10 for c in range(5)] for r in range(5)]
    stem_k = [[0,.05,0],[.05,.2,.05],[0,.05,0]]
    dw0_k = [[0,.01,.02,.01,0],[.01,.02,.05,.02,.01],
             [.02,.05,.4,.05,.02],[.01,.02,.05,.02,.01],[0,.01,.02,.01,0]]
    dw1_k = [[0,-.01,0,.01,0],[.01,.03,.04,.02,0],
             [0,.05,.35,.06,.01],[-.01,.02,.04,.03,.01],[0,0,.01,.01,0]]
    parameters = [
        ("expand_1",.8),("expand_2",1.2),("SE_reduksi_1",.4),
        ("SE_reduksi_2",-.2),("SE_bias_reduksi",.1),
        ("SE_ekspansi_1",.5),("SE_ekspansi_2",-.3),
        ("SE_bias_1",.05),("SE_bias_2",-.05),
        ("proyeksi_1",.7),("proyeksi_2",-.4),
        ("peluang_stochastic_depth",.8),("akhir_1",.9),
        ("akhir_2",-.6),("peluang_dropout",.6),
        ("head_1",.8),("head_2",-.5),("bias_head",.1),
        ("label_contoh",1)]
    param_value = dict(parameters)
    param_row = {name: row for row,(name,_) in enumerate(parameters,5)}
    P = lambda name: f"Input_5x5!$O${param_row[name]}"

    stem_raw = conv_same(x,stem_k)
    mu_stem,var_stem,b = bn_silu(stem_raw)
    exp_raw = [[[w*a for a in row] for row in b]
               for w in (param_value["expand_1"],param_value["expand_2"])]
    exp_stats = [bn_silu(a) for a in exp_raw]
    e = [item[2] for item in exp_stats]
    dw_raw = [conv_same(e[0],dw0_k),conv_same(e[1],dw1_k)]
    dw_stats = [bn_silu(a) for a in dw_raw]
    d = [item[2] for item in dw_stats]
    squeeze = [sum(sum(row) for row in plane)/25 for plane in d]
    red = .4*squeeze[0]-.2*squeeze[1]+.1
    red_act = silu(red)
    gates = [sigmoid(.5*red_act+.05),sigmoid(-.3*red_act-.05)]
    t = [[[a*gates[k] for a in row] for row in d[k]] for k in range(2)]
    proj_raw = [[.7*t[0][r][c]-.4*t[1][r][c] for c in range(5)] for r in range(5)]
    mu_proj,var_proj,q = bn_silu(proj_raw)
    # Projection BN in an actual MBConv is linear: remove SiLU at this step.
    q = [[(value-mu_proj)/math.sqrt(var_proj+1e-5) for value in row]
         for row in proj_raw]
    residual = [[b[r][c]+q[r][c]/.8 for c in range(5)] for r in range(5)]
    final_raw = [[[w*a for a in row] for row in residual] for w in (.9,-.6)]
    final_stats = [bn_silu(a) for a in final_raw]
    features = [item[2] for item in final_stats]
    h = [sum(sum(row) for row in plane)/25 for plane in features]
    h_drop = [h[0]/.6,0.]
    z=.8*h_drop[0]-.5*h_drop[1]+.1
    prob=sigmoid(z)
    loss=-math.log(prob)
    local_z=.8*h[0]-.5*h[1]+.1
    local_p=sigmoid(local_z)
    delta=prob-1
    grads={"delta":delta,"head1":delta*h_drop[0],"head2":0.,"bias":delta,
           "h1":delta*.8/.6,"h2":0.,"A1":delta*.8/.6/25,"A2":0.}
    adam_new=.8-1e-4*grads["head1"]/(abs(grads["head1"])+1e-8)
    cam_raw=[[.8/25*features[0][r][c]-.5/25*features[1][r][c]
              for c in range(5)] for r in range(5)]
    cam_pos=[[max(0,v) for v in row] for row in cam_raw]
    cam_max=max(max(row) for row in cam_pos)

    wb=xlsxwriter.Workbook(str(destination))
    wb.set_calc_mode("auto")
    title_format=wb.add_format({"bold":True,"font_size":15,"font_color":"white","bg_color":"#17365D"})
    label=wb.add_format({"bold":True,"bg_color":"#D9EAF7","border":1,"text_wrap":True})
    number=wb.add_format({"num_format":"0.000000","border":1,"bg_color":"#EAF3F8"})
    input_format=wb.add_format({"num_format":"0.000000","border":1,"bg_color":"#FFF2CC"})
    note=wb.add_format({"text_wrap":True,"valign":"top"})
    formula_count=0
    formula_lookup={}

    def sheet(name, width=14):
        ws=wb.add_worksheet(name)
        ws.write("A1",name,title_format)
        ws.freeze_panes(4,1)
        ws.set_column("A:A",18)
        ws.set_column("B:P",width)
        return ws

    def f(ws,coord,expression,value):
        nonlocal formula_count
        ws.write_formula(coord,expression,number,value)
        formula_count+=1
        formula_lookup[(ws.name,coord)]=expression

    def matrix(ws,top,values,make_formula,caption):
        ws.write(top-2,1,caption,label)
        for r,row in enumerate(values):
            for c,value in enumerate(row):
                f(ws,xlsxwriter.utility.xl_rowcol_to_cell(top-1+r,1+c),
                  make_formula(r,c),value)

    guide=sheet("Mulai_Di_Sini",28)
    guide.set_column("B:B",89)
    guide.write_row("A4",["Urutan","Yang perlu dilihat"],label)
    entries=[
        ("TUJUAN","Contoh singkat untuk memahami jenis layer EfficientNet-B4; BUKAN semua blok/model penuh. Input 5×5 sintetis, satu MBConv ilustratif."),
        ("01 Input_5x5","Sel kuning: matriks input 5×5, kernel stem 3×3, dua kernel depthwise 5×5, dan parameter contoh."),
        ("02 Stem_3x3","Konvolusi 3×3 → normalisasi batch (rerata/varians 25 nilai) → SiLU."),
        ("03 MBConv_5x5","Ekspansi 1×1 → BN/SiLU → depthwise 5×5 → BN/SiLU → SE → proyeksi BN linear → residual."),
        ("04 Head_Loss","Konvolusi akhir 1×1 → BN/SiLU → rerata global → dropout tetap → logit → sigmoid → BCE."),
        ("05 Balik_Adam","Turunan BCE, bobot kepala, GAP, serta satu langkah Adam. Ini bagian backward REPRESENTATIF, bukan seluruh blok."),
        ("06 Rumus_Step","Baca dahulu: nama layer, rumus matematika, hasil contoh, penjelasan, tautan sel rincian, dan rumus Excel yang benar-benar digunakan."),
        ("07 Check","Pemeriksaan nilai contoh terhadap hitungan numerik independen."),
        ("CARA MEMBACA","Nilai biru muda = hasil formula; kuning = data/bobot yang boleh dicoba ubah. Setelah mengubah input, hitung ulang di Excel/LibreOffice."),
        ("BATAS PENTING","Contoh kepala inferensi lokal dan Grad-CAM memakai fitur dari forward mode training; bukan evaluasi ulang BN dalam mode inferensi."),
        ("SUMBER DATA","Tidak ada radiograf pasien, bobot pralatih, atau skor eksperimen di workbook ini."),
    ]
    for row,(key,value) in enumerate(entries,5):
        guide.write(f"A{row}",key,label)
        guide.write(f"B{row}",value,note)
        guide.set_row(row-1,48)

    # Put the readable layer-by-layer explanation immediately after the guide.
    steps=sheet("Rumus_Step",29)

    inp=sheet("Input_5x5")
    inp.write("B3","Input sintetis 5×5",label)
    for r in range(5):
        for c in range(5):
            inp.write_number(r+4,c+1,x[r][c],input_format)
    inp.write("B11","Kernel stem 3×3",label)
    for r in range(3):
        for c in range(3):
            inp.write_number(r+12,c+1,stem_k[r][c],input_format)
    for top,caption,kernel in ((5,"Kernel depthwise kanal 1 (5×5)",dw0_k),
                               (13,"Kernel depthwise kanal 2 (5×5)",dw1_k)):
        inp.write(top-2,7,caption,label)
        for r in range(5):
            for c in range(5):
                inp.write_number(top-1+r,7+c,kernel[r][c],input_format)
    inp.write_row("N4",["Parameter","Nilai"],label)
    inp.set_column("N:N",28)
    for row,(name,value) in enumerate(parameters,5):
        inp.write(f"N{row}",name)
        inp.write_number(f"O{row}",value,input_format)
    inp.write("B18","BN memakai γ=1, β=0, ε=0,00001; varians populasi 25 lokasi.",note)

    stem=sheet("Stem_3x3")
    stem.write("J3","Input dengan padding nol 1 piksel",label)
    pad_stem=[[x[r-1][c-1] if 1<=r<=5 and 1<=c<=5 else 0.
               for c in range(7)] for r in range(7)]
    for r in range(7):
        for c in range(7):
            coord=xlsxwriter.utility.xl_rowcol_to_cell(4+r,9+c)
            if 1<=r<=5 and 1<=c<=5:
                f(stem,coord,f"=Input_5x5!{xlsxwriter.utility.xl_rowcol_to_cell(3+r, c)}",pad_stem[r][c])
            else:
                stem.write_number(coord,0,input_format)
    matrix(stem,5,stem_raw,lambda r,c:
           f"=SUMPRODUCT(J{5+r}:L{7+r},Input_5x5!$B$13:$D$15)".replace(
               f"J{5+r}:L{7+r}",f"{xlsxwriter.utility.xl_rowcol_to_cell(4+r,9+c)}:{xlsxwriter.utility.xl_rowcol_to_cell(6+r,11+c)}"),
           "Stem: konvolusi 3×3 (stride 1, padding 1)")
    stem.write("H13","Rerata",label); f(stem,"I13","=AVERAGE(B5:F9)",mu_stem)
    stem.write("H14","Varians populasi",label); f(stem,"I14","=VAR.P(B5:F9)",var_stem)
    matrix(stem,17,[[ (v-mu_stem)/math.sqrt(var_stem+1e-5) for v in row]
                   for row in stem_raw],
           lambda r,c: f"=(Stem_3x3!{xlsxwriter.utility.xl_rowcol_to_cell(4+r,1+c)}-$I$13)/SQRT($I$14+1E-5)",
           "Stem: normalisasi batch")
    matrix(stem,25,b,lambda r,c:
           f"={xlsxwriter.utility.xl_rowcol_to_cell(16+r,1+c)}/(1+EXP(-{xlsxwriter.utility.xl_rowcol_to_cell(16+r,1+c)}))",
           "Stem: aktivasi SiLU")

    mb=sheet("MBConv_5x5")
    matrix(mb,5,exp_raw[0],lambda r,c:
           f"=Stem_3x3!{xlsxwriter.utility.xl_rowcol_to_cell(24+r,1+c)}*{P('expand_1')}",
           "Ekspansi 1×1: kanal 1 sebelum BN")
    matrix(mb,12,exp_raw[1],lambda r,c:
           f"=Stem_3x3!{xlsxwriter.utility.xl_rowcol_to_cell(24+r,1+c)}*{P('expand_2')}",
           "Ekspansi 1×1: kanal 2 sebelum BN")
    for row,raw,stats in ((5,exp_raw[0],exp_stats[0]),(12,exp_raw[1],exp_stats[1])):
        mb.write(f"I{row}","μ ekspansi",label); f(mb,f"J{row}",f"=AVERAGE(B{row}:F{row+4})",stats[0])
        mb.write(f"I{row+1}","v ekspansi",label); f(mb,f"J{row+1}",f"=VAR.P(B{row}:F{row+4})",stats[1])
    for top,raw_top,stats_row,k,caption in ((20,5,5,0,"Ekspansi kanal 1: BN → SiLU"),
                                            (27,12,12,1,"Ekspansi kanal 2: BN → SiLU")):
        matrix(mb,top,e[k],lambda r,c,raw_top=raw_top,stats_row=stats_row:
               f"=(({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${stats_row})/SQRT($J${stats_row+1}+1E-5))/(1+EXP(-({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${stats_row})/SQRT($J${stats_row+1}+1E-5)))",
               caption)
    for top,values,source_top,caption in ((35,e[0],20,"Padding 2: ekspansi kanal 1"),
                                          (50,e[1],27,"Padding 2: ekspansi kanal 2")):
        mb.write(top-2,7,caption,label)
        for r in range(9):
            for c in range(9):
                address=xlsxwriter.utility.xl_rowcol_to_cell(top-1+r,7+c)
                if 2<=r<=6 and 2<=c<=6:
                    v=values[r-2][c-2]
                    src=xlsxwriter.utility.xl_rowcol_to_cell(source_top-1+r-2,1+c-2)
                    f(mb,address,f"={src}",v)
                else:
                    mb.write_number(address,0,input_format)
    for top,pad_top,kernel_range,values,caption in (
        (65,35,"Input_5x5!$H$5:$L$9",dw_raw[0],"Depthwise 5×5: kanal 1"),
        (72,50,"Input_5x5!$H$13:$L$17",dw_raw[1],"Depthwise 5×5: kanal 2")):
        matrix(mb,top,values,lambda r,c,pad_top=pad_top,kernel_range=kernel_range:
               f"=SUMPRODUCT({xlsxwriter.utility.xl_rowcol_to_cell(pad_top-1+r,7+c)}:{xlsxwriter.utility.xl_rowcol_to_cell(pad_top+3+r,11+c)},{kernel_range})",
               caption)
    for row,stats in ((65,dw_stats[0]),(72,dw_stats[1])):
        mb.write(f"I{row}","μ depthwise",label); f(mb,f"J{row}",f"=AVERAGE(B{row}:F{row+4})",stats[0])
        mb.write(f"I{row+1}","v depthwise",label); f(mb,f"J{row+1}",f"=VAR.P(B{row}:F{row+4})",stats[1])
    for top,raw_top,k,caption in ((82,65,0,"Depthwise kanal 1: BN → SiLU"),
                                   (89,72,1,"Depthwise kanal 2: BN → SiLU")):
        matrix(mb,top,d[k],lambda r,c,raw_top=raw_top:
               f"=(({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${raw_top})/SQRT($J${raw_top+1}+1E-5))/(1+EXP(-({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${raw_top})/SQRT($J${raw_top+1}+1E-5)))",
               caption)
    for row,title,expr,value in (
        (82,"SE squeeze kanal 1","=AVERAGE(B82:F86)",squeeze[0]),
        (83,"SE squeeze kanal 2","=AVERAGE(B89:F93)",squeeze[1]),
        (84,"SE reduksi",f"=J82*{P('SE_reduksi_1')}+J83*{P('SE_reduksi_2')}+{P('SE_bias_reduksi')}",red),
        (85,"SE SiLU","=J84/(1+EXP(-J84))",red_act),
        (86,"SE gate kanal 1",f"=1/(1+EXP(-(J85*{P('SE_ekspansi_1')}+{P('SE_bias_1')})))",gates[0]),
        (87,"SE gate kanal 2",f"=1/(1+EXP(-(J85*{P('SE_ekspansi_2')}+{P('SE_bias_2')})))",gates[1])):
        mb.write(f"I{row}",title,label); f(mb,f"J{row}",expr,value)
    for top,source_top,k,gate,caption in ((99,82,0,86,"SE: hasil kanal 1"),
                                          (106,89,1,87,"SE: hasil kanal 2")):
        matrix(mb,top,t[k],lambda r,c,source_top=source_top,gate=gate:
               f"={xlsxwriter.utility.xl_rowcol_to_cell(source_top-1+r,1+c)}*$J${gate}",caption)
    matrix(mb,116,proj_raw,lambda r,c:
           f"={xlsxwriter.utility.xl_rowcol_to_cell(98+r,1+c)}*{P('proyeksi_1')}+{xlsxwriter.utility.xl_rowcol_to_cell(105+r,1+c)}*{P('proyeksi_2')}",
           "Proyeksi 1×1 (tanpa aktivasi)")
    mb.write("I116","μ proyeksi",label); f(mb,"J116","=AVERAGE(B116:F120)",mu_proj)
    mb.write("I117","v proyeksi",label); f(mb,"J117","=VAR.P(B116:F120)",var_proj)
    matrix(mb,124,q,lambda r,c:
           f"=({xlsxwriter.utility.xl_rowcol_to_cell(115+r,1+c)}-$J$116)/SQRT($J$117+1E-5)",
           "Proyeksi: BN linear, tanpa SiLU")
    matrix(mb,132,residual,lambda r,c:
           f"=Stem_3x3!{xlsxwriter.utility.xl_rowcol_to_cell(24+r,1+c)}+{xlsxwriter.utility.xl_rowcol_to_cell(123+r,1+c)}/{P('peluang_stochastic_depth')}",
           "Residual: identitas + cabang dipertahankan / 0,8")

    head=sheet("Head_Loss")
    for top,k,w,caption in ((5,0,"akhir_1","Konvolusi akhir 1×1: kanal 1"),
                             (12,1,"akhir_2","Konvolusi akhir 1×1: kanal 2")):
        matrix(head,top,final_raw[k],lambda r,c,w=w:
               f"=MBConv_5x5!{xlsxwriter.utility.xl_rowcol_to_cell(131+r,1+c)}*{P(w)}",caption)
        head.write(f"I{top}","μ akhir",label); f(head,f"J{top}",f"=AVERAGE(B{top}:F{top+4})",final_stats[k][0])
        head.write(f"I{top+1}","v akhir",label); f(head,f"J{top+1}",f"=VAR.P(B{top}:F{top+4})",final_stats[k][1])
    for top,raw_top,k,caption in ((20,5,0,"Peta fitur kanal 1: BN → SiLU"),
                                   (27,12,1,"Peta fitur kanal 2: BN → SiLU")):
        matrix(head,top,features[k],lambda r,c,raw_top=raw_top:
               f"=(({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${raw_top})/SQRT($J${raw_top+1}+1E-5))/(1+EXP(-({xlsxwriter.utility.xl_rowcol_to_cell(raw_top-1+r,1+c)}-$J${raw_top})/SQRT($J${raw_top+1}+1E-5)))",caption)
    head_rows=[
        (20,"GAP kanal 1","=AVERAGE(B20:F24)",h[0]),
        (21,"GAP kanal 2","=AVERAGE(B27:F31)",h[1]),
        (23,"Dropout tetap: [1,0]",f"=J20/{P('peluang_dropout')}",h_drop[0]),
        (24,"Dropout kanal 2", "=J21*0",h_drop[1]),
        (26,"Logit training",f"=J23*{P('head_1')}+J24*{P('head_2')}+{P('bias_head')}",z),
        (27,"Probabilitas kelas 1","=1/(1+EXP(-J26))",prob),
        (28,"BCE label 1","=-LN(J27)",loss),
        (30,"Logit kepala lokal",f"=J20*{P('head_1')}+J21*{P('head_2')}+{P('bias_head')}",local_z),
        (31,"Prob. kepala lokal","=1/(1+EXP(-J30))",local_p)]
    for row,title,expr,value in head_rows:
        head.write(f"I{row}",title,label); f(head,f"J{row}",expr,value)
    head.write("I36","α Grad-CAM kanal 1",label); f(head,"J36",f"={P('head_1')}/25",.8/25)
    head.write("I37","α Grad-CAM kanal 2",label); f(head,"J37",f"={P('head_2')}/25",-.5/25)
    matrix(head,36,cam_raw,lambda r,c:
           f"={xlsxwriter.utility.xl_rowcol_to_cell(19+r,1+c)}*$J$36+{xlsxwriter.utility.xl_rowcol_to_cell(26+r,1+c)}*$J$37",
           "Grad-CAM lokal: kombinasi sebelum ReLU")
    matrix(head,43,cam_pos,lambda r,c:
           f"=MAX(0,{xlsxwriter.utility.xl_rowcol_to_cell(35+r,1+c)})",
           "Grad-CAM: ReLU")
    head.write("I39","Maksimum peta",label); f(head,"J39","=MAX(B43:F47)",cam_max)
    matrix(head,50,[[v/cam_max if cam_max else 0 for v in row] for row in cam_pos],
           lambda r,c: f"=IF($J$39=0,0,{xlsxwriter.utility.xl_rowcol_to_cell(42+r,1+c)}/$J$39)",
           "Grad-CAM: normalisasi 0–1")

    back=sheet("Balik_Adam",19)
    back.write_row("A4",["Besaran","Nilai berformula","Penjelasan"],label)
    back_rows=[
        (5,"δz = p − y",f"=Head_Loss!J27-{P('label_contoh')}",grads["delta"],"Turunan BCE satu contoh"),
        (6,"dL/dw kepala 1","=B5*Head_Loss!J23",grads["head1"],"Fitur sesudah dropout"),
        (7,"dL/dw kepala 2","=B5*Head_Loss!J24",grads["head2"],"Nol karena mask dropout"),
        (8,"dL/db kepala","=B5",grads["bias"],"Bias ditambah langsung"),
        (9,"dL/dh kanal 1",f"=B5*{P('head_1')}/{P('peluang_dropout')}",grads["h1"],"Turun melalui mask=1 dan skala"),
        (10,"dL/dh kanal 2","=B5*0",grads["h2"],"Terhenti pada mask=0"),
        (11,"dL/dA1 tiap lokasi","=B9/25",grads["A1"],"GAP membagi ke 25 lokasi"),
        (12,"dL/dA2 tiap lokasi","=B10/25",grads["A2"],"Semua nol pada contoh ini"),
        (16,"θ0 bobot head 1",f"={P('head_1')}",.8,"Parameter sebelum pembaruan"),
        (17,"g1","=B6",grads["head1"],"Gradien dari rumus di atas"),
        (22,"m1","=(1-B18)*B17",.1*grads["head1"],"Momen pertama; m0=0"),
        (23,"v1","=(1-B19)*B17^2",.001*grads["head1"]**2,"Momen kedua; v0=0"),
        (24,"m1 terkoreksi","=B22/(1-B18)",grads["head1"],"Koreksi bias t=1"),
        (25,"v1 terkoreksi","=B23/(1-B19)",grads["head1"]**2,"Koreksi bias t=1"),
        (26,"θ1 Adam","=B16-B20*B24/(SQRT(B25)+B21)",adam_new,"Satu langkah, bukan pelatihan penuh")]
    for row,title,expr,value,explain in back_rows:
        back.write(f"A{row}",title,label); f(back,f"B{row}",expr,value); back.write(f"C{row}",explain,note)
    for row,title,value in ((18,"β1",.9),(19,"β2",.999),(20,"η",1e-4),(21,"ε",1e-8)):
        back.write(f"A{row}",title,label); back.write_number(f"B{row}",value,input_format)
    back.set_column("C:C",48)
    back.write("A29","Batas backward",label)
    back.write("B29","Gradien sampai peta fitur akhir dan bobot kepala; gradien semua parameter MBConv tidak diurai dalam versi ringkas.",note)
    back.set_row(28,48)

    steps.set_column("B:B",24); steps.set_column("C:C",61)
    steps.set_column("D:D",20); steps.set_column("E:E",78)
    steps.set_column("F:F",25); steps.set_column("G:G",92)
    steps.freeze_panes(4,2)
    steps.write_row("A4",["No.","Layer / operasi","Rumus inti","Contoh terhubung","Arti langkah","Klik sel rincian","Rumus Excel asli"],label)
    examples=[
        ("Input","x∈R^(1×5×5)","Input_5x5!B5",x[0][0],"Matriks sintetis satu kanal; hanya alat hitung, bukan citra pasien."),
        ("Stem conv 3×3","u_ij=Σ_ab k_ab x_(i+a,j+b)","Stem_3x3!D7",stem_raw[2][2],"Pusat: SUMPRODUCT jendela input 3×3 dan kernel; tepi memakai nol."),
        ("Stem BN","μ=AVG(u); v=AVG((u−μ)^2); û=(u−μ)/√(v+ε)","Stem_3x3!D19",(stem_raw[2][2]-mu_stem)/math.sqrt(var_stem+1e-5),"Statistik memakai semua 25 posisi; γ=1 dan β=0 pada contoh."),
        ("Stem SiLU","b=û/(1+exp(−û))","Stem_3x3!D27",b[2][2],"Aktivasi bukan ReLU biasa; nilai negatif masih bisa lolos."),
        ("Ekspansi 1×1","e1_raw=0,8b; e2_raw=1,2b","MBConv_5x5!D7",exp_raw[0][2][2],"Satu kanal dikembangkan menjadi dua; tiap posisi memakai skalar kanal."),
        ("Ekspansi BN/SiLU","e=SiLU(BN(e_raw))","MBConv_5x5!D22",e[0][2][2],"Normalisasi dan aktivasi per kanal ekspansi."),
        ("Depthwise conv 5×5","d_raw=SUMPRODUCT(window_5×5,kernel_5×5)","MBConv_5x5!D67",dw_raw[0][2][2],"Pada posisi tengah, 25 nilai hasil ekspansi dikali 25 bobot kernel kanal 1."),
        ("Depthwise BN/SiLU","d=SiLU(BN(d_raw))","MBConv_5x5!D84",d[0][2][2],"Konvolusi per kanal, lalu normalisasi dan aktivasi."),
        ("SE squeeze","s_c=AVG_25(d_c)","MBConv_5x5!J82",squeeze[0],"Satu rerata tiap kanal."),
        ("SE reduce + SiLU","r=SiLU(0,4s1−0,2s2+0,1)","MBConv_5x5!J85",red_act,"Jalur penentuan pentingnya kanal."),
        ("SE excite","g_c=sigmoid(w_c r+b_c)","MBConv_5x5!J86",gates[0],"Gate berada di antara 0 dan 1."),
        ("SE scale","t_cij=g_c d_cij","MBConv_5x5!D101",t[0][2][2],"Peta fitur dikalikan gate kanal."),
        ("Project 1×1","p=0,7t1−0,4t2","MBConv_5x5!D118",proj_raw[2][2],"Menggabungkan dua kanal menjadi satu."),
        ("Project BN","q=(p−μ)/√(v+ε)","MBConv_5x5!D126",q[2][2],"Linear: tidak ada SiLU setelah BN proyeksi."),
        ("Residual","R=b+q/0,8","MBConv_5x5!D134",residual[2][2],"Cabang stochastic depth dipertahankan; identitas tetap dijumlahkan."),
        ("Final 1×1 + BN/SiLU","A_c=SiLU(BN(w_c R))","Head_Loss!D22",features[0][2][2],"Dua peta fitur untuk kepala klasifikasi."),
        ("Global average pooling","h_c=AVG_25(A_c)","Head_Loss!J20",h[0],"Setiap kanal menjadi satu angka."),
        ("Dropout fixed mask","h'=(h1/0,6;0)","Head_Loss!J23",h_drop[0],"Mask [1,0] ditetapkan agar hitungan mudah diikuti."),
        ("Linear head","z=0,8h'1−0,5h'2+0,1","Head_Loss!J26",z,"Satu logit untuk kelas positif 1."),
        ("Sigmoid dan BCE","p=σ(z); L=−ln(p) untuk y=1","Head_Loss!J28",loss,"Loss satu contoh, bukan skor akurasi penelitian."),
        ("Backward head","δz=p−y; ∂L/∂w1=δz h'1","Balik_Adam!B6",grads["head1"],"Gradien sederhana; bukan semua layer MBConv."),
        ("Adam satu langkah","θ1=θ0−η m̂1/(√v̂1+ε)","Balik_Adam!B26",adam_new,"Memperbarui satu bobot kepala dari gradiennya."),
        ("Grad-CAM lokal","α_c=w_c/25; map=ReLU(Σ_c α_c A_c)","Head_Loss!D38",cam_raw[2][2],"Contoh pada peta fitur tetap; bukan penjelasan anatomi.")]
    for row,(name,equation,source,value,description) in enumerate(examples,5):
        steps.write_number(f"A{row}",row-4,label)
        steps.write(f"B{row}",name,label)
        steps.write_string(f"C{row}",equation,note)
        f(steps,f"D{row}",f"={source}",value)
        steps.write(f"E{row}",description,note)
        sheet_name,cell_address=source.split("!",1)
        steps.write_url(f"F{row}",f"internal:'{sheet_name}'!{cell_address}",string=source)
        steps.write_string(f"G{row}",formula_lookup.get((sheet_name,cell_address),"(nilai input, bukan rumus)"),note)
        steps.set_row(row-1,65)

    check=sheet("Check",31)
    check.write_row("A4",["Besaran","Rumus workbook","Referensi numerik","Selisih","Status"],label)
    checks=[("Stem pusat","Stem_3x3!D7",stem_raw[2][2]),
            ("Depthwise pusat","MBConv_5x5!D67",dw_raw[0][2][2]),
            ("Gate SE","MBConv_5x5!J86",gates[0]),
            ("Residual pusat","MBConv_5x5!D134",residual[2][2]),
            ("Logit","Head_Loss!J26",z),("BCE","Head_Loss!J28",loss),
            ("Gradien head","Balik_Adam!B6",grads["head1"]),
            ("Adam baru","Balik_Adam!B26",adam_new)]
    for row,(name,source,value) in enumerate(checks,5):
        check.write(f"A{row}",name)
        f(check,f"B{row}",f"={source}",value)
        check.write_number(f"C{row}",value,input_format)
        f(check,f"D{row}",f"=ABS(B{row}-C{row})",0.)
        f(check,f"E{row}",f'=IF(D{row}<1E-9,"OK","CEK")',"OK")
    for worksheet in wb.worksheets():
        for row_number, cells in worksheet.table.items():
            for column_number, cell in cells.items():
                if isinstance(cell.format, str):
                    raise AssertionError((worksheet.name,row_number,column_number,cell))
    wb.close()

    formulas=openpyxl.load_workbook(destination,read_only=True,data_only=False)
    count=sum(cell.data_type=="f" for ws in formulas for row in ws for cell in row)
    if count != formula_count:
        raise AssertionError((count,formula_count))
    if count > 800:
        raise AssertionError("Example should remain substantially shorter than full workbook")
    return {"path":str(destination),"formula_cells":count,"layer_steps":len(examples),
            "crosschecks":len(checks),"stem_center":stem_raw[2][2],
            "depthwise_center":dw_raw[0][2][2],"logit":z,"loss":loss,
            "head_gradient":grads["head1"],"adam_updated_head_weight":adam_new,
            "scope":"one 5x5 input / illustrative 5x5-depthwise MBConv; head-only backward"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=DEFAULT)
    output=parser.parse_args().output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite workbook: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    print(build(output))


if __name__=="__main__":
    main()
