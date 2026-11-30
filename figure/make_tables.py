#!/usr/bin/env python3
"""
Sinh các bảng LaTeX (booktabs / longtable) cho báo cáo CBMP, theo kiểu mẫu báo cáo 2DBMP.

Nguồn dữ liệu CHÍNH: combined_results_678.csv (678 dòng = 6 phương pháp x 113 instance).
File này đã chuẩn hóa trạng thái (OPT/FEAS/TIMEOUT/ERROR/SKIP) nên KHÔNG cần đọc lại 6 file gốc.
6 file gốc chỉ cần cho bảng số mệnh đề (cột predicted_clauses chỉ có trong order.csv, pairwise.csv).

Chạy (đứng ở thư mục bất kỳ):
    python make_tables.py --combined experiments/results/combined_results_678.csv \
                          --raw-dir  experiments/results  --out experiments/out_tables
Nếu bỏ --raw-dir thì bỏ qua bảng số mệnh đề.

Đầu ra (mỗi file là một thân tabular/longtable, dùng \\input trong .tex):
  tab_dataset.tex     Bảng mô tả bộ dữ liệu            (mẫu: Table 3)
  tab_outcomes.tex    OPT/FEAS/TO/ERR/SKIP theo nhóm  (mẫu: Table 4, 7, 8, 9)
  tab_family_opt.tex  Số OPT theo họ đồ thị
  tab_time.tex        Thời gian trên instance OPT + PAR2
  tab_bw_compare.tex  So sánh bandwidth của Order với từng phương pháp khác (mẫu: Table 6)
  tab_time_pairs.tex  So sánh thời gian cặp đôi trên instance cả hai cùng OPT (mẫu: Fig. 5 dạng bảng)
  tab_clauses.tex     Số mệnh đề dự báo của hai mã hóa SAT (mẫu: Table D.1)
  tab_appendix_E1.tex Bảng dài chi tiết 113 instance x 6 phương pháp (mẫu: Table E.1)

Nếu thêm  --ref ref_published.csv  (số liệu Table A.1/A.2 của bài tham chiếu NILS) thì sinh thêm:
  tab_known_opt.tex         So với nghiệm tối ưu đã biết Cb* (85 đồ thị chuẩn): đạt Cb* (OPT/FEAS), cao hơn, sai lệch %
  tab_seed_note.tex         Cảnh báo: kết quả FEAS của SAT có calls = 0 chỉ là nghiệm khởi tạo (cần --raw-dir)
  tab_known_opt_family.tex  Số instance đạt Cb* theo họ đồ thị x phương pháp
  tab_family_summary.tex    Tóm tắt theo họ kiểu Table 2 của bài tham chiếu (Cb*, TSCB, ITPS, NILS, tốt nhất của ta)
  tab_vs_heuristics.tex     So bandwidth với TSCB / ITPS / NILS đã công bố (Thấp hơn / Bằng / Cao hơn)
  tab_hb_certified.tex      Harwell-Boeing: các instance đã chứng minh tối ưu (đã biết / mới chứng nhận)
  tab_hb_bounds.tex         Harwell-Boeing: cả 28 instance với LB, UB, Cb*, kết quả của ta, TSCB/ITPS/NILS
và bảng dài tab_appendix_E1.tex có thêm cột Ref. (Cb* hoặc LB--UB) và NILS.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ cấu hình
TIMEOUT = 600.0
PRE_T = 0.02    # OPT với thời gian < PRE_T giây = bước tiền xử lý đã chứng minh tối ưu (lb = ub), chưa chạy solver
METHODS = ["Pairwise Encoding", "Order Encoding", "CPLEX CP", "CPLEX MIP", "Gurobi", "CP-SAT"]
SHORT = {"Pairwise Encoding": "SAT-Pairwise", "Order Encoding": "SAT-Order",
         "CPLEX CP": "CPLEX CP", "CPLEX MIP": "CPLEX MIP", "Gurobi": "Gurobi", "CP-SAT": "CP-SAT"}
HEAD = {"Pairwise Encoding": "Pairwise", "Order Encoding": "Order",   # tiêu đề cột bảng dài (ngắn)
        "CPLEX CP": "CPLEX CP", "CPLEX MIP": "CPLEX MIP", "Gurobi": "Gurobi", "CP-SAT": "CP-SAT"}
REF = "Order Encoding"                 # phương pháp tham chiếu trong bảng so sánh bandwidth
FAMILIES = ["Path", "Cycle", "2D Mesh", "3D Mesh", "Tree", "Caterpillar", "Hypercube", "Harwell-Boeing"]
FAM_LABEL = {"2D Mesh": "Mesh 2D", "3D Mesh": "Mesh 3D", "Harwell-Boeing": "Harwell--Boeing"}
STD = [f for f in FAMILIES if f != "Harwell-Boeing"]
GROUPS = [("Chuẩn", STD), ("Harwell--Boeing", ["Harwell-Boeing"])]   # (nhãn, các họ)
STATUS_SHORT = {"OPT": "OPT", "FEAS": "FEAS", "TIMEOUT": "TO", "ERROR": "ERR", "SKIP": "SKIP"}
STATUS_COLS = ["OPT", "FEAS", "TIMEOUT", "ERROR", "SKIP"]


# ------------------------------------------------------------------ tiện ích
def tt(s):                                   # \texttt an toàn với dấu _
    return r"\texttt{" + str(s).replace("_", r"\_") + "}"


def fam_label(f):
    return FAM_LABEL.get(f, f)


def write(out, name, text):
    with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
        fh.write(text if text.endswith("\n") else text + "\n")
    print("  ->", name)


def tabular(spec, header_lines, body_lines):
    return "\n".join([r"\begin{tabular}{" + spec + "}", r"\toprule", *header_lines,
                      r"\midrule", *body_lines, r"\bottomrule", r"\end{tabular}"])


def sci(x):                                  # 1234567 -> $1.23\times10^{6}$
    if pd.isna(x):
        return "--"
    x = float(x)
    if x < 1e5:
        return f"{int(round(x)):,}".replace(",", r"\,")
    e = int(np.floor(np.log10(x)))
    return rf"${x / 10 ** e:.2f}\times10^{{{e}}}$"


# ------------------------------------------------------------------ nạp dữ liệu
def load(path):
    df = pd.read_csv(path)
    need = {"instance", "family", "method", "normalized_status", "objective", "runtime_s", "n", "m"}
    if need - set(df.columns):
        sys.exit(f"Thiếu cột: {sorted(need - set(df.columns))}")
    df = df[df.method.isin(METHODS)].copy()
    df["objective"] = pd.to_numeric(df.objective, errors="coerce")
    df["runtime_s"] = pd.to_numeric(df.runtime_s, errors="coerce")
    df["has_sol"] = df.normalized_status.isin(["OPT", "FEAS"]) & df.objective.notna()
    df["opt"] = df.normalized_status == "OPT"
    df["par2"] = np.where(df.opt, df.runtime_s, 2 * TIMEOUT)
    df["fam_i"] = df.family.map(FAMILIES.index)
    if df.instance.nunique() != 113 or len(df) != 678:
        print(f"[CẢNH BÁO] kỳ vọng 113 instance / 678 dòng, thực tế {df.instance.nunique()} / {len(df)}")
    dup = df.duplicated(["instance", "method"]).sum()
    if dup:
        print(f"[CẢNH BÁO] {dup} dòng trùng (instance, method)")
    # nhất quán: mọi OPT của cùng instance phải bằng nhau
    o = df[df.opt].groupby("instance").objective.nunique()
    if (o > 1).any():
        print("[CẢNH BÁO] OPT mâu thuẫn ở:", o[o > 1].index.tolist())
    return df


def inst_table(df):
    """Mỗi instance một dòng: family, n, m."""
    return df.drop_duplicates("instance")[["instance", "family", "fam_i", "n", "m"]]


# ------------------------------------------------------------------ số liệu tham chiếu
REF_COLS = ["opt_known", "LB", "UB", "tscb", "itps", "nils"]
ABBR = {"Pairwise Encoding": "Pw", "Order Encoding": "Or", "CPLEX CP": "CPX-CP",
        "CPLEX MIP": "CPX-MIP", "Gurobi": "Gu", "CP-SAT": "CP-SAT"}


def attach_ref(df, path):
    ref = pd.read_csv(path)
    need = {"instance", *REF_COLS}
    if need - set(ref.columns):
        sys.exit(f"File --ref thiếu cột: {sorted(need - set(ref.columns))}")
    df = df.merge(ref[["instance", *REF_COLS]], on="instance", how="left")
    miss = df[df.nils.isna()].instance.nunique()
    if miss:
        print(f"[CẢNH BÁO] {miss} instance không có số liệu tham chiếu")
    return df


def check_ref(df):
    """Kiểm tra tính đúng đắn so với nghiệm tối ưu đã biết: không được có nghiệm < Cb*, OPT phải = Cb*."""
    k = df[df.opt_known.notna() & df.has_sol]
    below = k[k.objective < k.opt_known]
    wrong = k[k.opt & (k.objective != k.opt_known)]
    print(f"[KIỂM TRA] nghiệm thấp hơn Cb*: {len(below)} ; OPT khác Cb*: {len(wrong)} "
          f"(cả hai phải bằng 0)")
    if len(below):
        print(below[["instance", "method", "objective", "opt_known"]].to_string())
    if len(wrong):
        print(wrong[["instance", "method", "objective", "opt_known"]].to_string())
    lo = df[df.LB.notna() & df.has_sol & (df.objective < df.LB)]
    print(f"[KIỂM TRA] nghiệm thấp hơn LB công thức: {len(lo)} (phải bằng 0)")


def best_of_all(df):
    """Mỗi instance: bandwidth thấp nhất trong 6 phương pháp (NaN nếu không ai có nghiệm)."""
    return df[df.has_sol].groupby("instance").objective.min()


def refs_per_instance(df):
    cols = ["instance", "family", "fam_i", "n", "m", *REF_COLS]
    return df.drop_duplicates("instance")[cols].set_index("instance")


# ------------------------------------------------------------------ các bảng
def t_dataset(df, out):
    it = inst_table(df)
    rows = []
    for gl, fams in GROUPS:
        sub = it[it.family.isin(fams)]
        for f in fams:
            s = it[it.family == f]
            rows.append(f"{fam_label(f)} & {len(s)} & {s.n.min()}--{s.n.max()} & {s.m.min()}--{s.m.max()} \\\\")
        if len(fams) > 1:
            rows.append(r"\midrule")
            rows.append(rf"\textit{{Tổng nhóm {gl}}} & {len(sub)} & {sub.n.min()}--{sub.n.max()} "
                        rf"& {sub.m.min()}--{sub.m.max()} \\")
            rows.append(r"\midrule")
    rows.append(r"\midrule")
    rows.append(rf"\textbf{{Tất cả}} & {len(it)} & {it.n.min()}--{it.n.max()} & {it.m.min()}--{it.m.max()} \\")
    write(out, "tab_dataset.tex",
          tabular("lrrr", [r"Họ đồ thị & \#Instance & $|V|$ & $|E|$ \\"], rows))


def t_outcomes(df, out):
    n_inst = {gl: df[df.family.isin(f)].instance.nunique() for gl, f in GROUPS}
    best = {}
    for gl, fams in GROUPS:
        c = {m: int(df[(df.method == m) & df.family.isin(fams) & df.opt].shape[0]) for m in METHODS}
        best[gl] = max(c.values())
    h1 = ["Phương pháp"]
    for gl, _ in GROUPS:
        h1.append(rf"\multicolumn{{5}}{{c}}{{{gl} ({n_inst[gl]})}}")
    sub = " & ".join(STATUS_SHORT[s] for s in STATUS_COLS)
    head = [" & ".join(h1) + r" \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
            " & " + " & ".join([sub] * len(GROUPS)) + r" \\"]
    body = []
    for m in METHODS:
        cells = []
        for gl, fams in GROUPS:
            s = df[(df.method == m) & df.family.isin(fams)]
            for st in STATUS_COLS:
                v = int((s.normalized_status == st).sum())
                cells.append(rf"\textbf{{{v}}}" if st == "OPT" and v == best[gl] else str(v))
        body.append(SHORT[m] + " & " + " & ".join(cells) + r" \\")
    write(out, "tab_outcomes.tex", tabular("l" + "r" * 10, head, body))


def t_family_opt(df, out):
    head = ["Họ đồ thị & \\#inst & " + " & ".join(SHORT[m] for m in METHODS) + r" \\"]
    body = []
    for f in FAMILIES:
        s = df[df.family == f]
        cnt = [int(s[(s.method == m)].opt.sum()) for m in METHODS]
        mx = max(cnt)
        cells = [rf"\textbf{{{v}}}" if v == mx and mx > 0 else str(v) for v in cnt]
        body.append(f"{fam_label(f)} & {s.instance.nunique()} & " + " & ".join(cells) + r" \\")
    write(out, "tab_family_opt.tex", tabular("lr" + "r" * len(METHODS), head, body))


def t_time(df, out):
    head = [r"Phương pháp & \#OPT & Tiền xử lý$^{\dagger}$ & Trung vị (s) & Trung bình (s) & Lớn nhất (s) & PAR2 (s) \\"]
    body = []
    for m in METHODS:
        s = df[df.method == m]
        pre = int((s.opt & (s.runtime_s < PRE_T)).sum())
        t = s[s.opt & (s.runtime_s >= PRE_T)].runtime_s      # chỉ tính thời gian chạy solver thật
        body.append(f"{SHORT[m]} & {int(s.opt.sum())} & {pre} & {t.median():.2f} & {t.mean():.2f} & "
                    f"{t.max():.2f} & {s.par2.mean():.1f} \\\\")
    write(out, "tab_time.tex", tabular("lrrrrrr", head, body))


def t_bw_compare(df, out):
    """Order so với từng phương pháp khác, tách theo trạng thái của Order (như Table 6)."""
    obj = df.pivot(index="instance", columns="method", values="objective")
    st = df.pivot(index="instance", columns="method", values="normalized_status")
    fam = inst_table(df).set_index("instance").family
    head = [r"Phương pháp so sánh & \multicolumn{3}{c}{Order: OPT} & \multicolumn{3}{c}{Order: FEAS} & Không có nghiệm \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r" & Thấp hơn & Bằng & Cao hơn & Thấp hơn & Bằng & Cao hơn & (so sánh) \\"]
    body = []
    for gi, (gl, fams) in enumerate(GROUPS):
        ids = fam[fam.isin(fams)].index
        body.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{gl} ({len(ids)})}}}} \\")
        for m in METHODS:
            if m == REF:
                continue
            cells, nos = [], 0
            for ref_status in ("OPT", "FEAS"):
                sel = [i for i in ids if st.loc[i, REF] == ref_status and pd.notna(obj.loc[i, REF])]
                both = [i for i in sel if pd.notna(obj.loc[i, m])]
                lo = sum(obj.loc[i, REF] < obj.loc[i, m] for i in both)
                eq = sum(obj.loc[i, REF] == obj.loc[i, m] for i in both)
                hi = sum(obj.loc[i, REF] > obj.loc[i, m] for i in both)
                cells += [lo, eq, hi]
                nos += len(sel) - len(both)
            body.append(SHORT[m] + " & " + " & ".join(map(str, cells)) + f" & {nos} \\\\")
        if gi < len(GROUPS) - 1:
            body.append(r"\addlinespace")
    write(out, "tab_bw_compare.tex", tabular("l" + "r" * 7, head, body))


def t_time_pairs(df, out):
    """Trên các instance cả Order và phương pháp khác đều OPT: bên nào nhanh hơn."""
    tm = df[df.opt & (df.runtime_s >= PRE_T)].pivot(index="instance", columns="method", values="runtime_s")
    head = [r"Phương pháp so sánh & \#OPT chung & Order nhanh hơn & Kia nhanh hơn & Hòa & "
            r"Trung vị $t_{\mathrm{kia}}/t_{\mathrm{Order}}$ \\"]
    body = []
    for m in METHODS:
        if m == REF:
            continue
        p = tm[[REF, m]].dropna()
        if p.empty:
            body.append(f"{SHORT[m]} & 0 & -- & -- & -- & -- \\\\")
            continue
        r = (p[m] / p[REF]).median()
        body.append(f"{SHORT[m]} & {len(p)} & {(p[REF] < p[m]).sum()} & {(p[m] < p[REF]).sum()} & "
                    f"{(p[REF] == p[m]).sum()} & {r:.2f} \\\\")
    write(out, "tab_time_pairs.tex", tabular("lrrrrr", head, body))


def t_clauses(raw_dir, out):
    rows, any_file = [], False
    for fn, label in (("pairwise.csv", "Pairwise"), ("order.csv", "Order")):
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            print(f"[bỏ qua bảng mệnh đề] không thấy {p}")
            return
        any_file = True
        r = pd.read_csv(p, usecols=["instance", "n", "predicted_clauses", "status", "max_clauses"])
        r["family"] = r.instance.map(inst_fam)
        rows.append((label, r))
    head = [r"Nhóm & Mã hóa & Trung vị & Lớn nhất & \#SKIP \\"]
    body = []
    for gi, (gl, fams) in enumerate(GROUPS):
        for label, r in rows:
            s = r[r.family.isin(fams)]
            body.append(f"{gl} & {label} & {sci(s.predicted_clauses.median())} & "
                        f"{sci(s.predicted_clauses.max())} & {int((s.status == 'SKIP').sum())} \\\\")
        if gi < len(GROUPS) - 1:
            body.append(r"\addlinespace")
    limit = rows[0][1].max_clauses.iloc[0]
    write(out, "tab_clauses.tex", tabular("llrrr", head, body))
    print(f"     (giới hạn SKIP trong file gốc: {limit:.0e} mệnh đề; số mệnh đề là DỰ BÁO, không phải đo thực)")


def t_known_opt(df, out):
    """85 đồ thị chuẩn: so với nghiệm tối ưu đã biết Cb*. Tách 'đạt Cb* có chứng minh (OPT)' và 'chưa chứng minh (FEAS)'."""
    std = df[df.family.isin(STD)]
    head = [r"Phương pháp & \#Có nghiệm & \multicolumn{2}{c}{Đạt $C_b^*$} & Cao hơn $C_b^*$ & Sai lệch TB (\%) \\",
            r"\cmidrule(lr){3-4}",
            r" & & OPT & FEAS & & \\"]
    rows = []
    stats = {}
    for m in METHODS:
        y = std[(std.method == m) & std.has_sol]
        eq = y.objective == y.opt_known
        stats[m] = (len(y), int((eq & y.opt).sum()), int((eq & ~y.opt).sum()),
                    int((y.objective > y.opt_known).sum()),
                    ((y.objective - y.opt_known) / y.opt_known * 100).mean())
    best = max(v[1] + v[2] for v in stats.values())
    for m in METHODS:
        n_, o_, f_, hi, g = stats[m]
        tot = o_ + f_
        o_txt = rf"\textbf{{{o_}}}" if o_ == max(v[1] for v in stats.values()) else str(o_)
        f_txt = str(f_)
        rows.append(f"{SHORT[m]} & {n_} & {o_txt} & {f_txt} & {hi} & {g:.1f} \\\\")
    bo = best_of_all(std).to_frame("b").join(std.drop_duplicates("instance").set_index("instance").opt_known)
    cert = std[std.opt].groupby("instance").objective.min()
    gap = (bo.b - bo.opt_known) / bo.opt_known * 100
    eq = bo.b == bo.opt_known
    n_opt = int(eq[eq.index.isin(cert.index)].sum())
    rows.append(r"\midrule")
    rows.append(rf"\textit{{Tốt nhất trong 6 phương pháp}} & {len(bo)} & {n_opt} & {int(eq.sum()) - n_opt} & "
                rf"{int((bo.b > bo.opt_known).sum())} & {gap.mean():.1f} \\")
    write(out, "tab_known_opt.tex", tabular("lrrrrr", head, rows))


def t_known_opt_family(df, out):
    """Số instance đạt đúng Cb* theo họ (kể cả khi chưa chứng minh tối ưu)."""
    head = ["Họ đồ thị & \\#inst & " + " & ".join(HEAD[m] for m in METHODS) + r" & Tốt nhất \\"]
    body = []
    bo = best_of_all(df)
    for f in STD:
        s = df[(df.family == f)]
        ins = s.drop_duplicates("instance").set_index("instance").opt_known
        cnt = []
        for m in METHODS:
            y = s[(s.method == m) & s.has_sol]
            cnt.append(int((y.objective == y.opt_known).sum()))
        mx = max(cnt)
        cells = [rf"\textbf{{{v}}}" if v == mx and mx > 0 else str(v) for v in cnt]
        b = bo.reindex(ins.index)
        body.append(f"{fam_label(f)} & {len(ins)} & " + " & ".join(cells) + f" & {int((b == ins).sum())} \\\\")
    write(out, "tab_known_opt_family.tex", tabular("lr" + "r" * (len(METHODS) + 1), head, body))


def t_family_summary(df, out):
    """Kiểu Table 2 của bài tham chiếu: trung bình theo họ."""
    r = refs_per_instance(df)
    r["best"] = best_of_all(df)
    r["bk"] = r.opt_known.fillna(r.nils)          # mốc: Cb* nếu biết, nếu không dùng NILS
    head = [r"Họ đồ thị & \#inst & $C_b^*$ & TSCB & ITPS & NILS & Tốt nhất (ta) & Đạt mốc$^{\dagger}$ \\"]
    body = []
    for f in FAMILIES:
        s = r[r.family == f]
        cb = f"{s.opt_known.mean():.2f}" if s.opt_known.notna().all() else "--"
        body.append(f"{fam_label(f)} & {len(s)} & {cb} & {s.tscb.mean():.2f} & {s.itps.mean():.2f} & "
                    f"{s.nils.mean():.2f} & {s.best.mean():.2f} & {int((s.best <= s.bk).sum())} \\\\")
    write(out, "tab_family_summary.tex", tabular("lrrrrrrr", head, body))


def t_vs_heuristics(df, out):
    """Bandwidth của từng phương pháp so với TSCB / ITPS / NILS đã công bố."""
    r = refs_per_instance(df)
    obj = df.pivot(index="instance", columns="method", values="objective")
    obj["Best"] = best_of_all(df)
    head = [r"Phương pháp & \#có nghiệm & \multicolumn{3}{c}{so với TSCB} & \multicolumn{3}{c}{so với ITPS} "
            r"& \multicolumn{3}{c}{so với NILS} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
            r" & & Thấp & Bằng & Cao & Thấp & Bằng & Cao & Thấp & Bằng & Cao \\"]
    body = []
    for key in METHODS + ["Best"]:
        o = obj[key].dropna()
        cells = []
        for h in ("tscb", "itps", "nils"):
            ref = r.loc[o.index, h]
            cells += [int((o < ref).sum()), int((o == ref).sum()), int((o > ref).sum())]
        name = SHORT.get(key, r"\textit{Tốt nhất trong 6}")
        if key == "Best":
            body.append(r"\midrule")
        body.append(f"{name} & {len(o)} & " + " & ".join(map(str, cells)) + r" \\")
    write(out, "tab_vs_heuristics.tex", tabular("lr" + "r" * 9, head, body))


def t_hb(df, out):
    r = refs_per_instance(df)
    hb = r[r.family == "Harwell-Boeing"].copy()
    hb["best"] = best_of_all(df)
    cert = df[df.opt].groupby("instance").apply(lambda g: g.objective.min())
    who = df[df.opt].groupby("instance").method.apply(lambda s: ", ".join(ABBR[m] for m in METHODS if m in set(s)))
    hb = hb.sort_values(["n", "m"])
    # --- bảng 1: các instance đã chứng minh tối ưu
    rows = []
    for i, x in hb.iterrows():
        if i not in cert.index:
            continue
        stt = "đã biết" if pd.notna(x.opt_known) else "mới chứng nhận"
        known = f"{int(x.opt_known)}" if pd.notna(x.opt_known) else "--"
        rows.append(f"{tt(i)} & {x.n} & {x.m} & {int(x.LB)}--{int(x.UB)} & {known} & {int(cert[i])} & "
                    f"{int(x.nils)} & {stt} & {who[i]} \\\\")
    head = [r"Instance & $n$ & $|E|$ & LB--UB & $C_b^*$ & Tối ưu (ta) & NILS & Trạng thái & Chứng nhận bởi \\"]
    write(out, "tab_hb_certified.tex", tabular("lrrrrrrll", head, rows))
    # --- bảng 2: cả 28 instance
    rows = []
    for i, x in hb.iterrows():
        mark = "*" if i in cert.index else ""
        known = f"{int(x.opt_known)}" if pd.notna(x.opt_known) else "--"
        ours = f"{int(x.best)}{mark}"
        if pd.notna(x.nils) and x.best > x.nils:
            ours = rf"\textit{{{ours}}}"          # in nghiêng: kém hơn NILS
        rows.append(f"{tt(i)} & {x.n} & {x.m} & {int(x.LB)}--{int(x.UB)} & {known} & {ours} & "
                    f"{int(x.tscb)} & {int(x.itps)} & {int(x.nils)} \\\\")
    head = [r"Instance & $n$ & $|E|$ & LB--UB & $C_b^*$ & Tốt nhất (ta) & TSCB & ITPS & NILS \\"]
    write(out, "tab_hb_bounds.tex", tabular("lrrrrrrrr", head, rows))


def t_seed(raw_dir, ref_path, out):
    """Với hai mã hóa SAT: bao nhiêu kết quả FEAS thực chất là nghiệm khởi tạo (chưa có lời gọi SAT nào hoàn thành, calls = 0)."""
    if not (raw_dir and ref_path):
        return
    ref = pd.read_csv(ref_path)[["instance", "opt_known"]]
    rows = []
    for fn, label in (("pairwise.csv", "SAT-Pairwise"), ("order.csv", "SAT-Order")):
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            return
        r = pd.read_csv(p).merge(ref, on="instance", how="left")
        f = r[r.status == "FEAS"]
        z = f[f.calls == 0]
        k = f[f.opt_known.notna() & (f.best == f.opt_known)]
        rows.append(f"{label} & {len(f)} & {len(z)} & {len(k)} & {int((k.calls == 0).sum())} \\\\")
    head = [r"Mã hóa & \#FEAS & \#FEAS có calls $=0^{\dagger}$ & \#FEAS đạt $C_b^*$ & trong đó calls $=0$ \\"]
    write(out, "tab_seed_note.tex", tabular("lrrrr", head, rows))


inst_fam = {}


def cell_text(r):
    if r is None:
        return "--"
    st = r.normalized_status
    if st == "OPT":
        if pd.isna(r.runtime_s):
            t = "?"
        elif r.runtime_s < PRE_T:
            t = r"$<$0.02"                                   # tiền xử lý đã chứng minh tối ưu
        else:
            t = f"{r.runtime_s:.2f}"
        return f"{int(r.objective)}* ({t})"
    if st == "FEAS":
        return f"{int(r.objective)} (FEAS)"
    return f"-- ({STATUS_SHORT.get(st, st)})"


def t_appendix(df, out):
    it = inst_table(df).sort_values(["fam_i", "n", "instance"])
    idx = {(r.instance, r.method): r for r in df.itertuples()}
    has_ref = "nils" in df.columns
    rinfo = refs_per_instance(df) if has_ref else None
    ncol = 3 + (2 if has_ref else 0) + len(METHODS)
    refh = " Ref. & NILS &" if has_ref else ""
    hdr = "Instance & $n$ & $|E|$ &" + refh + " " + " & ".join(HEAD[m] for m in METHODS) + r" \\"
    lines = [r"{\scriptsize\setlength{\tabcolsep}{2.2pt}",
             r"\begin{longtable}{l r r " + ("r r " if has_ref else "") + " ".join(["r"] * len(METHODS)) + "}",
             r"\caption{Kết quả chi tiết trên 113 instance. Mỗi ô là \textit{bandwidth}$^{*}$ (thời gian giây); "
             r"dấu $^{*}$: đã chứng minh tối ưu; \texttt{FEAS}: có nghiệm nhưng chưa chứng minh; "
             r"\texttt{TO}: hết giờ không có nghiệm; \texttt{ERR}: lỗi (bộ nhớ/giới hạn solver); "
             r"\texttt{SKIP}: bỏ qua do dự báo vượt giới hạn mệnh đề; "
             r"$<$0.02: bước tiền xử lý đã chứng minh tối ưu, chưa cần chạy solver. "
             r"In nghiêng: kết quả tốt nhất của dòng (bandwidth thấp nhất, rồi đã chứng minh tối ưu, rồi nhanh nhất)."
             + (r" \textit{Ref.}: nghiệm tối ưu đã biết $C_b^*$ trong tài liệu, hoặc cận LB--UB nếu chưa biết; "
                r"\textit{NILS}: kết quả tốt nhất đã công bố (chạy 50 lần, C++)." if has_ref else "") + "}"
             r"\label{tab:appendix-detail}\\",
             r"\toprule", hdr, r"\midrule", r"\endfirsthead",
             rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{Bảng \thetable\ (tiếp theo)}}}}\\",
             r"\toprule", hdr, r"\midrule", r"\endhead",
             r"\midrule", rf"\multicolumn{{{ncol}}}{{r}}{{\textit{{(còn tiếp)}}}}\\", r"\endfoot",
             r"\bottomrule", r"\endlastfoot"]
    cur = None
    for r in it.itertuples():
        if r.family != cur:
            if cur is not None:
                lines.append(r"\addlinespace")
            lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{fam_label(r.family)}}}}}\\")
            cur = r.family
        rec = {m: idx.get((r.instance, m)) for m in METHODS}
        # chọn tốt nhất: bandwidth thấp nhất -> OPT trước -> thời gian ngắn nhất
        cand = [(rec[m].objective, 0 if rec[m].opt else 1, round(rec[m].runtime_s, 2) if pd.notna(rec[m].runtime_s) else 1e9, m)
                for m in METHODS if rec[m] is not None and rec[m].has_sol]
        bestm = {c[3] for c in cand if c[:3] == min(cand)[:3]} if cand else set()
        cells = []
        for m in METHODS:
            s = cell_text(rec[m])
            cells.append(rf"\textit{{{s}}}" if m in bestm else s)
        refc = ""
        if has_ref:
            x = rinfo.loc[r.instance]
            ref_txt = f"{int(x.opt_known)}" if pd.notna(x.opt_known) else f"{int(x.LB)}--{int(x.UB)}"
            refc = f"{ref_txt} & {int(x.nils)} & "
        lines.append(f"{tt(r.instance)} & {r.n} & {r.m} & " + refc + " & ".join(cells) + r" \\")
    lines += [r"\end{longtable}", r"}"]
    write(out, "tab_appendix_E1.tex", "\n".join(lines))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", required=True, help="combined_results_678.csv")
    ap.add_argument("--raw-dir", default=None, help="thư mục chứa order.csv, pairwise.csv (tùy chọn)")
    ap.add_argument("--ref", default=None, help="ref_published.csv (số liệu tham chiếu, tùy chọn)")
    ap.add_argument("--out", default="out_tables")
    a = ap.parse_args()
    if not os.path.exists(a.combined):
        sys.exit(f"Không thấy file: {os.path.abspath(a.combined)}")
    os.makedirs(a.out, exist_ok=True)

    df = load(a.combined)
    if a.ref:
        df = attach_ref(df, a.ref)
        check_ref(df)
    inst_fam.update(inst_table(df).set_index("instance").family.to_dict())
    print("Sinh bảng vào", os.path.abspath(a.out))
    t_dataset(df, a.out)
    t_outcomes(df, a.out)
    t_family_opt(df, a.out)
    t_time(df, a.out)
    t_bw_compare(df, a.out)
    t_time_pairs(df, a.out)
    if a.raw_dir:
        t_clauses(a.raw_dir, a.out)
    if a.ref:
        t_seed(a.raw_dir, a.ref, a.out)
        t_known_opt(df, a.out)
        t_known_opt_family(df, a.out)
        t_family_summary(df, a.out)
        t_vs_heuristics(df, a.out)
        t_hb(df, a.out)
    t_appendix(df, a.out)
    print("Xong.")


if __name__ == "__main__":
    main()
