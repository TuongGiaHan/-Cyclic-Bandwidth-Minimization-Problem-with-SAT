# Cyclic Bandwidth Minimization Problem (CBMP) với SAT Encoding

Giải bài toán **Cyclic Bandwidth Minimization** bằng cách mã hóa sang SAT (2 kiểu mã hóa: *pairwise* và *order*), giải bằng CaDiCaL qua PySAT, và so sánh với **4 bộ giải tối ưu hóa tổng quát**: CPLEX CP Optimizer, CPLEX MIP, Gurobi và OR-Tools CP-SAT. Thực nghiệm chạy trên bộ **113 instance** của bài báo NILS.
- Bản PDF: [report/report.pdf](report/report.pdf)
- Tải trực tiếp PDF: [report.pdf](https://github.com/TuongGiaHan/-Cyclic-Bandwidth-Minimization-Problem-with-SAT/raw/main/report/report.pdf)
- Mã nguồn LaTeX: [report/report.tex](report/report.tex)
- Biên dịch lại: `cd report && pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex`

## 1. Bài toán

Cho đồ thị vô hướng `G(V, E)` với `|V| = n`. Một cách gán nhãn `φ` là song ánh từ `V` lên `{0, …, n-1}` (đặt các đỉnh lên chu trình `Cₙ`). Cyclic bandwidth của `φ` là

```
B_c(G, φ) = max_{(u,v) ∈ E}  min( |φ(u) − φ(v)| , n − |φ(u) − φ(v)| )
```

Mục tiêu là tìm `φ` làm `B_c` nhỏ nhất.

## 2. Cấu trúc thư mục

```
.
├── core/                  # Thành phần dùng chung
│   ├── graph.py           #   Lớp Graph, đọc file .rnd, liệt kê instance, tiền xử lý (RCM, cận, đỉnh neo)
│   ├── bounds.py          #   Cận dưới ⌈Δ/2⌉ và cận trên RCM (dùng cho hướng SAT)
│   └── verify.py          #   Kiểm tra độc lập: hoán vị hợp lệ và tính lại B_c
├── sat_encodings/         # Mã hóa CNF
│   ├── pairwise_encoding.py
│   └── order_encoding.py
├── solvers/               # Bộ giải
│   ├── sat_solver.py      #   Vòng lặp SAT nhiều lần (PySAT/CaDiCaL), 2 chiều down/up
│   ├── runner.py          #   Chạy 1 instance trong tiến trình con có giới hạn thời gian/RAM
│   ├── cplex_cp_solver.py
│   ├── cplex_mip_solver.py
│   ├── gurobi_solver.py
│   └── cp_sat_solver.py
├── experiments/           # Script chạy thực nghiệm
│   ├── run_instances.py   #   Chạy SAT (pairwise / order) trên các instance
│   └── run_solvers.py     #   Chạy 4 bộ giải đối chứng
├── results/               # Kết quả CSV: pairwise, order, cplex_cp, cplex_mip, gurobi, cp_sat
├── figure/                # Tổng hợp kết quả, dựng bảng và biểu đồ
│   ├── make_tables.py
│   ├── cbmp_comparison.py
│   ├── combined_results_678.csv   
│   └── ref_published.csv          
└── instances/             # (tự thêm) các file .rnd, xem mục 5
```

## 3. Cài đặt

### 3.1. Python

Python **3.9 trở lên**.

```bash
git clone https://github.com/TuongGiaHan/-Cyclic-Bandwidth-Minimization-Problem-with-SAT.git
cd -Cyclic-Bandwidth-Minimization-Problem-with-SAT
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\activate
```

### 3.2. Thư viện

| Mục đích | Gói | Ghi chú |
|---|---|---|
| Hướng SAT | `python-sat` | Cung cấp CaDiCaL 1.9.5 (`cadical195`, mặc định) và nhiều SAT solver khác |
| Tiền xử lý | `numpy`, `scipy` | `scipy` dùng cho Reverse Cuthill–McKee |
| Giới hạn RAM | `psutil` | Tùy chọn, cần khi dùng `--mem-mb` |
| CP-SAT | `ortools` | Miễn phí |
| CPLEX CP / MIP | `docplex`, `cplex` | Cần license, xem 3.3 |
| Gurobi | `gurobipy` | Cần license, xem 3.3 |

```bash
# Chỉ chạy hướng SAT
pip install python-sat numpy scipy psutil

# Chạy cả 4 bộ giải đối chứng
pip install ortools docplex cplex gurobipy
```

Các script trong `figure/` có thể cần thêm thư viện (ví dụ `pandas`, `matplotlib`). Xem phần import đầu mỗi file.

### 3.3. Bản quyền và license (khuyến nghị đăng ký bản học thuật)

- **PySAT / CaDiCaL, OR-Tools CP-SAT**: mã nguồn mở, miễn phí, không cần đăng ký.
- **Gurobi**: bản `pip` đi kèm license thử nghiệm giới hạn kích thước mô hình, **không đủ** cho các instance lớn (hàng nghìn đỉnh). Nên đăng ký **Academic License** miễn phí tại trang chủ Gurobi bằng email trường, rồi kích hoạt bằng `grbgetkey <key>`.
- **CPLEX (MIP và CP Optimizer)**: bản Community Edition cũng giới hạn số biến và ràng buộc. Nên dùng **IBM Academic Initiative** để lấy CPLEX Optimization Studio bản đầy đủ miễn phí cho học thuật. Riêng `cplex_cp` còn cần **CP Optimizer engine** (tệp `cpoptimizer`) từ bộ cài này, và `docplex` phải tìm thấy engine đó (qua `PATH` hoặc cấu hình `docplex`).

> Giới hạn của từng bản miễn phí có thể thay đổi, hãy kiểm tra trên trang chính thức của IBM và Gurobi. Nếu không có license, bạn vẫn chạy được hướng SAT và `cp_sat`. Chỉ cần bỏ qua `cplex_cp`, `cplex_mip`, `gurobi` (đừng dùng `--solver all`).

## 4. Dữ liệu: 113 instance

Bộ benchmark gồm **113 đồ thị** từ bài báo:

> J. Ren, J.-K. Hao, E. Rodriguez-Tello, L. Li, K. He, *A new iterated local search algorithm for the cyclic bandwidth problem*, Knowledge-Based Systems 203 (2020) 106136. https://doi.org/10.1016/j.knosys.2020.106136
> (bản PDF: https://leria-info.univ-angers.fr/~jinkao.hao/papers/RenetalKNOSYS2020.pdf)

| Nhóm | Số lượng | Ví dụ tên | Ghi chú |
|---|---|---|---|
| Đồ thị chuẩn | 85 | `path20`, `cycle100`, `mesh2D5x4`, `mesh3D4`, `tree3x4`, `caterpillar5`, `hypercube11` | 7 họ; `n` từ 9 đến 8192; đã biết giá trị tối ưu |
| Harwell-Boeing | 28 | `jgl009`, `ash85`, `bcsstk06`, `685_bus`, `can_715` | Ma trận thưa từ bài toán kỹ thuật; `9 ≤ n ≤ 715` |

**Nơi lấy dữ liệu**

- Mã nguồn và dữ liệu của tác giả NILS: `https://github.com/thetopjiji/NILS` (đường dẫn ghi trong chú thích của bài báo).
- Nhóm Harwell-Boeing gốc: https://math.nist.gov/MatrixMarket/collections/hb.html hoặc https://sparse.tamu.edu/HB
- Nhóm đồ thị chuẩn và bảng giá trị tối ưu: Rodriguez-Tello et al., *Tabu search for the cyclic bandwidth problem*, Computers & Operations Research 57 (2015) 17–32. Danh sách đầy đủ 113 tên instance nằm ở Appendix A (Bảng A.1, A.2) của bài báo NILS.

**Cách đặt dữ liệu.** Tạo thư mục `instances/` ở gốc repo và chép các file `.rnd` vào đó. Đây là mặc định của `--dir`.

Định dạng `.rnd` (chỉ số đỉnh bắt đầu từ 1):

```
n n m
u1 v1
u2 v2
...
```

- Dòng đầu là header `n n m` (hoặc `n m`), tiếp theo là đúng `m` dòng cạnh.
- Dòng trống hoặc dòng bắt đầu bằng `%`, `#`, `!` bị bỏ qua.
- Chương trình báo lỗi nếu có khuyên, cạnh trùng, đỉnh ngoài `1..n`, hoặc số dòng cạnh khác `m`.

Tên instance được chuẩn hóa từ tên file: `A-pores_1.mtx.rnd` → `pores_1`, `path20.rnd` → `path20`. Dùng tên chuẩn hóa này trong `--names`.

## 5. Cách chạy

Chạy lệnh từ **thư mục gốc** của repo.

### 5.1. Hướng SAT (`experiments/run_instances.py`)

```bash
# Vài instance, giới hạn 60 giây mỗi instance
python experiments/run_instances.py --names path20 cycle20 tree2x4 --timeout 60

# Toàn bộ 113 instance, pairwise, 600 giây, giới hạn RAM 16 GB
python experiments/run_instances.py --all --encoding pairwise \
    --timeout 600 --mem-mb 16000 --out results/pairwise.csv

# Order encoding
python experiments/run_instances.py --all --encoding order \
    --timeout 600 --mem-mb 16000 --out results/order.csv

# Tìm từ cận dưới lên
python experiments/run_instances.py --names bcsstk01 --direction up --timeout 300

# Chạy tiếp sau khi bị ngắt (bỏ qua instance đã xong với cùng cấu hình)
python experiments/run_instances.py --all --encoding pairwise --timeout 600 \
    --mem-mb 16000 --out results/pairwise.csv --resume
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--dir` | `instances` | Thư mục chứa file `.rnd` |
| `--names` / `--all` | (bắt buộc một trong hai) | Chọn instance, không dùng cùng lúc |
| `--encoding` | `pairwise` | `pairwise` hoặc `order` |
| `--solver` | `cadical195` | Tên SAT solver của PySAT |
| `--direction` | `down` | `down` hoặc `up` (xem 2.1) |
| `--no-sym` | tắt | Tắt phá đối xứng |
| `--timeout` | `600` | Giây cho mỗi instance |
| `--mem-mb` | không giới hạn | Kill tiến trình con nếu vượt số MB này (cần `psutil`) |
| `--max-clauses` | `3e8` | Bỏ qua instance (`SKIP`) nếu dự báo số mệnh đề vượt ngưỡng |
| `--out` | không ghi | File CSV kết quả |
| `--resume` | tắt | Bỏ qua instance đã hoàn tất, bắt buộc kèm `--out` |

### 5.2. Bốn bộ giải đối chứng (`experiments/run_solvers.py`)

```bash
python experiments/run_solvers.py --solver cp_sat    --all
python experiments/run_solvers.py --solver cplex_cp  --all
python experiments/run_solvers.py --solver cplex_mip --all
python experiments/run_solvers.py --solver gurobi    --all

# Cả bốn, lần lượt
python experiments/run_solvers.py --solver all --all --timeout 600

# Một số instance
python experiments/run_solvers.py --solver all --names path20 cycle20

# Chạy tiếp
python experiments/run_solvers.py --solver all --all --resume
```

Tham số: `--solver {cplex_cp,cplex_mip,gurobi,cp_sat,all}` (bắt buộc), `--all` hoặc `--names`, `--dir`, `--timeout` (mặc định 600), `--no-sym`, `--resume`.

Mỗi solver ghi ra `experiments/results/<solver>.csv`.

> **Cảnh báo:** `run_solvers.py` không kèm `--resume` sẽ **xóa** file CSV cũ của solver đó trước khi chạy. `run_instances.py` không kèm `--resume` sẽ **ghi đè** file `--out`. Muốn giữ kết quả cũ, hãy dùng `--resume` hoặc đổi tên file.

### 5.3. Tổng hợp bảng và biểu đồ

```bash
python figure/make_tables.py
python figure/cbmp_comparison.py
```

## 6. Định dạng kết quả

**Trạng thái (`status`)**

| Nguồn | Giá trị | Ý nghĩa |
|---|---|---|
| `run_instances.py` | `OPT` | Đã chứng minh tối ưu |
| | `FEAS` | Có nghiệm nhưng chưa chứng minh tối ưu (hết giờ) |
| | `TO` | Hết giờ, chưa có nghiệm nào |
| | `MO` | Vượt giới hạn RAM |
| | `SKIP` | Bỏ qua vì số mệnh đề dự báo vượt `--max-clauses` |
| | `ERR` | Lỗi đọc file, mã hóa hoặc tiến trình con |
| `run_solvers.py` | `OPT`, `FEAS`, `TIMEOUT`, `NOSOL`, `ERR` | Tương tự; `ERR` cũng được gán khi nghiệm không hợp lệ hoặc giá trị mục tiêu không khớp kết quả kiểm tra lại |

**Cột chính**

- `run_instances.py`: `run_id, started_at, instance, n, m, encoding, direction, solver, symmetry, timeout, mem_mb, max_clauses, predicted_clauses, status, best, lb_proven, calls, seconds, note`
- `run_solvers.py`: `run_id, started_at, instance, n, m, solver, symmetry, timeout, status, solver_status, best, verified_bandwidth, best_bound, lb_proven, seconds, positions, note`

Trong đó `best` là cyclic bandwidth tốt nhất tìm được, `lb_proven` là cận dưới đã chứng minh, `calls` là số lần gọi SAT, và `positions` là danh sách vị trí của từng đỉnh (đánh số từ 0, dạng JSON).

## 7. Tài liệu tham khảo

- J. Ren, J.-K. Hao, E. Rodriguez-Tello, L. Li, K. He. *A new iterated local search algorithm for the cyclic bandwidth problem.* Knowledge-Based Systems 203 (2020) 106136.
- E. Rodriguez-Tello, H. Romero-Monsivais, G. Ramirez-Torres, F. Lardeux. *Tabu search for the cyclic bandwidth problem.* Computers & Operations Research 57 (2015) 17–32.
- J. Ren, J.-K. Hao, E. Rodriguez-Tello. *An iterated three-phase search approach for solving the cyclic bandwidth problem.* IEEE Access 7 (2019) 98436–98452.
- C. Sinz. *Towards an optimal CNF encoding of Boolean cardinality constraints.* CP 2005.
