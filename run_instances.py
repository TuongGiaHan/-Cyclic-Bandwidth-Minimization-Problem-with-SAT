"""Chạy Pairwise encoding/ Order Encoding trên các instance trong thư mục instances/.

    python experiments/run_instances.py --names path20 cycle20 tree2x4 --timeout 60
    python experiments/run_instances.py --all --timeout 600 --mem-mb 16000 --out experiments/results/pairwise.csv
    python experiments/run_instances.py --names bcsstk01 --direction up --timeout 300
"""
import argparse
import csv
import sys
import math
from pysat.solvers import Solver
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.graph import list_instances, read_rnd                    # noqa: E402
from sat_encodings.pairwise_encoding import PairwiseEncoding       # noqa: E402
from sat_encodings.order_encoding import OrderEncoding             # noqa: E402
from solvers.runner import run_isolated                            # noqa: E402
from solvers.sat_solver import first_threshold                     # noqa: E402

FIELDS = ["run_id", "started_at", "instance", "n", "m", "encoding", "direction",
            "solver", "symmetry", "timeout", "mem_mb", "max_clauses", "predicted_clauses",
            "status", "best", "lb_proven", "calls", "seconds", "note"]

CONFIG_FIELDS = ["encoding", "direction", "solver", "symmetry", "timeout", "mem_mb", "max_clauses"]
FINISHED_STATUSES = ("OPT", "FEAS", "TO", "MO", "SKIP")

def normalize_value(value):
    """Chuyển đổi giá trị thành chuỗi để ghi vào CSV."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip()
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text

def read_existing_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"CSV {path} có header khác với định nghĩa FIELDS")
        rows = list(reader)

    return rows

def make_config(args):
    return {
        "encoding": args.encoding,
        "direction": args.direction,
        "solver": args.solver,
        "symmetry": not args.no_sym,
        "timeout": args.timeout,
        "mem_mb": args.mem_mb,
        "max_clauses": args.max_clauses
    }

def config_matches(row, config):
    for field in CONFIG_FIELDS:
        if normalize_value(row.get(field)) != normalize_value(config.get(field)):
            return False
    return True

def find_completed_instances(rows, config):
    """Trả về tập hợp tên instance đã hoàn tất với cấu hình cho trước."""
    completed = set()
    for row in rows:
        if row.get("status") in FINISHED_STATUSES and config_matches(row, config):
            completed.add(row.get("instance"))
    return completed

def write_result(writer, file_handle, row):
    """Ghi một dòng vào CSV và flush ngay lập tức."""
    writer.writerow(row)
    file_handle.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="instances")
    ap.add_argument("--names", nargs="*", default=[], help="tên instance (đã bỏ tiền tố/đuôi), vd: path20 pores_1")
    ap.add_argument("--all", action="store_true", help="chạy mọi instance trong thư mục")
    ap.add_argument("--encoding", choices=["pairwise", "order"], default="pairwise", help="SAT Encoding")
    ap.add_argument("--solver", default="cadical195")
    ap.add_argument("--direction", choices=["down", "up"], default="down")
    ap.add_argument("--no-sym", action="store_true")
    ap.add_argument("--timeout", type=float, default=600, help="giây cho mỗi instance")
    ap.add_argument("--mem-mb", type=float, default=None, help="giới hạn RAM (MB) của tiến trình con")
    ap.add_argument("--max-clauses", type=float, default=3e8, help="bỏ qua nếu dự báo số mệnh đề vượt ngưỡng")
    ap.add_argument("--out", default=None, help="ghi thêm vào file CSV này")
    ap.add_argument("--resume", action="store_true", help="bỏ qua các instance đã hoàn tất trong file CSV đầu ra")
    a = ap.parse_args()
    if a.resume and not a.out:
        sys.exit("--resume chỉ hợp lệ khi dùng --out")

    if not math.isfinite(a.timeout) or a.timeout <= 0:
        sys.exit(f"timeout không hợp lệ: {a.timeout}")
    if a.mem_mb is not None and (not math.isfinite(a.mem_mb) or a.mem_mb <= 0):
        sys.exit(f"mem-mb không hợp lệ: {a.mem_mb}")
    if not math.isfinite(a.max_clauses) or a.max_clauses <= 0:
        sys.exit(f"max-clauses không hợp lệ: {a.max_clauses}")

    if a.all and a.names:
        sys.exit("không thể dùng --all và --names cùng lúc")
    if not a.all and not a.names:
        sys.exit("phải dùng --all hoặc --names")
    if len(a.names) != len(set(a.names)):
        ap.error("tên instance trùng nhau trong --names")

    if not Path(a.dir).is_dir():
        sys.exit(f"không thấy thư mục instances: {a.dir}")

    try:
        with Solver(name=a.solver) as s:
            pass
    except Exception as exc:
        sys.exit(f"không thể khởi tạo solver '{a.solver}': {type(exc).__name__}: {exc}")

    found = dict(list_instances(a.dir))
    names = sorted(found) if a.all else a.names
    missing = [x for x in names if x not in found]
    if missing:
        sys.exit(f"không thấy instance: {missing}. Có sẵn {len(found)} file .rnd trong '{a.dir}'.")
    cfg = dict(encoding=a.encoding, solver_name=a.solver, symmetry=not a.no_sym, direction=a.direction)

    config = make_config(a)
    existing_rows = []
    out_path = Path(a.out) if a.out else None

    if a.resume:
        if not out_path.exists():
            sys.exit("--resume nhưng file CSV đầu ra không tồn tại")
        try:
            existing_rows = read_existing_csv(out_path)
        except Exception as exc:
            sys.exit(str(exc))
        completed = find_completed_instances(existing_rows, config)
    else:
        completed = set()

    csv_file = None
    writer = None

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if a.resume else "w"
        csv_file = out_path.open(mode, newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS, lineterminator="\n")
        if not a.resume or csv_file.tell() == 0:
            writer.writeheader()
            csv_file.flush()

    rows = []
    now = datetime.now().astimezone()
    run_id = now.strftime("%Y%m%dT%H%M%S%z")
    started_at = now.isoformat(timespec="seconds")
    for name in names:
        if name in completed:
            print(f"{name:14s}  SKIP  đã hoàn tất với cấu hình hiện tại", flush=True)
            continue
        try:
            g = read_rnd(found[name])
        except Exception as exc:
            row = dict( run_id = run_id, started_at = started_at, instance=name, n=None, m=None, 
                       encoding=a.encoding, direction=a.direction, solver=a.solver, symmetry=not a.no_sym,
                         timeout=a.timeout, mem_mb=a.mem_mb, max_clauses=a.max_clauses,
                        status="ERR", best=None, lb_proven=None, calls=0, seconds=0,
                        note=f"Read error: {type(exc).__name__}: {exc}")
            rows.append(row)
            if writer:
                write_result(writer, csv_file, row)
            print( f"{name:14s}  ERR  {row['note']}", flush=True)
            continue

        try:
            K1 = first_threshold(g, a.direction)
            if a.encoding == "pairwise":
                enc = PairwiseEncoding(g, symmetry=not a.no_sym)
            elif a.encoding == "order":
                enc = OrderEncoding(g, symmetry=not a.no_sym)
            else:
                sys.exit(f"Encoding không hợp lệ: {a.encoding}")
            predicted = enc.count_clauses(K1)["total"]       
        except Exception as exc:
            row = dict( run_id = run_id, started_at = started_at, instance=name, n=g.n, m=g.m, 
                       encoding=a.encoding, direction=a.direction, solver=a.solver, symmetry=not a.no_sym,
                         timeout=a.timeout, mem_mb=a.mem_mb, max_clauses=a.max_clauses,
                        status="ERR", best=None, lb_proven=None, calls=0, seconds=0,
                        note=f"Encoding error: {type(exc).__name__}: {exc}")
            rows.append(row)
            if writer:
                write_result(writer, csv_file, row)
            print( f"{name:14s}  ERR  {row['note']}", flush=True)
            continue


        if predicted > a.max_clauses:
            info = dict(n=g.n, m=g.m, status="SKIP", best=None, lb=None, calls=0, seconds=0,
                        note=f"dự báo {predicted:.2e} mệnh đề > {a.max_clauses:.0e}")
        else:
            info = run_isolated(found[name], cfg, a.timeout, a.mem_mb)
        row = dict(run_id=run_id, started_at=started_at, instance=name, n=info["n"], m=info["m"], 
                   encoding=a.encoding, direction=a.direction, solver=a.solver, symmetry=not a.no_sym,
                   timeout=a.timeout, mem_mb=a.mem_mb, max_clauses=a.max_clauses, predicted_clauses=predicted,
                   status=info["status"], best=info["best"], lb_proven=info["lb"], calls=info["calls"],
                   seconds=info["seconds"], note=info["note"])
        rows.append(row)
        if writer:
            write_result(writer, csv_file, row)
        print(f"{name:14s} n={row['n']!s:>5} m={row['m']!s:>6}  {row['status']:4s}  best={row['best']}  "
              f"lb={row['lb_proven']}  calls={row['calls']}  {row['seconds']}s  {row['note']}", flush=True)

    if csv_file:
        csv_file.close()

    print("Hoàn tất tất cả instance.")


if __name__ == "__main__":
    main()
