"""Vòng lặp "SAT nhiều lần": mỗi ngưỡng K tạo một solver MỚI, hỏi CBMP(G, K).

direction = "down" : bắt đầu từ cận trên (cách xếp RCM), hỏi K = B-1, B'-1, ... đến khi KHÔNG
                     -> KHÔNG đầu tiên chứng minh cách xếp tốt nhất đang có là tối ưu.
direction = "up"   : hỏi K = cận dưới, +1, ... đến khi CÓ đầu tiên (mọi K nhỏ hơn đều KHÔNG)
                     -> nếu hết giờ vẫn biết thêm một cận dưới mới (lb_proven).
"""
import time
from dataclasses import dataclass, field

from pysat.solvers import Solver

from core.bounds import initial_upper_bound, lower_bound
from core.verify import check_labeling
from sat_encodings.pairwise_encoding import PairwiseEncoding
from sat_encodings.order_encoding import OrderEncoding


ENCODINGS = {"pairwise": PairwiseEncoding, "order": OrderEncoding}


@dataclass
class Result:
    status: str                  
    best: int                    
    lb_proven: int             
    labeling: list              
    calls: list = field(default_factory=list)   
    seconds: float = 0.0


def decide(graph, K, encoding="pairwise", solver_name="cadical195", symmetry=True):
    enc = ENCODINGS[encoding](graph, symmetry=symmetry)
    count = 0
    with Solver(name=solver_name) as solver:           
        for clause in enc.clauses(K):
            solver.add_clause(clause)
            count += 1
        sat = solver.solve()
        pos = enc.decode(solver.get_model()) if sat else None
    return sat, pos, count


def first_threshold(graph, direction):
    lb = lower_bound(graph)
    return max(lb, initial_upper_bound(graph)[0] - 1) if direction == "down" else lb


def solve(graph, encoding="pairwise", solver_name="cadical195", symmetry=True,
          direction="down", deadline=None, on_progress=None):
    t0 = time.monotonic()
    emit = on_progress or (lambda msg: None)
    lb = lower_bound(graph)
    best, best_pos = initial_upper_bound(graph)

    actual_initial = check_labeling(graph, best_pos)
    if actual_initial != best:
        raise AssertionError(f"cách xếp RCM ban đầu đạt {actual_initial} nhưng báo cáo {best}")
    if lb < 0:
        raise AssertionError(f"cận dưới {lb} không hợp lệ")
    if lb > best:
        raise AssertionError(f"cận dưới {lb} lớn hơn cận trên {best}")
    if best > graph.n // 2:
        raise AssertionError(f"cận trên {best} lớn hơn n/2 = {graph.n // 2}")

    emit({"kind": "incumbent", "best": best})
    emit({"kind": "lower", "lb": lb})
    result = Result("FEAS", best, lb, best_pos)

    def finish(status):
        result.status = status
        result.seconds = time.monotonic() - t0
        return result

    def timed_out():
        return deadline is not None and time.monotonic() >= deadline

    if direction == "down":
        K = best - 1
        while True:
            if best <= result.lb_proven:                 # cận trên chạm cận dưới
                return finish("OPT")
            if best < result.lb_proven:                
                raise AssertionError(f"best={best} < lb_proven={result.lb_proven}")
            if timed_out():
                return finish("FEAS")
            t1 = time.monotonic()
            sat, pos, clauses = decide(graph, K, encoding, solver_name, symmetry)
            result.calls.append((K, "SAT" if sat else "UNSAT", clauses, time.monotonic() - t1))
            emit({"kind": "call", "K": K, "sat": sat})
            if not sat:                                  # KHÔNG đầu tiên: best là tối ưu
                result.lb_proven = best
                return finish("OPT")
            best = check_labeling(graph, pos, K)         # luôn kiểm tra độc lập
            result.best, result.labeling = best, pos
            emit({"kind": "incumbent", "best": best})
            K = best - 1
    else:  # "up"
        for K in range(lb, best):
            if timed_out():
                return finish("FEAS")
            t1 = time.monotonic()
            sat, pos, clauses = decide(graph, K, encoding, solver_name, symmetry)
            result.calls.append((K, "SAT" if sat else "UNSAT", clauses, time.monotonic() - t1))
            emit({"kind": "call", "K": K, "sat": sat})
            if sat:                                      # CÓ đầu tiên: mọi K nhỏ hơn đều KHÔNG
                actual = check_labeling(graph, pos, K)
                if actual != K:
                    raise AssertionError(f"SAT solver trả về K={K} nhưng cách xếp chỉ đạt {actual}")
                result.best = actual 
                result.labeling = pos
                result.lb_proven = K
                emit({"kind": "incumbent", "best": actual})
                return finish("OPT")
            result.lb_proven = K + 1
            emit({"kind": "lower", "lb": K + 1})
        result.lb_proven = best                          # mọi K < best đều KHÔNG: cách xếp RCM tối ưu
        return finish("OPT")
