"""Chạy MỘT instance trong tiến trình con có giới hạn thời gian và bộ nhớ.

Vì sao dùng tiến trình con: CaDiCaL (qua PySAT) không thể bị ngắt giữa chừng, và công thức pairwise của
đồ thị lớn có thể làm tràn RAM. Tiến trình cha giám sát và kill tiến trình con; tiến trình con báo cáo
tiến độ qua hàng đợi nên khi hết giờ ta vẫn biết nghiệm tốt nhất đã tìm được (trạng thái FEAS).
Chạy được trên Windows (spawn). Cần `psutil` nếu muốn giới hạn bộ nhớ (pip install psutil).
"""
import multiprocessing as mp
import queue
import time

from core.graph import read_rnd
from solvers.sat_solver import first_threshold, solve


def _worker(q, path, cfg):
    try:
        g = read_rnd(path)
        q.put({"kind": "loaded", "n": g.n, "m": g.m})
        res = solve(g, on_progress=q.put, **cfg)
        q.put({"kind": "final", "status": res.status, "best": res.best, "lb": res.lb_proven,
               "calls": len(res.calls)})
    except Exception as e:  # noqa: BLE001
        q.put({"kind": "error", "error": f"{type(e).__name__}: {e}"})


def run_isolated(path, cfg, timeout, mem_mb=None, poll=0.2):
    try:
        import psutil
    except ImportError:
        psutil = None
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(q, str(path), cfg), daemon=True)
    t0 = time.monotonic()
    proc.start()
    ps = None
    if psutil is not None:
        try:
            ps = psutil.Process(proc.pid)
        except psutil.Error:
            ps = None
    info = {"n": None, "m": None, "best": None, "lb": None, "calls": 0}
    final, error, killed = None, None, None

    def drain():
        nonlocal final, error
        while True:
            try:
                msg = q.get_nowait()
            except queue.Empty:
                return
            kind = msg["kind"]
            if kind == "loaded":
                info.update(n=msg["n"], m=msg["m"])
            elif kind == "incumbent":
                info["best"] = msg["best"]
            elif kind == "lower":
                info["lb"] = msg["lb"]
            elif kind == "call":
                info["calls"] += 1
            elif kind == "final":
                final = msg
            elif kind == "error":
                error = msg["error"]

    while proc.is_alive() and final is None and error is None:
        time.sleep(poll)
        drain()
        if ps is not None and mem_mb:
            try:
                if ps.memory_info().rss / 2 ** 20 > mem_mb:
                    killed = "MO"
                    break
            except psutil.Error:
                pass
        if time.monotonic() - t0 > timeout:
            killed = "TIME"
            break
    if proc.is_alive():
        proc.kill()
    proc.join(5)
    drain()
    info["seconds"] = round(time.monotonic() - t0, 2)
    if final is not None and killed is None:
        info.update(status=final["status"], best=final["best"], lb=final["lb"], note="")
    elif killed == "MO":
        info.update(status="MO", note=f"vượt {mem_mb} MB")
    elif killed == "TIME":
        info.update(status="FEAS" if info["best"] is not None else "TO", note="hết giờ")
    else:
        info.update(status="ERR", note=error or f"tiến trình con thoát với mã {proc.exitcode}")
    return info
