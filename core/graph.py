
"""Đồ thị đơn, vô hướng và bộ đọc file .rnd (định dạng của bộ dữ liệu NILS)."""
import re
from pathlib import Path


class Graph:
    def __init__(self, name, n, edges):
        pairs = set()
        for u, v in edges:
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"{name}: cạnh ({u},{v}) nằm ngoài 0..{n - 1}")
            if u != v:                               # bỏ khuyên
                pairs.add((min(u, v), max(u, v)))    # gộp cạnh trùng

        self.name = name
        self.n = n
        self.edges = sorted(pairs)
        self.declared_m = None                       # số cạnh ghi trong header file

    @property
    def m(self):
        return len(self.edges)

    def degrees(self):
        deg = [0] * self.n
        for u, v in self.edges:
            deg[u] += 1
            deg[v] += 1
        return deg

    def neighbors(self):
        adj = [[] for _ in range(self.n)]
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        return adj


def clean_name(filename):
    """'A-pores_1.mtx.rnd' -> 'pores_1'; 'X-can__715.mtx.rnd' -> 'can_715';
    'path20.rnd' -> 'path20'.
    """
    name = Path(filename).name
    for suffix in (".rnd", ".mtx"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    name = re.sub(r"^[A-Z]-", "", name)
    return re.sub(r"_+", "_", name)


def _parse_int_tokens(line):
    tokens = line.split()
    if not tokens:
        return None
    try:
        return [int(t) for t in tokens]
    except ValueError:
        return None


def read_rnd(path):
    """Đọc .rnd dạng header 'n n m'"""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    header = None
    header_line = None

    for line_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith(("%", "#", "!")):
            continue

        values = _parse_int_tokens(line)
        if values is None:
            # Bỏ qua metadata trước header
            continue

        if len(values) == 3:
            n = values[0]
            declared_m = values[2]

        elif len(values) == 2:
            n, declared_m = values

        else:
            continue

        if n < 1 or declared_m < 0:
            raise ValueError(
                f"{path}:{line_no}: header không hợp lệ "
                f"(n={n}, m={declared_m})"
            )

        header = (n, declared_m)
        header_line = line_no
        break

    if header is None:
        raise ValueError(f"{path}: không tìm thấy header hợp lệ dạng 'n n m'")

    n, declared_m = header
    raw_edges = []
    seen_edges = set()  

    for line_no, raw in enumerate(lines[header_line:], start=header_line + 1):
        line = raw.strip()
        if not line or line.startswith(("%", "#", "!")):
            continue

        values = _parse_int_tokens(line)
        if values is None:
            raise ValueError(
                f"{path}:{line_no}: dòng cạnh chứa token không phải số: {line!r}"
            )

        if len(values) < 2:
            raise ValueError(
                f"{path}:{line_no}: dòng cạnh cần ít nhất 2 số (u v), nhận được {values}"
            )

        u, v = values[:2]
        if not (1 <= u <= n and 1 <= v <= n):
            raise ValueError(
                f"{path}:{line_no}: vertex ({u},{v}) nằm ngoài phạm vi 1..{n}"
            )

        if u == v:
            raise ValueError(f"{path}:{line_no}: cạnh ({u},{v}) là khuyên (self-loop)")

        edge = (min(u, v), max(u, v))
        if edge in seen_edges:
            raise ValueError(f"{path}:{line_no}: cạnh trùng {edge}")
        seen_edges.add(edge)
        raw_edges.append((u - 1, v - 1))

    if len(raw_edges) != declared_m:
        raise ValueError(
            f"{path}: header khai báo m={declared_m}, "
            f"nhưng đọc được {len(raw_edges)} dòng cạnh"
        )

    g = Graph(clean_name(path), n, raw_edges)
    g.declared_m = declared_m
    return g


def list_instances(folder):
    paths = sorted(Path(folder).glob("*.rnd"))

    instances = []
    name_to_path = {}

    for path in paths:
        name = clean_name(path)
        if name in name_to_path:
            raise ValueError(
                f"trùng tên instance {name} trong {name_to_path[name]} và {path}"
            )
        name_to_path[name] = path
        instances.append((name, path))
    return sorted(instances)


def rcm_order(graph):
    n = graph.n
    adj = graph.neighbors()
    degree = [len(row) for row in adj]
    visited = set()
    order = []

    while len(visited) < n:
        remaining = [v for v in range(n) if v not in visited]
        root = min(remaining, key=lambda v: (degree[v], v))
        component_order = []
        queue = [root]
        visited.add(root)
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            component_order.append(v)
            candidates = [u for u in adj[v] if u not in visited]
            candidates.sort(key=lambda u: (degree[u], u))
            for u in candidates:
                visited.add(u)
                queue.append(u)
        order.extend(reversed(component_order))

    return order


def positions_from_order(order):
    pos = [0] * len(order)
    for i, v in enumerate(order):
        pos[v] = i
    return pos


def cyclic_bandwidth_of_positions(graph, pos):
    """Compute CBMP objective for a supplied labeling."""
    n = graph.n
    if not graph.edges:
        return 0
    return max(min(abs(pos[u] - pos[v]), n - abs(pos[u] - pos[v]))
               for u, v in graph.edges)


def initial_labeling(graph):
    n = graph.n
    pos = positions_from_order(rcm_order(graph))
    if n:
        shift = pos[0]
        pos = [(x - shift) % n for x in pos]
        anchor = choose_anchors(graph)[1]
        if anchor is not None and pos[anchor] > n // 2:
            pos = [(-x) % n for x in pos]
    return pos


def lower_bound(graph):
    if not graph.edges:
        return 0
    maximum_degree = max(graph.degrees(), default=0)
    return (maximum_degree + 1) // 2


def choose_anchors(graph):
    if graph.n < 2:
        return 0, None
    degrees = graph.degrees()
    candidates = [v for v in range(graph.n) if v != 0]
    anchor = min(candidates, key=lambda v: (-degrees[v], v))
    return 0, anchor


def cbmp_preprocess(graph):
    pos = initial_labeling(graph)
    ub = cyclic_bandwidth_of_positions(graph, pos)
    lb = lower_bound(graph)
    a0, a1 = choose_anchors(graph)
    return {
        "positions": pos,
        "upper_bound": ub,
        "lower_bound": lb,
        "anchors": (a0, a1),
        "proven_optimal": (ub == lb),
    }
