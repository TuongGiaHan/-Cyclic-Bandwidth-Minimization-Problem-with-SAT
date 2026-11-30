"""Kiểm tra độc lập: mọi cách gán nhãn do solver trả về đều phải đi qua đây."""

def cyclic_distance(p, q, n):
    d = abs(p - q)
    return min(d, n - d)


def is_bijection(pos, n):
    return len(pos) == n and sorted(pos) == list(range(n))


def cyclic_bandwidth(graph, pos):
    return max((cyclic_distance(pos[u], pos[v], graph.n) for u, v in graph.edges), default=0)


def check_labeling(graph, pos, bound=None):
    if not is_bijection(pos, graph.n):
        raise AssertionError(f"{graph.name}: pos không phải một hoán vị của 0..{graph.n - 1}")
    b = cyclic_bandwidth(graph, pos)
    if bound is not None and b > bound:
        raise AssertionError(f"{graph.name}: B_c = {b} vượt quá K = {bound}")
    return b
