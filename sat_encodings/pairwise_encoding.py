
def choose_anchors(graph):
    n = graph.n
    if n < 2:
        return None, None
    deg, adj = graph.degrees(), graph.neighbors()
    nbr_deg = [sum(deg[w] for w in adj[v]) for v in range(n)]
    rank = lambda v: (-deg[v], -nbr_deg[v], v)
    anchor = min(range(n), key=rank)
    pool = adj[anchor] or [v for v in range(n) if v != anchor]
    return anchor, min(pool, key=rank)


class PairwiseEncoding:
    def __init__(self, graph, symmetry=True, alo_positions=True):
        self.graph = graph
        self.n = graph.n
        self.symmetry = symmetry
        self.alo_positions = alo_positions          # thêm ALO cho từng vị trí (suy ra được, nhưng giúp lan truyền)
        self.anchor, self.second = choose_anchors(graph) if symmetry else (None, None)

    def var(self, v, p):
        return v * self.n + p + 1

    @property
    def num_vars(self):
        return self.n * self.n

    def vertex_clauses(self):
        n = self.n
        for v in range(n):
            yield [self.var(v, p) for p in range(n)]                  # ALO: ít nhất một vị trí
            for p in range(n):
                for q in range(p + 1, n):
                    yield [-self.var(v, p), -self.var(v, q)]          # AMO: không hai vị trí

    def position_clauses(self):
        n = self.n
        for p in range(n):
            if self.alo_positions:
                yield [self.var(v, p) for v in range(n)]              # ALO: ít nhất một đỉnh
            for u in range(n):
                for v in range(u + 1, n):
                    yield [-self.var(u, p), -self.var(v, p)]          # AMO: không hai đỉnh

    def symmetry_clauses(self):
        if not self.symmetry or self.anchor is None:
            return
        yield [self.var(self.anchor, 0)]
        for p in range(self.n // 2 + 1, self.n):
            yield [-self.var(self.second, p)]

    def edge_clauses(self, K):
        n = self.n
        for u, v in self.graph.edges:
            for p in range(n):
                for off in range(K + 1, n - K):
                    yield [-self.var(u, p), -self.var(v, (p + off) % n)]

    def base_clauses(self):
        yield from self.vertex_clauses()
        yield from self.position_clauses()
        yield from self.symmetry_clauses()

    def clauses(self, K):
        yield from self.base_clauses()
        yield from self.edge_clauses(K)

    # ----------------------------------------------------------- kích thước
    def count_clauses(self, K):
        n, m = self.n, self.graph.m
        pairs = n * (n - 1) // 2
        r1 = n * (1 + pairs)
        r2 = n * ((1 if self.alo_positions else 0) + pairs)
        r4 = (1 + max(0, n - n // 2 - 1)) if (self.symmetry and self.anchor is not None) else 0
        r3 = m * n * max(0, n - 2 * K - 1)
        return {"vars": n * n, "R1": r1, "R2": r2, "R4": r4, "R3": r3, "total": r1 + r2 + r4 + r3}

    # ------------------------------------------------------------ giải mã
    def decode(self, model):
        true_vars = {lit for lit in model if lit > 0}
        pos = []
        for v in range(self.n):
            places = [p for p in range(self.n) if self.var(v, p) in true_vars]
            if len(places) != 1:
                raise AssertionError(f"đỉnh {v} có {len(places)} vị trí; công thức R1 bị sai?")
            pos.append(places[0])
        return pos
