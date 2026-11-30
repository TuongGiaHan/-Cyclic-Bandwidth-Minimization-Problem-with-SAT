from sat_encodings.pairwise_encoding import choose_anchors


class OrderEncoding:
    def __init__(self, graph, symmetry=True, alo_positions=True, amo="seqcounter"):
        if amo not in ("seqcounter", "pairwise"):
            raise ValueError("amo phải là 'seqcounter' hoặc 'pairwise'")
        self.graph = graph
        self.n = graph.n
        self.symmetry = symmetry
        self.alo_positions = alo_positions
        self.amo = amo
        self.anchor, self.second = choose_anchors(graph) if symmetry else (None, None)
        n, m = self.n, graph.m
        self._base_x = n * (n - 1)                                   # sau khối y
        self._base_aux = self._base_x + n * n                        # sau khối x
        self._n_aux = n * (n - 1) if amo == "seqcounter" else 0
        self._base_sel = self._base_aux + self._n_aux                # sau khối biến phụ của Sequential Counter
        self.num_vars = self._base_sel + 3 * m

    def y(self, v, i):
        return v * (self.n - 1) + (i - 1) + 1

    def x(self, v, p):
        return self._base_x + v * self.n + (p - 1) + 1

    def _aux(self, p, j):
        return self._base_aux + (p - 1) * (self.n - 1) + j + 1

    def sel(self, e, k):
        return self._base_sel + 3 * e + k + 1

    def assign_clauses(self):
        for v in range(self.n):
            for i in range(1, self.n - 1):
                yield [-self.y(v, i), self.y(v, i + 1)]

    def occupancy_clauses(self):
        """occ: liên kết x với y, AMO (và ALO) trên từng vị trí."""
        n = self.n
        for v in range(n):
            for p in range(1, n + 1):
                x = self.x(v, p)
                if p <= n - 1:
                    yield [-x, self.y(v, p)]                          # x -> phi(v) <= p
                if p >= 2:
                    yield [-x, -self.y(v, p - 1)]                     # x -> phi(v) > p-1
                clause = [x]                                          # (phi<=p and phi>p-1) -> x
                if p <= n - 1:
                    clause.append(-self.y(v, p))
                if p >= 2:
                    clause.append(self.y(v, p - 1))
                yield clause
        for p in range(1, n + 1):
            lits = [self.x(v, p) for v in range(n)]
            if self.alo_positions:
                yield list(lits)                                      # ALO: ít nhất một đỉnh
            if n <= 1:
                continue
            elif self.amo == "pairwise":
                for a in range(n):
                    for b in range(a + 1, n):
                        yield [-lits[a], -lits[b]]
            else:                                                     # Sequential Counter (Sinz, 2005)
                yield [-lits[0], self._aux(p, 0)]
                for i in range(1, n - 1):
                    yield [-lits[i], self._aux(p, i)]
                    yield [-self._aux(p, i - 1), self._aux(p, i)]
                    yield [-lits[i], -self._aux(p, i - 1)]
                yield [-lits[n - 1], -self._aux(p, n - 2)]

    def _diff(self, a, b, c, s):
        n = self.n
        for i in range(1, n + 1):
            j = i + c
            if j >= n or j < 0:
                continue
            clause = [-s]
            if i < n:                                                 # y[b][n] luôn đúng nên không cần literal
                clause.append(-self.y(b, i))
            if j >= 1:                                                # y[a][0] luôn sai nên không cần literal
                clause.append(self.y(a, j))
            yield clause

    def distance_clauses(self, K):
        n = self.n
        if K < 1:
            raise ValueError("K phải >= 1 khi đồ thị có cạnh")
        if K >= n // 2:
            return
        for e, (u, v) in enumerate(self.graph.edges):
            s1, s2, s3 = self.sel(e, 0), self.sel(e, 1), self.sel(e, 2)
            yield [s1, s2, s3]                                        # ít nhất một trường hợp xảy ra
            yield from self._diff(u, v, K, s1)                        # (1)  phi(u) <= phi(v) + K
            yield from self._diff(v, u, K, s1)                        #      phi(v) <= phi(u) + K
            yield from self._diff(v, u, K - n, s2)                    # (2)  phi(v) <= phi(u) - (n-K)
            yield from self._diff(u, v, K - n, s3)                    # (3)  phi(u) <= phi(v) - (n-K)

    def symmetry_clauses(self):
        if not self.symmetry or self.anchor is None:
            return
        yield [self.y(self.anchor, 1)]
        if self.n // 2 + 1 <= self.n - 1:
            yield [self.y(self.second, self.n // 2 + 1)]

    def base_clauses(self):
        yield from self.assign_clauses()
        yield from self.occupancy_clauses()
        yield from self.symmetry_clauses()

    def clauses(self, K):
        yield from self.base_clauses()
        yield from self.distance_clauses(K)

    def count_clauses(self, K):
        n, m = self.n, self.graph.m
        assign = max(0, n * (n - 2))
        link = n * (3 * n - 2)
        amo = max(0, n * (3 * n - 4)) if self.amo == "seqcounter" else max(0, n * (n * (n - 1) // 2))
        alo = n if self.alo_positions else 0
        occ = link + amo + alo
        sym = (1 + (1 if n // 2 + 1 <= n - 1 else 0)) if (self.symmetry and self.anchor is not None) else 0
        dist = 0 if K >= n // 2 else m * (2 * n + 1)
        return {"vars": self.num_vars, "assign": assign, "occ": occ, "sym": sym, "dist": dist,
                "total": assign + occ + sym + dist}

    def decode(self, model):
        true_vars = {lit for lit in model if lit > 0}
        pos = []
        for v in range(self.n):
            phi = self.n
            for i in range(1, self.n):
                if self.y(v, i) in true_vars:
                    phi = i
                    break
            pos.append(phi - 1)
        return pos

    def describe(self, lit):
        sign = "-" if lit < 0 else ""
        var, n = abs(lit), self.n
        if var <= self._base_x:
            v, i = divmod(var - 1, n - 1)
            return f"{sign}y[v{v},i<={i + 1}]"
        if var <= self._base_aux:
            v, p = divmod(var - self._base_x - 1, n)
            return f"{sign}x[v{v},p={p + 1}]"
        if var <= self._base_sel:
            p, j = divmod(var - self._base_aux - 1, n - 1)
            return f"{sign}c[p={p + 1},{j}]"
        e, k = divmod(var - self._base_sel - 1, 3)
        return f"{sign}s[e{e},case{k + 1}]"
