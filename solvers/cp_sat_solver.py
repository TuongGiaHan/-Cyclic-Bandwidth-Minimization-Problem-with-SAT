
from ortools.sat.python import cp_model

from core.graph import Graph, cbmp_preprocess


def solve_cbmp_cp_sat(
    n,
    edges,
    time_limit=None,
    symmetry_breaking=True,
    preprocessing=None,
):
    if preprocessing is None:
        preprocessing = cbmp_preprocess(Graph("solver_input", n, edges))

    lb = preprocessing["lower_bound"]
    ub = preprocessing["upper_bound"]
    initial_pos = preprocessing["positions"]
    anchor0, anchor1 = preprocessing["anchors"]

    if preprocessing["proven_optimal"]:
        return {
            "status": "OPTIMAL", "objective": ub, "positions": initial_pos,
            "solve_time": 0.0, "best_bound": lb, "optimal": True,
            "lower_bound": lb, "upper_bound": ub,
        }

    model = cp_model.CpModel()

    p = [
        model.NewIntVar(0, n - 1, f"p_{v}")
        for v in range(n)
    ]

    model.AddAllDifferent(p)

    if symmetry_breaking and n >= 1:
        model.Add(p[anchor0] == 0)
        if anchor1 is not None:
            model.Add(p[anchor1] <= n // 2)
    B = model.NewIntVar(lb, ub, "cyclic_bandwidth")

    edge_distances = []

    for k, (u, v) in enumerate(edges):
        delta = model.NewIntVar(
            0, n - 1, f"abs_dist_{k}"
        )

        model.AddAbsEquality(delta, p[u] - p[v])

        reverse_dist = model.NewIntVar(
            1, n, f"reverse_dist_{k}"
        )

        model.Add(reverse_dist == n - delta)

        cyclic_dist = model.NewIntVar(
            0, n // 2, f"cyclic_dist_{k}"
        )

        model.AddMinEquality(
            cyclic_dist,
            [delta, reverse_dist]
        )

        model.Add(B >= cyclic_dist)

        edge_distances.append(cyclic_dist)

    for v in range(n):
        model.AddHint(p[v], int(initial_pos[v]))
    model.AddHint(B, int(ub))

    model.Minimize(B)
    solver = cp_model.CpSolver()

    solver.parameters.log_search_progress = False
    solver.parameters.log_to_stdout = False

    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)

    status_code = solver.Solve(model)
    status_map = {
        cp_model.OPTIMAL: "OPTIMAL",
        cp_model.FEASIBLE: "FEASIBLE",
        cp_model.INFEASIBLE: "INFEASIBLE",
        cp_model.MODEL_INVALID: "MODEL_INVALID",
        cp_model.UNKNOWN: "UNKNOWN",
    }

    status = status_map.get(status_code, "UNKNOWN")

    has_solution = status_code in (
        cp_model.OPTIMAL,
        cp_model.FEASIBLE,
    )

    if has_solution:
        positions = [
            solver.Value(p[v])
            for v in range(n)
        ]

        objective = int(solver.Value(B))

        best_bound = solver.BestObjectiveBound()

        if best_bound is not None:
            best_bound = int(round(best_bound))

        optimal = status_code == cp_model.OPTIMAL

    else:
        positions = None
        objective = None
        best_bound = None
        optimal = False

    return {
        "status": status,
        "objective": objective,
        "positions": positions,
        "solve_time": solver.WallTime(),
        "best_bound": best_bound,
        "optimal": optimal,
        "lower_bound": lb,
        "upper_bound": ub,
    }
