
from docplex.cp.model import CpoModel
from docplex.cp.config import context as cp_context

from core.graph import Graph, cbmp_preprocess

cp_context.log_output = None
cp_context.solver.trace_log = False
cp_context.solver.trace_cpo = False
cp_context.solver.add_log_to_solution = False


def solve_cbmp_cp(n, edges, time_limit=None, symmetry_breaking=True, preprocessing=None):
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

    mdl = CpoModel(name="CBMP_CPLEX_CP")
    p = [
        mdl.integer_var(min=0, max=n - 1, name=f"p_{v}")
        for v in range(n)
    ]

    mdl.add(mdl.all_diff(p))

    if symmetry_breaking and n >= 1:
        mdl.add(p[anchor0] == 0)
        if anchor1 is not None:
            mdl.add(p[anchor1] <= n // 2)

    B = mdl.integer_var(
        min=lb,
        max=ub,
        name="cyclic_bandwidth"
    )
    for u, v in edges:
        delta = mdl.abs(p[u] - p[v])

        cyclic_distance = mdl.min(
            delta,
            n - delta
        )

        mdl.add(B >= cyclic_distance)

    mdl.minimize(B)
    solve_kwargs = {}

    if time_limit is not None:
        solve_kwargs["TimeLimit"] = time_limit

    solution = mdl.solve(**solve_kwargs)

    if solution is None:
        return {
            "status": "NO_SOLUTION",
            "objective": None,
            "positions": None,
            "solve_time": None,
            "best_bound": None, "optimal": False,
            "lower_bound": lb, "upper_bound": ub,
        }

    positions = [
        solution.get_value(p[v])
        for v in range(n)
    ]

    objective = solution.get_value(B)

    return {
        "status": str(solution.get_solve_status()),
        "objective": objective,
        "positions": positions,
        "solve_time": solution.get_solve_time(),
        "best_bound": lb,
        "optimal": str(solution.get_solve_status()).upper() == "OPTIMAL",
        "lower_bound": lb,
        "upper_bound": ub,
    }
