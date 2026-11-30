
from docplex.mp.model import Model

from core.graph import Graph, cbmp_preprocess


def solve_cbmp_mip(n, edges, time_limit=None, symmetry_breaking=True, preprocessing=None):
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

    mdl = Model(name="CBMP_CPLEX_MIP")
    mdl.set_log_output(None)

    x = mdl.binary_var_matrix( keys1=range(n), keys2=range(n), name="x")

    for v in range(n):
        mdl.add( mdl.sum(x[v, i] for i in range(n) ) == 1)

    for i in range(n):
        mdl.add( mdl.sum(x[v, i] for v in range(n) ) == 1)

    p = mdl.integer_var_list(n, lb=0, ub=n - 1, name="p")

    for v in range(n):
        mdl.add( p[v] == mdl.sum(i * x[v, i] for i in range(n)))

    if symmetry_breaking and n >= 1:
        mdl.add(x[anchor0, 0] == 1)
        if anchor1 is not None:
            mdl.add(mdl.sum(i * x[anchor1, i] for i in range(n)) <= n // 2)

    B = mdl.integer_var(lb=lb, ub=ub, name="cyclic_bandwidth" )

    q = {}
    d = {}
    abs_sign = {}
    min_choice = {}

    for k, (u, v) in enumerate(edges):

        delta = p[u] - p[v]

        q[k] = mdl.integer_var(
            lb=0,
            ub=n - 1,
            name=f"abs_dist_{k}"
        )

        abs_sign[k] = mdl.binary_var(
            name=f"abs_sign_{k}"
        )

        mdl.add_indicator(
            abs_sign[k],
            delta >= 0
        )

        mdl.add_indicator(
            abs_sign[k],
            q[k] == delta
        )

        mdl.add_indicator(
            abs_sign[k],
            delta <= 0,
            active_value=0
        )

        mdl.add_indicator(
            abs_sign[k],
            q[k] == -delta,
            active_value=0
        )

        d[k] = mdl.integer_var(
            lb=0,
            ub=n // 2,
            name=f"cyclic_dist_{k}"
        )

        min_choice[k] = mdl.binary_var(
            name=f"min_choice_{k}"
        )

        mdl.add_indicator(
            min_choice[k],
            q[k] <= n - q[k]
        )

        mdl.add_indicator(
            min_choice[k],
            d[k] == q[k]
        )

        mdl.add_indicator(
            min_choice[k],
            n - q[k] <= q[k],
            active_value=0
        )

        mdl.add_indicator(
            min_choice[k],
            d[k] == n - q[k],
            active_value=0
        )

        mdl.add(B >= d[k])

    mdl.minimize(B)
    if time_limit is not None:
        mdl.parameters.timelimit = time_limit

    solution = mdl.solve(log_output=None)
    if solution is None:
        return {
            "status": str(mdl.solve_details.status),
            "objective": None,
            "positions": None,
            "solve_time": mdl.solve_details.time,
            "best_bound": None, "optimal": False,
            "lower_bound": lb, "upper_bound": ub,
        }

    positions = [
        int(round(solution.get_value(p[v])))
        for v in range(n)
    ]

    objective = int(round(solution.get_value(B)))

    return {
        "status": str(mdl.solve_details.status),
        "objective": objective,
        "positions": positions,
        "solve_time": mdl.solve_details.time,
        "best_bound": lb,
        "optimal": str(mdl.solve_details.status).upper() == "OPTIMAL",
        "lower_bound": lb,
        "upper_bound": ub,
    }
