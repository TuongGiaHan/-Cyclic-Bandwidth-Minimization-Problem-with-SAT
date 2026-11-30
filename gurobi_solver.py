
import gurobipy as gp
from gurobipy import GRB

from core.graph import Graph, cbmp_preprocess


def solve_cbmp_gurobi(
    n,
    edges,
    time_limit=None,
    symmetry_breaking=True,
    preprocessing=None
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

    mdl = gp.Model("CBMP_GUROBI")
    mdl.Params.OutputFlag = 0

    if time_limit is not None:
        mdl.Params.TimeLimit = time_limit

    x = mdl.addVars(
        range(n),
        range(n),
        vtype=GRB.BINARY,
        name="x"
    )

    for v in range(n):
        mdl.addConstr(
            gp.quicksum(x[v, i] for i in range(n)) == 1,
            name=f"vertex_assignment_{v}"
        )

    for i in range(n):
        mdl.addConstr(
            gp.quicksum(x[v, i] for v in range(n)) == 1,
            name=f"position_assignment_{i}"
        )

    p = mdl.addVars(
        range(n),
        lb=0,
        ub=n - 1,
        vtype=GRB.INTEGER,
        name="p"
    )

    for v in range(n):
        mdl.addConstr(
            p[v] == gp.quicksum(i * x[v, i] for i in range(n)),
            name=f"position_link_{v}"
        )

    if symmetry_breaking and n >= 1:
        mdl.addConstr(
            x[anchor0, 0] == 1,
            name="rotation_symmetry"
        )
        if anchor1 is not None:
            mdl.addConstr(gp.quicksum(i * x[anchor1, i] for i in range(n)) <= n // 2,
                          name="reflection_symmetry")

    B = mdl.addVar(
        lb=lb,
        ub=ub,
        vtype=GRB.INTEGER,
        name="cyclic_bandwidth"
    )

    delta = {}
    q = {}
    r = {}
    d = {}

    for k, (u, v) in enumerate(edges):

        delta[k] = mdl.addVar(
            lb=-(n - 1),
            ub=n - 1,
            vtype=GRB.INTEGER,
            name=f"delta_{k}"
        )

        mdl.addConstr(
            delta[k] == p[u] - p[v],
            name=f"delta_link_{k}"
        )

        q[k] = mdl.addVar(
            lb=0,
            ub=n - 1,
            vtype=GRB.INTEGER,
            name=f"abs_dist_{k}"
        )

        mdl.addGenConstrAbs(
            q[k],
            delta[k],
            name=f"absolute_distance_{k}"
        )

        r[k] = mdl.addVar(
            lb=1,
            ub=n,
            vtype=GRB.INTEGER,
            name=f"reverse_dist_{k}"
        )

        mdl.addConstr(
            r[k] == n - q[k],
            name=f"reverse_distance_link_{k}"
        )

        d[k] = mdl.addVar(
            lb=0,
            ub=n // 2,
            vtype=GRB.INTEGER,
            name=f"cyclic_dist_{k}"
        )

        mdl.addGenConstrMin(
            d[k],
            [q[k], r[k]],
            name=f"cyclic_min_{k}"
        )

        mdl.addConstr(
            B >= d[k],
            name=f"bandwidth_edge_{k}"
        )

    mdl.setObjective(B, GRB.MINIMIZE)
    mdl.optimize()
    status_code = mdl.Status

    status_map = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INTERRUPTED: "INTERRUPTED",
    }

    status = status_map.get(status_code, f"STATUS_{status_code}")

    if mdl.SolCount > 0:

        positions = [
            int(round(p[v].X))
            for v in range(n)
        ]

        objective = int(round(B.X))

        best_bound = mdl.ObjBound

        optimal = (status_code == GRB.OPTIMAL)

    else:
        positions = None
        objective = None
        best_bound = None
        optimal = False

    return {
        "status": status,
        "objective": objective,
        "positions": positions,
        "solve_time": mdl.Runtime,
        "best_bound": best_bound,
        "optimal": optimal,
        "lower_bound": lb,
        "upper_bound": ub,
    }
