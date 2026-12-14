"""Small, readable helpers for building and solving linear programs."""

from scipy.optimize import linprog #type:ignore


def solve_linear_program(objective, direction, constraints, bounds):
    """Solve an LP. Constraints are dictionaries with coefficients/operator/rhs."""
    minimize_coefficients = list(objective)
    if direction == "Maximize":
        minimize_coefficients = [-value for value in objective]

    less_equal_rows = []
    less_equal_rhs = []
    equal_rows = []
    equal_rhs = []

    for constraint in constraints:
        coefficients = list(constraint["coefficients"])
        operator = constraint["operator"]
        rhs = constraint["rhs"]
        if operator in ("<", "<="):
            if operator == "<":
                rhs -= 1e-9 * max(1.0, abs(rhs))
            less_equal_rows.append(coefficients)
            less_equal_rhs.append(rhs)
        elif operator in (">", ">="):
            if operator == ">":
                rhs += 1e-9 * max(1.0, abs(rhs))
            # linprog accepts <= rows, so reverse both sides.
            less_equal_rows.append([-value for value in coefficients])
            less_equal_rhs.append(-rhs)
        else:
            equal_rows.append(coefficients)
            equal_rhs.append(rhs)

    result = linprog(
        minimize_coefficients,
        A_ub=less_equal_rows or None,
        b_ub=less_equal_rhs or None,
        A_eq=equal_rows or None,
        b_eq=equal_rhs or None,
        bounds=bounds,
        method="highs",
    )
    if result.success:
        objective_value = sum(a * x for a, x in zip(objective, result.x))
        return {"status": "optimal", "message": result.message,
                "variables": result.x.tolist(), "objective": objective_value}
    if result.status == 2:
        status = "infeasible"
    elif result.status == 3:
        status = "unbounded"
    else:
        status = "error"
    return {"status": status, "message": result.message}
