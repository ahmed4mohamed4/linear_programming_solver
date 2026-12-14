"""Plots for two-variable linear programs."""

import numpy as np
from matplotlib.figure import Figure


def create_two_variable_plot(objective, direction, constraints, bounds, solution):
    """Return a Matplotlib figure with actual constraints and feasible points."""
    figure = Figure(figsize=(6.2, 4.5), dpi=100)
    axis = figure.add_subplot(111)
    x_upper = 10.0
    y_upper = 10.0
    for variable_bounds in bounds:
        if variable_bounds[1] is not None:
            x_upper = max(x_upper, variable_bounds[1])
    # Set practical plot limits from RHS/coefficient ratios and solution.
    for constraint in constraints:
        for index, coefficient in enumerate(constraint["coefficients"]):
            if coefficient > 0 and constraint["rhs"] > 0:
                limit = constraint["rhs"] / coefficient
                if index == 0:
                    x_upper = max(x_upper, limit)
                else:
                    y_upper = max(y_upper, limit)
    if solution:
        x_upper = max(x_upper, solution[0] * 1.15)
        y_upper = max(y_upper, solution[1] * 1.15)
    x_upper = min(max(x_upper * 1.1, 10), 10000)
    y_upper = min(max(y_upper * 1.1, 10), 10000)
    x_values = np.linspace(0, x_upper, 250)
    y_values = np.linspace(0, y_upper, 250)
    grid_x, grid_y = np.meshgrid(x_values, y_values)
    feasible = np.ones(grid_x.shape, dtype=bool)

    for number, constraint in enumerate(constraints, start=1):
        a, b = constraint["coefficients"]
        rhs = constraint["rhs"]
        operator = constraint["operator"]
        left = a * grid_x + b * grid_y
        if operator in ("<", "<="):
            feasible &= left <= rhs + 1e-9
        elif operator in (">", ">="):
            feasible &= left >= rhs - 1e-9
        else:
            feasible &= np.abs(left - rhs) <= max(abs(rhs) * 0.015, 0.03)
        if abs(b) > 1e-12:
            line_y = (rhs - a * x_values) / b
            axis.plot(x_values, line_y, label=f"Constraint {number}")
        elif abs(a) > 1e-12:
            axis.axvline(rhs / a, label=f"Constraint {number}")

    if feasible.any():
        axis.contourf(grid_x, grid_y, feasible.astype(int), levels=[0.5, 1.5],
                      colors=["#b9e5cb"], alpha=0.65)
    if solution:
        axis.scatter([solution[0]], [solution[1]], color="#c0392b", s=55,
                     label="Optimal solution", zorder=5)
    axis.set_xlim(0, x_upper)
    axis.set_ylim(0, y_upper)
    axis.set_xlabel("X1")
    axis.set_ylabel("X2")
    axis.set_title(f"Feasible region ({direction.lower()})")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    return figure


def create_three_variable_plot(direction, constraints, bounds, solution):
    """Return a 3D figure with constraint planes and sampled feasible points."""
    figure = Figure(figsize=(6.4, 4.8), dpi=100)
    axis = figure.add_subplot(111, projection="3d")

    # Pick useful plot limits from the bounds, constraints, and solution.
    lower_limits = []
    upper_limits = []
    for index in range(3):
        lower, upper = bounds[index]
        if lower is None:
            lower = min(0.0, solution[index] - max(abs(solution[index]) * 0.5, 5.0))
        if upper is None:
            upper = max(10.0, solution[index] * 1.15)
            for constraint in constraints:
                coefficient = constraint["coefficients"][index]
                if coefficient > 0 and constraint["rhs"] > 0:
                    upper = max(upper, constraint["rhs"] / coefficient)
            upper = max(upper, solution[index] * 1.15)
            upper *= 1.1
        upper = max(upper, lower + 1.0)
        if lower == upper:
            upper = lower + 1.0
        lower_limits.append(lower)
        upper_limits.append(upper)

    # Sample the box and show the points that satisfy all constraints and bounds.
    grid_size = 22
    x_values = np.linspace(lower_limits[0], upper_limits[0], grid_size)
    y_values = np.linspace(lower_limits[1], upper_limits[1], grid_size)
    z_values = np.linspace(lower_limits[2], upper_limits[2], grid_size)
    grid_x, grid_y, grid_z = np.meshgrid(x_values, y_values, z_values, indexing="ij")
    feasible = np.ones(grid_x.shape, dtype=bool)
    for constraint in constraints:
        a, b, c = constraint["coefficients"]
        left = a * grid_x + b * grid_y + c * grid_z
        rhs = constraint["rhs"]
        if constraint["operator"] in ("<", "<="):
            feasible &= left <= rhs + 1e-9
        elif constraint["operator"] in (">", ">="):
            feasible &= left >= rhs - 1e-9
        else:
            feasible &= np.abs(left - rhs) <= max(abs(rhs) * 0.025, 0.05)
    for index, (lower, upper) in enumerate(bounds):
        variable_grid = [grid_x, grid_y, grid_z][index]
        if lower is not None:
            feasible &= variable_grid >= lower - 1e-9
        if upper is not None:
            feasible &= variable_grid <= upper + 1e-9
    if feasible.any():
        axis.scatter(grid_x[feasible], grid_y[feasible], grid_z[feasible],
                     color="#7bc99a", alpha=0.10, s=5, label="Feasible region")

    # Draw each real constraint as a plane, solving for the coefficient
    # with the largest magnitude so vertical planes are handled too.
    plane_colors = ["#377eb8", "#e41a1c", "#984ea3", "#ff7f00", "#4daf4a", "#a65628"]
    for number, constraint in enumerate(constraints, start=1):
        coefficients = constraint["coefficients"]
        solved_axis = max(range(3), key=lambda index: abs(coefficients[index]))
        if abs(coefficients[solved_axis]) < 1e-12:
            continue
        other_axes = [index for index in range(3) if index != solved_axis]
        first = np.linspace(lower_limits[other_axes[0]], upper_limits[other_axes[0]], 24)
        second = np.linspace(lower_limits[other_axes[1]], upper_limits[other_axes[1]], 24)
        first_grid, second_grid = np.meshgrid(first, second)
        coordinate_grids = [None, None, None]
        coordinate_grids[other_axes[0]] = first_grid
        coordinate_grids[other_axes[1]] = second_grid
        solved_values = (constraint["rhs"]
                         - coefficients[other_axes[0]] * first_grid
                         - coefficients[other_axes[1]] * second_grid) / coefficients[solved_axis]
        coordinate_grids[solved_axis] = solved_values
        visible = ((solved_values >= lower_limits[solved_axis])
                   & (solved_values <= upper_limits[solved_axis]))
        plane_coordinates = [np.where(visible, values, np.nan) for values in coordinate_grids]
        axis.plot_surface(*plane_coordinates, color=plane_colors[(number - 1) % len(plane_colors)],
                          alpha=0.22, linewidth=0, shade=False)
        # Add a proxy line so every plane appears in the legend.
        axis.plot([], [], [], color=plane_colors[(number - 1) % len(plane_colors)],
                  label=f"Constraint {number} {constraint['operator']}")

    axis.scatter([solution[0]], [solution[1]], [solution[2]], color="#c0392b",
                 edgecolors="black", s=75, label="Optimal solution", depthshade=False)
    axis.text(solution[0], solution[1], solution[2],
              f"  ({solution[0]:.4g}, {solution[1]:.4g}, {solution[2]:.4g})",
              color="#7b241c")
    axis.set_xlim(lower_limits[0], upper_limits[0])
    axis.set_ylim(lower_limits[1], upper_limits[1])
    axis.set_zlim(lower_limits[2], upper_limits[2])
    axis.set_xlabel("X1", labelpad=7)
    axis.set_ylabel("X2", labelpad=7)
    axis.set_zlabel("X3", labelpad=7)
    axis.set_title(f"Feasible region ({direction.lower()})", pad=12)
    axis.legend(loc="upper left", fontsize=7)
    figure.tight_layout()
    return figure
