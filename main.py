"""Tkinter interface for a beginner-friendly linear programming solver."""

import math
import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from solver import solve_linear_program
from visualization import create_three_variable_plot, create_two_variable_plot


def format_number(value):
    if abs(value - round(value)) < 1e-8:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def format_expression(coefficients):
    terms = []
    for index, coefficient in enumerate(coefficients):
        if abs(coefficient) < 1e-12:
            continue
        variable = f"X{index + 1}"
        magnitude = abs(coefficient)
        term = variable if abs(magnitude - 1) < 1e-12 else f"{format_number(magnitude)}{variable}"
        if not terms:
            terms.append(("-" if coefficient < 0 else "") + term)
        else:
            terms.append((" - " if coefficient < 0 else " + ") + term)
    return "".join(terms) or "0"


def format_constraint_details(constraints, variables):
    """Calculate resource use and report slack, surplus, and binding status."""
    lines = []
    for index, constraint in enumerate(constraints, start=1):
        # Pair each coefficient with its matching variable value and add the
        # products. This is the left-hand side of the entered constraint.
        used = sum(coefficient * variable
                   for coefficient, variable in zip(constraint["coefficients"], variables))
        rhs = constraint["rhs"]
        tolerance = 1e-7 * max(1, abs(rhs))
        operator = constraint["operator"]
        detail = f"{index}. Used {format_number(used)} {operator} {format_number(rhs)}"

        if operator in ("<", "<="):
            slack = rhs - used
            binding = abs(slack) <= tolerance
            detail += f"; slack = {format_number(slack)}"
        elif operator in (">", ">="):
            surplus = used - rhs
            binding = abs(surplus) <= tolerance
            detail += f"; surplus = {format_number(surplus)}"
        else:
            satisfied = abs(used - rhs) <= tolerance
            binding = satisfied
            detail += "; " + ("satisfied" if satisfied else "not satisfied")

        detail += "; " + ("binding" if binding else "non-binding")
        lines.append(detail)
    return lines


class SolverWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Linear Programming Solver")
        self.root.geometry("1120x820")
        self.root.minsize(900, 650)
        self.variable_count = tk.IntVar(value=2)
        self.direction = tk.StringVar(value="Maximize")
        self.objective_entries = []
        self.constraint_rows = []
        self.bound_rows = []
        self.graph_window = None
        self.graph_canvas = None
        self.graph_toolbar = None
        self.graph_figure = None
        self.graph_area = None

        style = ttk.Style()
        style.configure("Title.TLabel", font=("TkDefaultFont", 17, "bold"))
        style.configure("Section.TLabelframe.Label", font=("TkDefaultFont", 11, "bold"))

        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(0, weight=1)
        scroll_canvas = tk.Canvas(root, highlightthickness=0)
        scroll_bar = ttk.Scrollbar(root, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scroll_bar.set)
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scroll_bar.grid(row=0, column=1, sticky="ns")
        outer = ttk.Frame(scroll_canvas, padding=14)
        content_window = scroll_canvas.create_window((0, 0), window=outer, anchor="nw")
        outer.bind("<Configure>", lambda _event: scroll_canvas.configure(
            scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda event: scroll_canvas.itemconfigure(
            content_window, width=event.width))

        # Bind the mouse wheel only while the pointer is over the main form.
        def bind_mouse_wheel(_event):
            scroll_canvas.bind_all("<MouseWheel>", lambda event: scroll_canvas.yview_scroll(
                int(-event.delta / 120), "units"))
            scroll_canvas.bind_all("<Button-4>", lambda _event: scroll_canvas.yview_scroll(-1, "units"))
            scroll_canvas.bind_all("<Button-5>", lambda _event: scroll_canvas.yview_scroll(1, "units"))

        def unbind_mouse_wheel(_event):
            scroll_canvas.unbind_all("<MouseWheel>")
            scroll_canvas.unbind_all("<Button-4>")
            scroll_canvas.unbind_all("<Button-5>")

        scroll_canvas.bind("<Enter>", bind_mouse_wheel)
        scroll_canvas.bind("<Leave>", unbind_mouse_wheel)
        ttk.Label(outer, text="Linear Programming Solver", style="Title.TLabel").pack(anchor="center")
        ttk.Label(outer, text="Enter coefficients and constraints, then solve the model.").pack(anchor="center", pady=(2, 12))

        settings = ttk.Frame(outer)
        settings.pack(fill="x", pady=(0, 8))
        ttk.Label(settings, text="Decision variables:").pack(side="left")
        count_box = ttk.Spinbox(settings, from_=1, to=10, width=5, textvariable=self.variable_count,
                                command=self.rebuild_variables)
        count_box.pack(side="left", padx=(6, 16))
        count_box.bind("<Return>", lambda _event: self.rebuild_variables())
        count_box.bind("<FocusOut>", lambda _event: self.rebuild_variables())
        count_box.bind("<KeyRelease>", lambda _event: self.rebuild_variables())
        ttk.Button(settings, text="Load Print Shop Example", command=self.load_example).pack(side="right")

        self.objective_frame = ttk.LabelFrame(outer, text="Objective Function", style="Section.TLabelframe", padding=10)
        self.objective_frame.pack(fill="x", pady=6)
        self.constraint_frame = ttk.LabelFrame(outer, text="Constraints", style="Section.TLabelframe", padding=10)
        self.constraint_frame.pack(fill="x", pady=6)
        self.bounds_frame = ttk.LabelFrame(outer, text="Variable Bounds", style="Section.TLabelframe", padding=10)
        self.bounds_frame.pack(fill="x", pady=6)

        actions = ttk.Frame(outer)
        actions.pack(anchor="center", pady=8)
        ttk.Button(actions, text="Add Constraint", command=self.add_constraint).pack(side="left", padx=6)
        ttk.Button(actions, text="Solve", command=self.solve).pack(side="left", padx=6)

        lower = ttk.Frame(outer)
        lower.pack(fill="both", expand=True, pady=(5, 0))
        model_section = ttk.LabelFrame(lower, text="Mathematical Model", style="Section.TLabelframe", padding=6)
        model_section.pack(fill="x", pady=(0, 7))
        self.model_text = tk.Text(model_section, height=8, wrap="word", font=("TkFixedFont", 10),
                                  relief="flat", padx=7, pady=5)
        self.model_text.pack(fill="x", expand=True)
        result_section = ttk.LabelFrame(lower, text="Results", style="Section.TLabelframe", padding=6)
        result_section.pack(fill="both", expand=True)
        self.result_text = tk.Text(result_section, height=10, wrap="word", font=("TkFixedFont", 10),
                                   relief="flat", padx=7, pady=5)
        self.result_text.pack(fill="both", expand=True)

        self.rebuild_variables()
        self.add_constraint()
        self.update_model()

    def rebuild_variables(self):
        # Snapshot every value before destroying or replacing any widgets.
        old_objective = [entry.get() for entry in self.objective_entries]
        old_bounds = [(low.get(), high.get()) for low, high in self.bound_rows]
        old_constraints = []
        for row in self.constraint_rows:
            old_constraints.append({
                "frame": row["frame"],
                "coefficients": [entry.get() for entry in row["coefficients"]],
                "operator": row["operator"].get(),
                "rhs": row["rhs"].get(),
            })

        try:
            count = max(1, min(10, int(self.variable_count.get())))
        except (ValueError, tk.TclError):
            count = 2
            self.variable_count.set(count)
        self.variable_count.set(count)
        for widget in self.objective_frame.winfo_children():
            widget.destroy()
        for widget in self.bounds_frame.winfo_children():
            widget.destroy()
        self.objective_entries = []
        self.bound_rows = []
        line = ttk.Frame(self.objective_frame)
        line.pack(anchor="center")
        direction_box = ttk.Combobox(line, textvariable=self.direction, values=["Maximize", "Minimize"],
                                     state="readonly", width=10)
        direction_box.pack(side="left", padx=(0, 8))
        direction_box.bind("<<ComboboxSelected>>", lambda _event: self.update_model())
        ttk.Label(line, text="Z =").pack(side="left")
        for index in range(count):
            ttk.Label(line, text=f"X{index + 1} =").pack(side="left", padx=(8, 3))
            entry = ttk.Entry(line, width=8)
            entry.pack(side="left")
            if index < len(old_objective):
                entry.insert(0, old_objective[index])
            else:
                entry.insert(0, "0")
            entry.bind("<KeyRelease>", lambda _event: self.update_model())
            self.objective_entries.append(entry)
        ttk.Label(self.bounds_frame, text="Leave an upper bound blank for no limit. Leave both blank for an unrestricted variable.").pack(anchor="center", pady=(0, 6))
        for row_start in range(0, count, 4):
            line = ttk.Frame(self.bounds_frame)
            line.pack(anchor="center")
            for index in range(row_start, min(row_start + 4, count)):
                group = ttk.Frame(line, padding=(7, 2))
                group.pack(side="left", padx=5)
                ttk.Label(group, text=f"X{index + 1}").grid(row=0, column=0, columnspan=2, pady=(0, 2))
                ttk.Label(group, text="Lower").grid(row=1, column=0, padx=(0, 3), sticky="e")
                low = ttk.Entry(group, width=7)
                low.grid(row=1, column=1, padx=(0, 5))
                ttk.Label(group, text="Upper").grid(row=1, column=2, padx=(2, 3), sticky="e")
                high = ttk.Entry(group, width=7)
                high.grid(row=1, column=3)
                if index < len(old_bounds):
                    low.insert(0, old_bounds[index][0])
                    high.insert(0, old_bounds[index][1])
                else:
                    low.insert(0, "0")
                low.bind("<KeyRelease>", lambda _event: self.update_model())
                high.bind("<KeyRelease>", lambda _event: self.update_model())
                self.bound_rows.append((low, high))
        # Keep existing rows but resize their coefficient fields to match.
        existing = old_constraints
        self.constraint_rows = []
        # Keep each row frame and rebuild its fields from the saved values.
        for saved_row in existing:
            row = {
                "frame": saved_row["frame"],
                "coefficients": [],
                "operator_value": saved_row["operator"],
                "rhs_value": saved_row["rhs"],
            }
            for widget in row["frame"].winfo_children():
                widget.destroy()
            self.fill_constraint_row(row, saved_row["coefficients"])
            self.constraint_rows.append(row)
        self.update_model()

    def fill_constraint_row(self, row, previous_values=None):
        frame = row["frame"]
        count = self.variable_count.get()
        fields = ttk.Frame(frame)
        fields.pack(anchor="center", pady=2)
        for index in range(count):
            ttk.Label(fields, text=f"X{index + 1}").pack(side="left", padx=(5, 2))
            entry = ttk.Entry(fields, width=7)
            entry.pack(side="left", padx=(0, 5))
            entry.insert(0, previous_values[index] if previous_values and index < len(previous_values) else "0")
            entry.bind("<KeyRelease>", lambda _event: self.update_model())
            row["coefficients"].append(entry)
        row["operator"] = ttk.Combobox(fields, values=["<", "<=", ">", ">=", "="], state="readonly", width=4)
        row["operator"].set(row.get("operator_value", "<="))
        row["operator"].pack(side="left", padx=4)
        row["operator"].bind("<<ComboboxSelected>>", lambda _event: self.update_model())
        ttk.Label(fields, text="RHS").pack(side="left", padx=(8, 3))
        row["rhs"] = ttk.Entry(fields, width=8)
        row["rhs"].insert(0, row.get("rhs_value", "0"))
        row["rhs"].pack(side="left", padx=2)
        row["rhs"].bind("<KeyRelease>", lambda _event: self.update_model())
        ttk.Button(fields, text="Remove", command=lambda: self.remove_constraint(row)).pack(side="left", padx=(8, 3))

    def add_constraint(self, coefficients=None, operator="<=", rhs="0"):
        frame = ttk.Frame(self.constraint_frame)
        frame.pack(fill="x", pady=2)
        row = {"frame": frame, "coefficients": [], "operator_value": operator, "rhs_value": str(rhs)}
        self.fill_constraint_row(row, coefficients)
        self.constraint_rows.append(row)
        self.update_model()

    def remove_constraint(self, row):
        if row in self.constraint_rows:
            self.constraint_rows.remove(row)
            row["frame"].destroy()
            self.update_model()

    def read_model(self):
        def read_number(text, description):
            try:
                value = float(text)
            except ValueError:
                raise ValueError(f"{description} must contain a number.")
            if not math.isfinite(value):
                raise ValueError(f"{description} must be a finite number.")
            return value

        objective = []
        for index, entry in enumerate(self.objective_entries, start=1):
            objective.append(read_number(entry.get().strip(), f"Objective coefficient for X{index}"))
        constraints = []
        for row_index, row in enumerate(self.constraint_rows, start=1):
            coefficients = []
            for variable_index, entry in enumerate(row["coefficients"], start=1):
                coefficients.append(read_number(entry.get().strip(),
                                                f"Constraint {row_index}, coefficient for X{variable_index}"))
            operator = row["operator"].get().strip()
            if operator not in ("<", "<=", ">", ">=", "="):
                raise ValueError(f"Choose <, <=, >, >=, or = for constraint {row_index}.")
            rhs = read_number(row["rhs"].get().strip(), f"Right-hand side for constraint {row_index}")
            constraints.append({"coefficients": coefficients, "operator": operator, "rhs": rhs})
        bounds = []
        for index, (low_entry, high_entry) in enumerate(self.bound_rows, start=1):
            low_text, high_text = low_entry.get().strip(), high_entry.get().strip()
            low = read_number(low_text, f"Lower bound for X{index}") if low_text else None
            high = read_number(high_text, f"Upper bound for X{index}") if high_text else None
            if low is not None and high is not None and low > high:
                raise ValueError("A lower bound cannot be greater than its upper bound.")
            bounds.append((low, high))
        return objective, constraints, bounds

    def update_model(self):
        if not hasattr(self, "model_text"):
            return
        lines = [f"{self.direction.get()}:"]
        try:
            objective = [float(entry.get()) for entry in self.objective_entries]
            if not all(math.isfinite(value) for value in objective):
                raise ValueError("Objective coefficients must be finite numbers.")
            lines[0] += " Z = " + format_expression(objective)
            lines.append("\nSubject to:")
            for row in self.constraint_rows:
                coefficients = [float(entry.get()) for entry in row["coefficients"]]
                rhs = float(row["rhs"].get())
                if not all(math.isfinite(value) for value in coefficients) or not math.isfinite(rhs):
                    raise ValueError("Constraint values must be finite numbers.")
                operator = row["operator"].get()
                lines.append(f"{format_expression(coefficients)} {operator} {format_number(rhs)}")
            bound_text = []
            for index, (low_entry, high_entry) in enumerate(self.bound_rows):
                low, high = low_entry.get().strip(), high_entry.get().strip()
                name = f"X{index + 1}"
                if low and high:
                    bound_text.append(f"{low} <= {name} <= {high}")
                elif low:
                    bound_text.append(f"{name} >= {low}")
                elif high:
                    bound_text.append(f"{name} <= {high}")
                else:
                    bound_text.append(f"{name} unrestricted")
            lines.append("\nBounds:\n" + "\n".join(bound_text))
        except (ValueError, tk.TclError):
            lines.append("\nComplete the numeric fields to preview the mathematical model.")
        self.model_text.delete("1.0", "end")
        self.model_text.insert("1.0", "\n".join(lines))

    def load_example(self):
        self.variable_count.set(3)
        self.rebuild_variables()
        for entry, value in zip(self.objective_entries, [95, 60, 90]):
            entry.delete(0, "end")
            entry.insert(0, str(value))
        while self.constraint_rows:
            row = self.constraint_rows.pop()
            row["frame"].destroy()
        self.add_constraint([2, 1, 2], "<=", 205)
        self.add_constraint([2, 4, 2], "<=", 620)
        self.add_constraint([3, 4, 3], "<=", 510)
        self.add_constraint([0, 1, 0], ">=", 12)
        for low, high in self.bound_rows:
            low.delete(0, "end")
            low.insert(0, "0")
            high.delete(0, "end")
        self.direction.set("Maximize")
        self.update_model()

    def solve(self):
        self.update_model()
        try:
            objective, constraints, bounds = self.read_model()
            if not objective or not any(abs(value) > 1e-12 for value in objective):
                raise ValueError("Enter at least one non-zero objective coefficient.")
            result = solve_linear_program(objective, self.direction.get(), constraints, bounds)
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Invalid input", f"Please check the model fields.\n\n{error}")
            self.clear_plot()
            return

        self.result_text.delete("1.0", "end")
        if result["status"] != "optimal":
            labels = {"infeasible": "The problem is infeasible.", "unbounded": "The problem is unbounded.",
                      "error": "The solver could not find a solution."}
            self.result_text.insert("1.0", labels.get(result["status"], "The solver could not find a solution.") + "\n" + result["message"])
            self.clear_plot()
            return

        variables = result["variables"]
        output = ["Optimal Solution", ""]
        output.extend(f"X{index + 1} = {format_number(value)}" for index, value in enumerate(variables))
        output += ["", f"{self.direction.get()} objective value: Z = {format_number(result['objective'])}", "", "Constraint details:"]
        output.extend(format_constraint_details(constraints, variables))
        self.result_text.insert("1.0", "\n".join(output))
        if len(variables) == 2:
            self.show_plot(objective, constraints, bounds, variables)
        elif len(variables) == 3:
            self.show_three_variable_plot(constraints, bounds, variables)
        else:
            self.clear_plot()
            if len(variables) > 3:
                self.result_text.insert("end", "\n\nGraphical visualization is not available for more than three variables.")

    def clear_plot(self):
        """Close the graph window when the latest model has no valid plot."""
        if self.graph_figure is not None:
            self.graph_figure.clear()
        self.graph_figure = None
        self.graph_canvas = None
        self.graph_toolbar = None
        self.graph_area = None
        if self.graph_window is not None:
            window = self.graph_window
            self.graph_window = None
            if window.winfo_exists():
                window.destroy()

    def show_plot(self, objective, constraints, bounds, solution):
        figure = create_two_variable_plot(objective, self.direction.get(), constraints, bounds, solution)
        self.show_graph_window(figure)

    def show_three_variable_plot(self, constraints, bounds, solution):
        figure = create_three_variable_plot(self.direction.get(), constraints, bounds, solution)
        self.show_graph_window(figure)

    def show_graph_window(self, figure):
        """Create or refresh one separate, resizable graph window."""
        if self.graph_window is None or not self.graph_window.winfo_exists():
            self.graph_window = tk.Toplevel(self.root)
            self.graph_window.title("Optimization Graph")
            self.graph_window.geometry("820x660")
            self.graph_window.minsize(600, 480)
            self.graph_window.protocol("WM_DELETE_WINDOW", self.clear_plot)

        # Replace the old canvas and toolbar instead of opening duplicate windows.
        if self.graph_area is not None:
            self.graph_area.destroy()
        if self.graph_figure is not None:
            self.graph_figure.clear()

        graph_area = ttk.Frame(self.graph_window, padding=6)
        graph_area.pack(fill="both", expand=True)
        self.graph_area = graph_area
        self.graph_figure = figure
        self.graph_canvas = FigureCanvasTkAgg(figure, master=graph_area)
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.graph_toolbar = NavigationToolbar2Tk(self.graph_canvas, graph_area, pack_toolbar=False)
        self.graph_toolbar.update()
        self.graph_toolbar.pack(side="bottom", fill="x")
        self.graph_window.lift()


def main():
    root = tk.Tk()
    SolverWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
