# Linear Programming Solver

A small desktop app for entering and solving linear programming models. Build an objective from numeric coefficients, add constraints and bounds, and view the generated model and solution. Two variable models also get a plot of the real constraint lines and feasible region.

## Install and run

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## Using the app

Choose the number of variables, enter one objective coefficient per variable, add as many constraints as needed, and set each variable's lower and optional upper bound. Leave both bound fields blank for an unrestricted variable. Press **Solve**. Click **Load Print Shop Example** to load the included three product example.

The solver supports `<=`, `>=`, and equality constraints. SciPy's `linprog` minimizes internally, so maximization objectives and greater-than constraints are converted before solving. Results include constraint usage, slack for `<=` constraints, and binding status. Plotting is provided for two-variable models; models with more variables still solve numerically.
