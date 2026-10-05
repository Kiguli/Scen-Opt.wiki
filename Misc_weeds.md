# `Miscellaneous.py`, `parsing.py` and `mosek_solve.py`

**Sources:** [`src/Miscellaneous.py`](https://github.com/Kiguli/Scen-Opt/blob/master/src/Miscellaneous.py) · [`src/parsing.py`](https://github.com/Kiguli/Scen-Opt/blob/master/src/parsing.py) · [`src/mosek_solve.py`](https://github.com/Kiguli/Scen-Opt/blob/master/src/mosek_solve.py)

These modules contain the helpers that the three solvers ([LP](LP_weeds), [QP](QP_weeds), [SDP](SDP_weeds)) and the web interface depend on:

- the **support-list and complexity** computation (`get_support` and its helpers), which produces the $k$ passed to [`quantify_risk`](Risk_weeds);
- **solver discovery** for the web interface's dropdown;
- **file loading**;
- the **safe expression parser** that turns strings such as `"delta[0]*delta[2]"` into functions of $\delta$;
- the **MOSEK subprocess** entry point.

**Contents**

- `Miscellaneous.py`: [`SOLVER_CAPABILITIES`](#solver_capabilities) · [`get_solvers`](#get_solvers) · [`get_norm_types`](#get_norm_types) · [`load_file`](#load_file) · [`get_support`](#get_support) · [`test_support`](#test_support) · [`_is_slack`](#_is_slack) · [`_prune`](#_prune)
- `parsing.py`: [Expression syntax](#expression-syntax) · [`safe_eval`](#safe_eval) · [`generate_matrix_function`](#generate_matrix_function) · [`generate_matrix`](#generate_matrix) · [`generate_tensor_function`](#generate_tensor_function) · [`generate_tensor`](#generate_tensor) · [`generate_numeric_A_b`](#generate_numeric_a_b) · [`generate_numeric_F`](#generate_numeric_f)
- [`mosek_solve.py`](#mosek_solvepy) · [Example](#example)

---

# `Miscellaneous.py`

## `SOLVER_CAPABILITIES`

`SOLVER_CAPABILITIES` is a module-level `dict` that maps a CVXPY solver name to the Scen-Opt program types it is offered for. It is written by hand and is **not** checked against CVXPY. The third column below shows which cones CVXPY 1.7.2's interface to each solver accepts (taken from `SOLVER_MAP_CONIC` and `SOLVER_MAP_QP`).

| Solver | `SOLVER_CAPABILITIES` | CVXPY 1.7.2 interface accepts | Practical consequence in Scen-Opt |
|---|---|---|---|
| `CLARABEL` | LP, QP, SDP | linear, SOC, exp, power, PSD, quadratic objective | All three program types (tested). `app.py` falls back to it when the form sends no solver. |
| `SCS` | LP, QP, SDP | linear, SOC, exp, power, PSD | All three program types (tested). |
| `MOSEK` | LP, QP, SDP | linear, SOC, PSD, exp, power | All three program types (needs a licence). |
| `CVXOPT` | LP, QP, SDP | linear, SOC, PSD | All three program types. |
| `ECOS` | LP, QP, SDP | linear, SOC, exp | **No PSD support**, so SDPs fail. |
| `GUROBI`, `CPLEX` | LP, QP, SDP | linear, SOC, quadratic objective | **No PSD support**, so SDPs fail. |
| `SCIP` | LP, QP, SDP | linear, SOC | **No PSD support**, so SDPs fail. |
| `SDPA` | SDP | linear, PSD | SDP only. |
| `OSQP` | QP | QP solver (linear constraints only) | Needs `norm_type` 1 or `"inf"`. Its duals were too inaccurate in tests (see [QP.py](QP_weeds#solver-compatibility)). |
| `SCIPY` | QP | linear only (LP) | Handles LPs only: it cannot solve QPs (tested), but it can solve the LPs when `norm_type` is 1 or `"inf"`. |
| `HIGHS` | LP, QP | linear, plus a QP interface | Needs `norm_type` 1 or `"inf"`. |
| `DAQP`, `PIQP`, `PROXQP` | LP, QP | QP solvers | Need `norm_type` 1 or `"inf"`. |
| `GLOP`, `GLPK`, `GLPK_MI` | LP | linear only | Need `norm_type` 1 or `"inf"`. |
| `CBC` | LP, QP | linear only | **No QP.** LPs need `norm_type` 1 or `"inf"`. |
| `QPALM` | LP, QP | not a CVXPY 1.7.2 solver | Never listed by `get_solvers`. |

Two things affect every row:

- **The norm term is always in the model.** Every model built by `solve_lp`, `solve_qp` and `solve_sdp` includes $\tau\lVert x-\bar x\rVert_p$ even when $\tau=0$. With the default `norm_type=2` this term adds a second-order cone, so an "LP" is only accepted by solvers that support SOC.
- **Unlisted solvers are offered for everything.** An installed solver that is missing from the table (for example `ECOS_BB`, `COPT`, `XPRESS`) is labelled `['LP', 'QP', 'SDP']` by `get_solvers`.

## `get_solvers`

```python
get_solvers() -> dict[str, list[str]]
```

This returns `{name: SOLVER_CAPABILITIES.get(name, ['LP', 'QP', 'SDP']) for name in cvxpy.installed_solvers()}`. Every solver installed in the current environment appears in the result. `app.py` passes the dict to the page template, which filters the solver dropdown by the active tab (LP, QP or SDP). In a test environment the result was `{'CLARABEL': ['LP', 'QP', 'SDP'], 'MOSEK': [...], 'OSQP': ['QP'], 'SCIPY': ['QP'], 'SCS': [...]}`.

## `get_norm_types`

```python
get_norm_types() -> list
```

This returns `[1, 2, "inf", "fro", "nuc"]`. Neither the solvers nor the web interface call it; only the tests do. Not every entry works with every solver:

| `norm_type` | `solve_lp` / `solve_qp` (`x` has shape `(n, 1)`) | `solve_sdp` (`x` has shape `(n,)`) |
|---|---|---|
| `1`, `2`, `"inf"` / `np.inf` | ✓ | ✓ |
| `"fro"` | ✓ (equals the 2-norm) | ✓ (equals the 2-norm) |
| `"nuc"` | ✓ (equals the 2-norm for one column) | ✗ `RuntimeError` |
| any other `p >= 1`, e.g. `3` | ✗ `RuntimeError: Unsupported matrix norm.` | ✓ |

## `load_file`

```python
load_file(file_path: str) -> numpy.ndarray | None
```

This reads a numeric data file, for example a scenario matrix, into a NumPy array. The format is chosen from the extension:

| Extension | Reader | Notes |
|---|---|---|
| `.csv` | `pd.read_csv(file_path, header=None).values` | The first row is data, not a header. |
| `.txt` | `np.loadtxt(file_path)` | Values must be separated by **whitespace**. A comma-separated `.txt` fails and returns `None`. |
| `.xlsx` | `pd.read_excel(file_path, engine='openpyxl', header=None).values` | |
| `.json` | `pd.read_json(file_path, orient='record').values` | `'record'` is not one of pandas' documented orients (`'records'` is). With pandas 2.3.2 the file is parsed as if no orient were given: both `[[1,2,3],[4,5,6]]` and `[{"a":1,"b":2}, ...]` load row by row. |

**Errors.** Every exception is caught. The function prints `Error: <message>` and returns `None`. This covers unsupported extensions, missing files and parse errors. The docstring says the function raises `ValueError`, but that exception is caught inside the function and never reaches the caller. The web interface does not use `load_file`; it has its own `parse_uploaded_file` in `app.py`, which also reads `.tsv`, `.npy`, `.npz`, `.mat`, `.xls` and `.parquet`.

## `get_support`

```python
get_support(constraints, non_risk_constraints, prob, objective,
            solver=None, threshold=1e-8, sol_tol=1e-6) -> tuple[int, list, bool]
```

This function finds a **support list** of a solved scenario program and returns its size, which is the complexity $k$. A support list is all the scenarios violated at the optimum, plus an irreducible subset of the active ones, chosen so that together they reproduce the optimum. It also returns a flag saying whether the instance might be **degenerate**. All three solvers call it right after their main solve. It works on any CVXPY problem whose scenario constraints are kept in a list with **one constraint object per scenario**.

### Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `constraints` | `list` of CVXPY constraints | required | The scenario constraints, one object per scenario. A vector or matrix constraint counts as **one** scenario. |
| `non_risk_constraints` | `list`/`tuple` of constraints, or a single constraint | required | Hard constraints. They are always included in re-solves and never counted. A single constraint is wrapped in a list. |
| `prob` | `cvxpy.Problem` | required | The problem, **already solved**. Only `prob.value` is read; it becomes the reference optimum. Duals and primal values are read from `constraints`, so call this straight after `prob.solve()`. |
| `objective` | `cvxpy.Minimize` | required | The same objective object that was used in `prob`. Every re-solve uses it. |
| `solver` | `str` or `None` | `None` | The solver for all re-solves. Use the same one as the main solve, so that optimal values can be compared. |
| `threshold` | `float` | `1e-8` | A constraint is a candidate if $\max \lvert \text{dual} \rvert$ is above this value. |
| `sol_tol` | `float` | `1e-6` | Relative tolerance for "the optimal value was reproduced". |

### Returns

| Name | Type | Meaning |
|---|---|---|
| `complexity` | `int` | `len(support)`. |
| `support` | `list` | The support list: a sublist of `constraints` (the same objects, in their original order). |
| `degeneracy` | `bool` | `True` when the support list is not certified to be unique, so the lower risk bound is not certified. See [below](#when-is-degeneracy-raised). |

**Raises** `ValueError("Error calculating support list! Perhaps try another solver?")` if the fallback path ends with a list that fails a final `test_support`.

### Algorithm

```text
ref       = {cost: prob.value, tol: sol_tol}
screened  = [c in constraints with dual_value not None and max|dual_value| > threshold]
spurious  = {c in screened : _is_slack(c)}           # read NOW, before any re-solve overwrites x

if test_support(objective, screened, hard, ref):      # do the screened scenarios reproduce the optimum?
    support   = _prune(objective, screened, hard, ref)
    removed   = screened \ support
    degeneracy = any(c not in spurious for c in removed)
else:                                                  # the screen failed: inaccurate duals or degenerate
    degeneracy = True
    support    = _prune(objective, constraints, hard, ref)
    if not test_support(objective, support, hard, ref):
        raise ValueError(...)
return len(support), support, degeneracy
```

The steps work as follows:

- **Dual screen.** A nonzero dual marks a constraint that is active or violated. Under relaxation, stationarity in $\zeta_i$ makes the duals of a violated scenario sum to $\rho$ (for an LMI, $\operatorname{tr} Z_i = \rho$), so violated scenarios pass the screen too. These screened constraints are the *support scenarios*.
- **Membership is decided by optimal value, not by $x$.** A scenario is of support exactly when removing it changes the optimal value. Removing a violated scenario changes the value by its penalty contribution. Removing an active support constraint changes it through the relaxation that the removal allows. Removing a redundant scenario leaves the value unchanged. Comparing values, rather than solution vectors, stays well defined when the optimizer is not unique.
- **Spurious screens.** Interior-point solvers often leave tiny nonzero duals on constraints that are strictly slack. These pass the screen and are then pruned. Such a removal says nothing about degeneracy, so it is ignored when setting the flag.

### When is degeneracy raised?

| Situation | `degeneracy` | Message printed |
|---|---|---|
| The screen reproduces the optimum and pruning removes nothing | `False` | none |
| Pruning removes only strictly slack (spurious) constraints | `False` | "Discarded … spuriously screened constraint(s) …" |
| Pruning removes a constraint that was **active or violated** at the optimum | `True` | "PRUNE removed … active/violated support scenario(s) …" |
| The screen does **not** reproduce the optimum, so the fallback runs | `True` | "Dual-screened candidates did not reproduce the optimum; …" |

In the third case the support scenarios are reducible, so more than one support list exists and non-degeneracy fails. In the fallback case the code cannot tell whether the screen failed because of inaccurate duals or because the instance really is degenerate, so it raises the flag anyway, to be safe. Either way, use only the upper risk bound (see [Risk.py → Degeneracy](Risk_weeds#degeneracy)).

### Printed messages

`get_support` reports through `print` (stdout), not through `logging` or `warnings`. The three possible messages are:

```text
PRUNE removed {g} active/violated support scenario(s) ({s} screened -> {k} irreducible); flagging degeneracy (lower risk bound not certified).
Discarded {r} spuriously screened constraint(s) (strictly slack, near-threshold duals); remaining support scenarios are irreducible: non-degenerate.
Dual-screened candidates did not reproduce the optimum; recovering the support list from the full constraint set (flagging degeneracy: lower risk bound not certified).
```

### Properties and cost

- **Irreducible, but not necessarily smallest.** `_prune` makes one greedy pass in list order. Removing constraints can never raise a minimum. So once a constraint is found necessary, it stays necessary after later removals, and one pass gives an irreducible list. In a degenerate instance it may still be larger than the smallest support list. For example, when a scenario appears twice, the **earlier** copy is tested first and removed.
- **Number of re-solves.**

  | Path | Re-solves |
  |---|---|
  | Normal path ($s$ screened scenarios) | $1 + s$ small problems |
  | Fallback path | $N + 2$ problems of up to $N - 1$ scenario constraints |

  Measured on 100 scenarios with $s = 2$: 3 calls to `test_support` on the normal path, and 102 when the fallback was forced.
- **No parallelism.** The screen, the margin checks and the pruning loop all run in sequence. The pruning loop cannot easily be parallelised anyway, because each removal changes the list that later tests see.
- **Side effects.** Each re-solve overwrites the values of the CVXPY variables, and the duals of the constraints that took part in it. After `get_support` returns, the variables hold the solution of the last re-solve.

## `test_support`

```python
test_support(objective, support, non_risk, ref, solver=None) -> bool
```

This re-solves `cp.Problem(objective, list(support) + list(non_risk))` and returns `True` exactly when

```python
np.isclose(ref["cost"], prob2.value, rtol=ref["tol"], atol=1e-9)
```

It returns `False` in three other cases:

- the value is `None`;
- the status is not `optimal` or `optimal_inaccurate` (for example, a reduced problem that becomes `unbounded`);
- the solve **raises any exception**.

In each case the tested constraint is kept, which is the conservative choice. The reduced problem keeps the full objective, so the slack variables $\zeta_j$ of dropped scenarios remain in it. Because $\rho > 0$ and $\zeta_j \ge 0$, they simply go to zero.

| Parameter | Meaning |
|---|---|
| `objective` | The objective of the original problem. |
| `support` | The candidate scenario constraints. |
| `non_risk` | The hard constraints, always included. |
| `ref` | A dict with keys `"cost"` (the reference optimal value) and `"tol"` (the relative tolerance). |
| `solver` | The CVXPY solver name, or `None`. |

## `_is_slack`

```python
_is_slack(constraint, atol=1e-6, rtol=1e-6) -> bool      # private
```

This returns `True` when `constraint` is **strictly satisfied** at the solution currently stored in its variables, meaning it is neither active nor violated. `get_support` calls it on the screened constraints *before* any re-solve.

| Constraint type | Margin | Scale |
|---|---|---|
| `cvxpy.constraints.PSD` (made by `A << B`, so `args[0]` is `B - A`) | $\lambda_{\min}\big(\tfrac12 (X + X^\top)\big)$ with $X$ = `args[0].value` | $\max \lvert X_{jk} \rvert$ |
| Anything else (in practice an `Inequality` `lhs <= rhs`) | $\min(\text{rhs} - \text{lhs})$ over all entries | $\max(\max\lvert\text{lhs}\rvert, \max\lvert\text{rhs}\rvert)$ |

The constraint is strictly slack when $\text{margin} > \texttt{atol} + \texttt{rtol}\cdot\text{scale}$. A vector constraint counts as slack only if **every** row is slack. If the margin cannot be evaluated (any exception), the function returns `False`, so the constraint is treated as active and the degeneracy test errs towards flagging.

## `_prune`

```python
_prune(objective, candidates, non_risk, ref, solver=None) -> list   # private
```

This is the greedy reduction. Going through the list in order, it drops a constraint `keep[i]` whenever `test_support(keep[:i] + keep[i+1:])` is `True` (and then does not advance `i`). Otherwise it moves on to the next constraint. It makes exactly `len(candidates)` calls to `test_support` and returns the irreducible list.

---

# `parsing.py`

The web interface sends matrices as strings, for example `[["delta[0]+1", "0"], ["0", "delta[1]"]]`. The functions below turn these strings into constant NumPy arrays, or into callables of $\delta$ that the solvers can use directly as `A_d`, `b_d` and `F_d`. Expressions are **never** passed to `eval`. Each cell is parsed into a Python AST and walked by a restricted interpreter, `safe_eval`.

## Expression syntax

The outer structure is a Python literal read by `ast.literal_eval`:

- a matrix is a list of rows, each row a list of **strings**;
- a tensor (for SDPs) is a dict of such matrices keyed by `"0"`, `"1"`, ….

JSON arrays and objects of strings are valid Python literals. JSON's `null`, `true` and `false` are not, and they raise `ValueError: malformed node or string`.

Each cell is a scalar expression evaluated by `safe_eval`:

| Construct | Allowed | Notes |
|---|---|---|
| Numbers | `int`, `float` literals (`2`, `0.5`, `1e-3`) | `True`/`False`, complex numbers (`1j`) and strings are rejected. |
| Arithmetic | `+ - * / // % **` | Python semantics; integer arithmetic stays integer (`7//2` gives `3`). |
| Unary operators | `+x`, `-x` | |
| Names | only `delta` | It evaluates to the δ that was passed in. Any other name (`abs`, `np`, `x`, `__import__`) is rejected. |
| Indexing | `delta[i]` | `i` is itself an expression, passed through `int()`. So `delta[1+1]` works, negative indices work, and `delta[1.7]` truncates to `delta[1]`. Slices (`delta[0:2]`) are rejected. |
| `math` attributes | `math.<name>` where `<name>` does not start with `_` | Any public attribute of Python's `math` module: functions (`sin`, `exp`, `sqrt`, `log`, …) and constants (`pi`, `e`, `inf`, …). |
| Calls | positional arguments only, on something callable | In practice these are `math` functions (`math.sin(delta[0])`, `math.pow(2, 3)`). Keyword arguments are rejected, and so are calls on non-callables (`math.pi()`). |
| Anything else | rejected with `ValueError` | lambdas, comparisons, boolean operators, conditional expressions, list literals, comprehensions, `np.*`, dunder attributes, … |

**Safety.** No builtins are reachable, attributes are reachable only on `math`, and names starting with `_` are blocked. This closes the code-execution path that `eval` with an open namespace would expose: `__import__('os').system('ls')` is rejected with `disallowed attribute access: system`. The evaluator limits *what* can be written. It does not limit *how expensive* an expression is to evaluate.

## `safe_eval`

```python
safe_eval(expr: str, delta=None) -> number
```

| Parameter | Meaning |
|---|---|
| `expr` | One cell expression. It must be a `str`; a number raises `TypeError` from `compile()`. |
| `delta` | The vector that `delta[i]` reads from, or `None` for constant expressions. If `delta` is `None` and the expression mentions it, `ValueError("delta is not available in this expression")` is raised. |

It returns a Python `int` or `float`, or a NumPy scalar when `delta` is a NumPy array. A bare `delta` returns the whole vector. Disallowed syntax raises `ValueError`. Runtime errors such as `IndexError` (index out of range) or `ZeroDivisionError` propagate unchanged.

## `generate_matrix_function`

```python
generate_matrix_function(expr_matrix_str: str) -> Callable[[delta], numpy.ndarray]
```

The string is parsed once with `ast.literal_eval`. The returned function `matrix_function(delta)` evaluates every cell with `safe_eval(cell, delta)` and returns `np.array` of the rows. The dtype is `float64` if any cell evaluates to a float, otherwise `int64`. Cells must be strings. A cell holding a number, as in `[[1, "delta[0]"]]`, raises `TypeError` when the function is called. The web interface uses this function to build `A_d` and `b_d` in symbolic mode. **Write `b_d` as a column**, for example `[["delta[2]"], ["-delta[2]"]]` (see [LP pitfalls](LP_weeds#pitfalls)).

## `generate_matrix`

```python
generate_matrix(expr_matrix_str: str) -> numpy.ndarray
```

This is the constant version: every cell is evaluated with `safe_eval(cell)`, with no `delta`. Arithmetic and `math` are allowed (`'[["1/2", "-3"]]'` gives `[[0.5, -3.0]]`). An all-integer matrix comes back with `int64` dtype. The web interface uses it for `G`, `h`, `c` and `Q`.

## `generate_tensor_function`

```python
generate_tensor_function(expr_matrix_str: str) -> Callable[[delta], dict[str, numpy.ndarray]]
```

The input looks like `'{"0": [[...]], "1": [[...]], ...}'`. The returned function evaluates every cell of every matrix with `safe_eval(cell, delta)` and returns a dict with the **same keys**. JSON keys are strings, which is exactly what [`solve_sdp`](SDP_weeds#key-convention-for-f_d-and-e) needs. The web interface uses it to build `F_d` in symbolic mode.

## `generate_tensor`

```python
generate_tensor(expr_matrix_str: str) -> dict[str, numpy.ndarray]
```

This is the constant version, used for the hard LMI `E`. **Unlike `generate_matrix`, the cells go through `float(cell)`, not `safe_eval`.** Numbers and numeric strings (`2.5`, `"-3"`, `"1e-3"`) are accepted. Expressions such as `"1/2"` raise `ValueError: could not convert string to float`. The output dtype is `float64`.

## `generate_numeric_A_b`

```python
generate_numeric_A_b(rows_A: int, n_x: int) -> tuple[Callable, Callable]
```

This is used in **numeric mode**, where each scenario row already contains the matrices: the row-major flattening of $A_i$ followed by $b_i$, giving `rows_A * n_x + rows_A` numbers. It returns:

```python
A_d(delta) = delta[:rows_A*n_x].reshape(rows_A, n_x)
b_d(delta) = delta[rows_A*n_x:].reshape(rows_A, 1)
```

`delta` must be a NumPy array. `app.py` checks the column count before solving. If you call these functions directly, extra columns make `b_d`'s reshape fail.

## `generate_numeric_F`

```python
generate_numeric_F(lmi_size: int, n_x: int) -> Callable[[delta], dict[str, numpy.ndarray]]
```

This is numeric mode for SDPs. Each row holds the row-major flattenings of $F_0, F_1, \dots, F_{n_x}$, each `lmi_size × lmi_size`, one after another, for a total length of `(n_x + 1) * lmi_size**2`. It returns `F_d(delta) = {"0": F0, "1": F1, ..., str(n_x): F_nx}`. The matrices must be exactly symmetric, because `solve_sdp` asserts it. Extra trailing columns are ignored (`app.py` rejects them earlier).

---

# `mosek_solve.py`

According to the module docstring, MOSEK reads the location of its licence (`MOSEKLM_LICENSE_FILE`) when it is **first imported**. A long-running web server process therefore cannot switch licences from one request to the next. So when a user uploads their own licence, `app.py` runs the solve in a **fresh Python process**, which sets the variable before importing CVXPY. This lets several users with different licences work at the same time.

**How `app.py` uses it.** It takes this path when the `/solve` request contains a non-empty `mosek_license` file:

1. Save the licence as `mosek.lic` in a new temporary directory, `tempfile.mkdtemp(prefix='mosek_<uuid>_')`. An empty file is rejected with HTTP 400.
2. Parse the uploaded scenario file in the parent process.
3. Run `python -m src.mosek_solve <licence path>` with the repository root as working directory and a timeout of 7200 s. The input on stdin is the JSON `{"form": <form fields>, "scenarios": <list or null>}`.
4. Return the subprocess's JSON. A non-zero exit or invalid JSON gives HTTP 500, and a timeout gives HTTP 504.
5. Delete the temporary directory in a `finally` block, so the licence file exists on disk only while the request is running.

**What the subprocess does.**

1. Sets the licence environment variable from `argv[1]`, then imports the solvers.
2. Redirects `print` output to stderr, so that messages such as those from `get_support` cannot corrupt the JSON on stdout.
3. Rebuilds `A_d`, `b_d`, `F_d`, `G`, `h`, `c`, `Q` and `E` with the parsing functions above, in the same way as `app.py`.
4. Runs the $(\tau, \rho)$ sweep with `solver = "MOSEK"` and writes the result JSON.
5. Any uncaught exception produces `{"error": "<message>"}` with exit code 0. Licence errors are shortened to "MOSEK license cannot be located or is incorrect."

**Differences from the in-process path in `app.py`:**

| | In-process (`app.py`) | MOSEK subprocess |
|---|---|---|
| `beta` passed to `quantify_risk` | $\beta$ as entered | $\beta / q$, where $q$ is the number of $(\tau,\rho)$ pairs |
| Reported confidence (`conf`) | $1 - q\beta$ | $1 - \beta/q$ |
| Reported `optimal_cost` | base cost $c^\top x$ (plus $\tfrac12 x^\top Q x$) | `prob.value`, which includes the $\tau$ and $\rho$ terms |
| `n_attempts` in the result | present | absent |
| Solver | the one chosen in the form | always `"MOSEK"` |

**Running it by hand.** From the repository root, use `echo '<json>' | python -m src.mosek_solve /path/to/mosek.lic`. The docstring's form, `python3 src/mosek_solve.py ...`, fails with `ModuleNotFoundError: No module named 'src'`, because running a file by path puts its own folder (`src/`) on the import path instead of the repository root.

---

## Example

Run from the repository root:

```python
import numpy as np
import cvxpy as cp
from src.Miscellaneous import get_solvers, get_support
from src.parsing import safe_eval, generate_matrix_function, generate_numeric_A_b

print(get_solvers())

# Symbolic strings -> callables of delta
print(safe_eval("delta[0]*delta[2] + math.sin(delta[1])", [2.0, 0.0, 0.5]))
A_d = generate_matrix_function('[["delta[0]", "-1"], ["1", "delta[1]**2"]]')
print(A_d(np.array([3.0, 2.0])))
try:
    safe_eval("__import__('os').system('ls')")
except ValueError as err:
    print("rejected:", err)

# Numeric mode: each scenario row is [A_i flattened row-wise | b_i]
A_num, b_num = generate_numeric_A_b(rows_A=2, n_x=2)
row = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
print(A_num(row).tolist(), b_num(row).tolist())

# get_support on any solved CVXPY scenario program
rng = np.random.default_rng(0)
deltas = rng.standard_normal((100, 2))
x = cp.Variable(2)
scenario = [deltas[i] @ x <= 1 for i in range(100)]   # one constraint object per scenario
hard = [x >= -10]                                     # always enforced, never counted
objective = cp.Minimize(-cp.sum(x))
prob = cp.Problem(objective, scenario + hard)
prob.solve(solver="CLARABEL")
k, support, degenerate = get_support(scenario, hard, prob, objective, solver="CLARABEL")
idx = [i for i, con in enumerate(scenario) if any(con is s for s in support)]
print("k =", k, " support scenarios =", idx, " degenerate =", degenerate)
```

Output (CVXPY 1.7.2; the solver list depends on what is installed):

```text
{'CLARABEL': ['LP', 'QP', 'SDP'], 'MOSEK': ['LP', 'QP', 'SDP'], 'OSQP': ['QP'], 'SCIPY': ['QP'], 'SCS': ['LP', 'QP', 'SDP']}
1.0
[[ 3. -1.]
 [ 1.  4.]]
rejected: disallowed attribute access: system
[[1.0, 2.0], [3.0, 4.0]] [[5.0], [6.0]]
k = 2  support scenarios = [23, 24]  degenerate = False
```

The last part shows how to use `get_support` on your own CVXPY model. Keep the scenario constraints in their own list (one object per scenario) and the hard constraints in a second list. Call `get_support` right after `prob.solve()`, with the same objective and the same solver. Use `is` to match the returned constraints with your list.

## See also

- [LP.py](LP_weeds), [QP.py](QP_weeds), [SDP.py](SDP_weeds): where `get_support` and the parsers are used.
- [Risk.py](Risk_weeds): what happens to `complexity` and `degeneracy` next.
- [Scenario Theory](Scenario_Theory): support lists, complexity and non-degeneracy.
- [First Example: Web Interface](Web_Example): the symbolic and numeric input modes in the GUI.
