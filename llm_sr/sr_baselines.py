from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy as sp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from .data import FEATURE_COLUMNS
from .evidence import TARGET_PRIORS
from .fitting import EXPR_LOCALS, SYMBOLS


# ---------------------------------------------------------------------------
# Unified Metrics, Complexity, Domain Safety & Executable Monotonicity Audit
# ---------------------------------------------------------------------------

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not np.isfinite(y_pred).all():
        return {"rmse": float("inf"), "mae": float("inf"), "r2": float("-inf")}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def compute_train_feature_ranges(x_train: np.ndarray, feature_names: list[str] | None = None) -> dict[str, dict[str, float]]:
    names = feature_names or FEATURE_COLUMNS
    ranges: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(names):
        col = np.asarray(x_train[:, idx], dtype=float)
        ranges[name] = {
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "median": float(np.median(col)),
            "std": float(np.std(col)),
        }
    return ranges


def safe_compile_expression(expression: str, feature_names: list[str] | None = None) -> tuple[sp.Expr, Callable]:
    names = feature_names or FEATURE_COLUMNS
    local_map = dict(EXPR_LOCALS)
    sym_list = []
    for name in names:
        sym = SYMBOLS.get(name) or sp.Symbol(name, real=True)
        local_map[name] = sym
        sym_list.append(sym)
    expr = sp.sympify(expression, locals=local_map)
    fn = sp.lambdify(tuple(sym_list), expr, modules="numpy")
    return expr, fn


def eval_compiled(fn: Callable, x: np.ndarray) -> np.ndarray:
    cols = [x[:, idx] for idx in range(x.shape[1])]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.asarray(fn(*cols), dtype=float)
    if out.shape == ():
        out = np.full(x.shape[0], float(out), dtype=float)
    return out


def compute_expression_complexity(expression: str, n_params: int | None = None, feature_names: list[str] | None = None) -> dict[str, float | int]:
    expr, _ = safe_compile_expression(expression, feature_names=feature_names)
    op_count = int(sp.count_ops(expr, visual=False))
    symbol_count = int(len(expr.free_symbols))
    if n_params is None:
        # Count numeric float/rational atoms as an estimate of fitted constants
        atoms = [a for a in expr.atoms(sp.Number) if not isinstance(a, (sp.Integer,)) or abs(int(a)) > 2]
        n_params = max(1, len(atoms))
    return {
        "operation_count": op_count,
        "symbol_count": symbol_count,
        "n_params": int(n_params),
        "complexity_score": float(op_count + 0.5 * symbol_count),
    }


def verify_physics_and_domain(
    expression: str,
    x_train: np.ndarray,
    target: str,
    feature_names: list[str] | None = None,
    priors: list[dict] | None = None,
    tol: float = 1e-6,
    grid_points: int = 25,
    box_samples: int = 200,
    seed: int = 0,
) -> dict:
    """
    Executable physics and numerical-stability verifier evaluated STRICTLY
    over the empirical training domain (no test/full-dataset range leakage).
    """
    names = feature_names or FEATURE_COLUMNS
    prior_list = priors if priors is not None else TARGET_PRIORS.get(target, [])
    train_ranges = compute_train_feature_ranges(x_train, names)

    try:
        expr, fn = safe_compile_expression(expression, feature_names=names)
    except Exception as exc:
        return {
            "parse_ok": False,
            "error": str(exc),
            "domain_safe": False,
            "monotonicity_pass_rate": 0.0,
            "any_violation": True,
            "checks": [],
        }

    # 1. Domain safety on observed training samples + hyper-box samples
    pred_train = eval_compiled(fn, x_train)
    train_finite_frac = float(np.isfinite(pred_train).mean())
    rng = np.random.default_rng(seed)
    mins = np.array([train_ranges[n]["min"] for n in names], dtype=float)
    maxs = np.array([train_ranges[n]["max"] for n in names], dtype=float)
    x_box = rng.uniform(mins, maxs, size=(box_samples, len(names)))
    pred_box = eval_compiled(fn, x_box)
    box_finite_frac = float(np.isfinite(pred_box).mean())
    positive_ok = bool(np.isfinite(pred_train).all() and np.all(pred_train > 0) and np.isfinite(pred_box).all() and np.all(pred_box > 0))
    domain_safe = bool(train_finite_frac == 1.0 and box_finite_frac == 1.0 and positive_ok)

    # 2. Multi-anchor monotonicity check across 5 empirical quantile profiles in train
    free_names = {str(s) for s in expr.free_symbols}
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    anchors = [np.quantile(x_train, q, axis=0) for q in quantiles]

    checks = []
    n_violated = 0
    n_satisfied = 0
    for prior in prior_list:
        feat = prior["feature"]
        direction = prior["direction"]
        if feat not in names:
            continue
        f_idx = names.index(feat)
        if feat not in free_names:
            checks.append(
                {
                    "feature": feat,
                    "expected_direction": direction,
                    "status": "neutral_absent",
                    "pass": True,
                    "violation_fraction": 0.0,
                }
            )
            n_satisfied += 1
            continue

        grid = np.linspace(train_ranges[feat]["min"], train_ranges[feat]["max"], grid_points)
        total_steps = 0
        violated_steps = 0
        finite_all = True
        for anchor in anchors:
            mat = np.repeat(anchor.reshape(1, -1), grid_points, axis=0)
            mat[:, f_idx] = grid
            vals = eval_compiled(fn, mat)
            if not np.isfinite(vals).all():
                finite_all = False
                violated_steps += grid_points - 1
                total_steps += grid_points - 1
                continue
            diffs = np.diff(vals)
            total_steps += len(diffs)
            if direction == "increasing":
                violated_steps += int(np.sum(diffs < -tol))
            else:
                violated_steps += int(np.sum(diffs > tol))

        viol_frac = float(violated_steps / max(1, total_steps))
        passed = bool(finite_all and violated_steps == 0)
        if passed:
            n_satisfied += 1
            status = "satisfied"
        else:
            n_violated += 1
            status = "violated"
        checks.append(
            {
                "feature": feat,
                "expected_direction": direction,
                "status": status,
                "pass": passed,
                "violation_fraction": viol_frac,
                "checked_range": [train_ranges[feat]["min"], train_ranges[feat]["max"]],
            }
        )

    pass_rate = float(n_satisfied / len(checks)) if checks else 1.0
    return {
        "parse_ok": True,
        "domain_safe": domain_safe,
        "train_finite_fraction": train_finite_frac,
        "box_finite_fraction": box_finite_frac,
        "positive_over_train_box": positive_ok,
        "pred_train_min": float(np.nanmin(pred_train)) if np.isfinite(pred_train).any() else float("nan"),
        "pred_train_max": float(np.nanmax(pred_train)) if np.isfinite(pred_train).any() else float("nan"),
        "pred_box_min": float(np.nanmin(pred_box)) if np.isfinite(pred_box).any() else float("nan"),
        "pred_box_max": float(np.nanmax(pred_box)) if np.isfinite(pred_box).any() else float("nan"),
        "monotonicity_pass_rate": pass_rate,
        "any_violation": bool(n_violated > 0),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Evolutionary Basis-Tree Symbolic Regression (G1 Unconstrained vs G2 Physics-Guided)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TreeNode:
    op: str  # 'var', 'inv', 'sq', 'log', 'exp', 'sin', 'cos', 'add', 'sub', 'mul', 'div'
    var_idx: int | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    def depth(self) -> int:
        if self.op == "var":
            return 0
        if self.right is None:
            return 1 + (self.left.depth() if self.left else 0)
        return 1 + max(self.left.depth() if self.left else 0, self.right.depth())

    def size(self) -> int:
        if self.op == "var":
            return 1
        return 1 + (self.left.size() if self.left else 0) + (self.right.size() if self.right else 0)

    def to_sympy(self, feature_names: list[str]) -> sp.Expr:
        if self.op == "var":
            return sp.Symbol(feature_names[self.var_idx], real=True)
        a = self.left.to_sympy(feature_names)
        if self.op == "inv":
            return 1 / a
        if self.op == "sq":
            return a ** 2
        if self.op == "log":
            return sp.log(a)
        if self.op == "exp":
            return sp.exp(a)
        if self.op == "sin":
            return sp.sin(a)
        if self.op == "cos":
            return sp.cos(a)
        b = self.right.to_sympy(feature_names)
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return a * b
        if self.op == "div":
            return a / b
        raise ValueError(f"Unknown op: {self.op}")

    def eval_np(self, x: np.ndarray) -> np.ndarray:
        if self.op == "var":
            return x[:, self.var_idx]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            a = self.left.eval_np(x)
            if self.op == "inv":
                if np.any(np.abs(a) < 1e-6):
                    return np.full(x.shape[0], np.nan)
                return 1.0 / a
            if self.op == "sq":
                return a * a
            if self.op == "log":
                if np.any(a <= 1e-6):
                    return np.full(x.shape[0], np.nan)
                return np.log(a)
            if self.op == "exp":
                if np.any(a > 20.0) or np.any(a < -20.0):
                    return np.full(x.shape[0], np.nan)
                return np.exp(a)
            if self.op == "sin":
                return np.sin(a)
            if self.op == "cos":
                return np.cos(a)
            b = self.right.eval_np(x)
            if self.op == "add":
                return a + b
            if self.op == "sub":
                return a - b
            if self.op == "mul":
                return a * b
            if self.op == "div":
                if np.any(np.abs(b) < 1e-6):
                    return np.full(x.shape[0], np.nan)
                return a / b
        return np.full(x.shape[0], np.nan)


def _random_tree(
    rng: random.Random,
    n_features: int,
    max_depth: int,
    unary_ops: list[str],
    binary_ops: list[str],
    prob_leaf: float = 0.45,
) -> TreeNode:
    if max_depth <= 0 or rng.random() < prob_leaf:
        return TreeNode(op="var", var_idx=rng.randrange(n_features))
    if rng.random() < 0.55 and unary_ops:
        op = rng.choice(unary_ops)
        child = _random_tree(rng, n_features, max_depth - 1, unary_ops, binary_ops, prob_leaf=0.65)
        # Avoid nested transcendental chains like log(log(x)) or exp(exp(x))
        if op in {"log", "exp", "sin", "cos"} and child.op in {"log", "exp", "sin", "cos"}:
            child = TreeNode(op="var", var_idx=rng.randrange(n_features))
        return TreeNode(op=op, left=child)
    op = rng.choice(binary_ops)
    left = _random_tree(rng, n_features, max_depth - 1, unary_ops, binary_ops, prob_leaf=0.65)
    right = _random_tree(rng, n_features, max_depth - 1, unary_ops, binary_ops, prob_leaf=0.65)
    return TreeNode(op=op, left=left, right=right)


def _mutate_individual(
    ind: list[TreeNode],
    rng: random.Random,
    n_features: int,
    max_terms: int,
    max_depth: int,
    unary_ops: list[str],
    binary_ops: list[str],
) -> list[TreeNode]:
    new_ind = list(ind)
    action = rng.random()
    if action < 0.35 and len(new_ind) < max_terms:
        new_ind.append(_random_tree(rng, n_features, max_depth, unary_ops, binary_ops))
    elif action < 0.60 and len(new_ind) > 1:
        del new_ind[rng.randrange(len(new_ind))]
    else:
        idx = rng.randrange(len(new_ind))
        new_ind[idx] = _random_tree(rng, n_features, max_depth, unary_ops, binary_ops)
    return new_ind


def _crossover_individuals(a: list[TreeNode], b: list[TreeNode], rng: random.Random, max_terms: int) -> list[TreeNode]:
    pool = list(a) + list(b)
    rng.shuffle(pool)
    k = rng.randint(1, min(max_terms, len(pool)))
    # deduplicate trees
    chosen = []
    seen = set()
    for t in pool:
        if t not in seen:
            seen.add(t)
            chosen.append(t)
        if len(chosen) >= k:
            break
    return chosen or [a[0]]


def _tree_key(t: TreeNode) -> str:
    if t.op == "var":
        return f"x{t.var_idx}"
    if t.right is None:
        return f"{t.op}({_tree_key(t.left)})"
    return f"{t.op}({_tree_key(t.left)},{_tree_key(t.right)})"


def _fit_basis_trees_fast(
    trees: list[TreeNode],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    ridge_eps: float = 1e-9,
    max_coef: float = 1e5,
) -> tuple[tuple[str, ...], list[TreeNode], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    tr_cols = [np.ones(x_train.shape[0], dtype=float)]
    va_cols = [np.ones(x_val.shape[0], dtype=float)]
    kept_trees: list[TreeNode] = []
    keys: list[str] = []
    seen: set[str] = set()
    for t in trees:
        key = _tree_key(t)
        if key in seen:
            continue
        v_tr = t.eval_np(x_train)
        if not np.isfinite(v_tr).all() or np.std(v_tr) < 1e-10:
            continue
        v_va = t.eval_np(x_val)
        if not np.isfinite(v_va).all():
            continue
        seen.add(key)
        keys.append(key)
        kept_trees.append(t)
        tr_cols.append(v_tr)
        va_cols.append(v_va)
    if not kept_trees:
        return None
    X_tr = np.column_stack(tr_cols)
    X_va = np.column_stack(va_cols)
    gram = X_tr.T @ X_tr
    reg = np.eye(gram.shape[0]) * ridge_eps
    reg[0, 0] = 0.0
    try:
        beta = np.linalg.solve(gram + reg, X_tr.T @ y_train)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(X_tr, y_train, rcond=None)
    if not np.isfinite(beta).all() or np.any(np.abs(beta) > max_coef):
        return None
    pred_tr = X_tr @ beta
    pred_va = X_va @ beta
    if not np.isfinite(pred_tr).all() or not np.isfinite(pred_va).all():
        return None
    return tuple(sorted(keys)), kept_trees, beta, X_tr, pred_tr, pred_va


def _trees_to_expression(kept_trees: list[TreeNode], beta: np.ndarray, feature_names: list[str]) -> tuple[str, int]:
    terms_expr = [sp.Float(float(beta[0]), 6)]
    active_params = 1
    for coef, tree in zip(beta[1:], kept_trees):
        if abs(float(coef)) < 1e-10:
            continue
        terms_expr.append(sp.Float(float(coef), 6) * tree.to_sympy(feature_names))
        active_params += 1
    expr = sp.Add(*terms_expr)
    return sp.sstr(expr), active_params


def _inner_cv_rmse_matrix(X_full: np.ndarray, y_train: np.ndarray, n_splits: int = 5) -> float:
    kf = KFold(n_splits=min(n_splits, len(y_train)), shuffle=False)
    fold_rmses = []
    for tr_idx, va_idx in kf.split(X_full):
        X_tr, y_tr = X_full[tr_idx], y_train[tr_idx]
        X_va, y_va = X_full[va_idx], y_train[va_idx]
        gram = X_tr.T @ X_tr
        reg = np.eye(gram.shape[0]) * 1e-9
        reg[0, 0] = 0.0
        try:
            beta = np.linalg.solve(gram + reg, X_tr.T @ y_tr)
        except np.linalg.LinAlgError:
            beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        pred = X_va @ beta
        if not np.isfinite(pred).all():
            return float("inf")
        fold_rmses.append(float(np.sqrt(mean_squared_error(y_va, pred))))
    return float(np.mean(fold_rmses))


def run_evolutionary_sr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    target: str,
    physics_guided: bool,
    feature_names: list[str] | None = None,
    priors: list[dict] | None = None,
    seed: int = 0,
    population_size: int = 160,
    generations: int = 30,
    parsimony_mode: str = "additive",
) -> dict:
    """
    Reproducible Evolutionary Symbolic Regression baseline.
    - physics_guided=False (G1 Unconstrained SR): full operator pool including sin/cos,
      higher term budget, pure validation-RMSE selection without physics checks.
    - physics_guided=True (G2 Physics-Guided SR without LLM): restricted non-periodic
      operator pool {+, -, *, /, exp, log, sq}, compact term/depth cap, and executable
      domain-safety + monotonicity screening strictly on the training domain.
    """
    names = feature_names or FEATURE_COLUMNS
    n_features = x_train.shape[1]
    rng = random.Random(seed)
    y_std = max(float(np.std(y_train)), 1e-8)

    if physics_guided:
        unary_ops = ["inv", "sq", "log", "exp"]
        binary_ops = ["mul", "div", "add", "sub"]
        max_terms = 4
        max_depth = 2
        max_ops = 18
    else:
        unary_ops = ["inv", "sq", "log", "exp", "sin", "cos"]
        binary_ops = ["add", "sub", "mul", "div"]
        max_terms = 6
        max_depth = 3
        max_ops = 40

    # Initialize population with diverse 1..max_terms individuals
    population: list[list[TreeNode]] = []
    for f_idx in range(n_features):
        population.append([TreeNode(op="var", var_idx=f_idx)])
        for u_op in unary_ops[:3]:
            population.append([TreeNode(op=u_op, left=TreeNode(op="var", var_idx=f_idx))])
    while len(population) < population_size:
        n_terms = rng.randint(1, max_terms)
        population.append([_random_tree(rng, n_features, max_depth, unary_ops, binary_ops) for _ in range(n_terms)])

    archive: dict[tuple[str, ...], dict] = {}

    def score_individual(trees: list[TreeNode]) -> float:
        fitted = _fit_basis_trees_fast(trees, x_train, y_train, x_val)
        if fitted is None:
            return float("inf")
        arch_key, kept_trees, beta, X_tr, pred_train, pred_val = fitted
        if arch_key in archive:
            return archive[arch_key]["evolution_loss"]

        tree_size = sum(t.size() for t in kept_trees) + len(kept_trees)
        if physics_guided and tree_size > max_ops + 4:
            return float("inf")

        tr_rmse = float(np.sqrt(np.mean((y_train - pred_train) ** 2)))
        va_rmse = float(np.sqrt(np.mean((y_val - pred_val) ** 2)))
        cv_rmse = _inner_cv_rmse_matrix(X_tr, y_train, n_splits=5)
        if not math.isfinite(cv_rmse):
            return float("inf")

        if physics_guided:
            base_err = (0.4 * tr_rmse + 0.6 * cv_rmse) / y_std
            if parsimony_mode == "multiplicative":
                evo_loss = base_err * (1.0 + 0.02 * tree_size)
            else:
                evo_loss = base_err + 0.015 * tree_size
        else:
            evo_loss = tr_rmse / y_std + 0.002 * tree_size

        archive[arch_key] = {
            "kept_trees": kept_trees,
            "beta": beta,
            "tr_rmse": tr_rmse,
            "va_rmse": va_rmse,
            "pred_train": pred_train,
            "pred_val": pred_val,
            "inner_cv_rmse": float(cv_rmse),
            "evolution_loss": float(evo_loss),
        }
        return float(evo_loss)

    for _ in range(generations):
        scored = []
        for ind in population:
            loss = score_individual(ind)
            scored.append((loss, ind))
        scored.sort(key=lambda pair: pair[0])
        elites = [ind for _, ind in scored[: max(12, population_size // 5)]]
        next_pop = list(elites)
        while len(next_pop) < population_size:
            if rng.random() < 0.55:
                p1, p2 = rng.choice(elites), rng.choice(elites)
                child = _crossover_individuals(p1, p2, rng, max_terms)
                if rng.random() < 0.4:
                    child = _mutate_individual(child, rng, n_features, max_terms, max_depth, unary_ops, binary_ops)
            else:
                p1 = rng.choice(elites)
                child = _mutate_individual(p1, rng, n_features, max_terms, max_depth, unary_ops, binary_ops)
            next_pop.append(child)
        population = next_pop

    # Final candidate screening strictly on train + val (convert only top 60 to SymPy)
    candidates = sorted(
        archive.values(),
        key=lambda rec: (0.55 * rec["va_rmse"] + 0.45 * rec["inner_cv_rmse"]) if physics_guided else rec["va_rmse"],
    )
    screened = []
    for rec in candidates[:60]:
        expr_str, n_params = _trees_to_expression(rec["kept_trees"], rec["beta"], names)
        comp = compute_expression_complexity(expr_str, n_params=n_params, feature_names=names)
        if physics_guided and comp["operation_count"] > max_ops:
            continue
        phys = verify_physics_and_domain(
            expr_str,
            x_train,
            target=target,
            feature_names=names,
            priors=priors,
            seed=seed,
        )
        tr_metrics = compute_regression_metrics(y_train, rec["pred_train"])
        va_metrics = compute_regression_metrics(y_val, rec["pred_val"])
        val_norm = va_metrics["rmse"] / y_std
        cv_norm = rec["inner_cv_rmse"] / y_std
        if physics_guided:
            violation_pen = 0.0 if (phys["domain_safe"] and not phys["any_violation"]) else 10.0
            base_sel = 0.55 * val_norm + 0.45 * cv_norm
            if parsimony_mode == "multiplicative":
                sel_loss = base_sel * (1.0 + 0.02 * comp["complexity_score"]) + violation_pen
            else:
                sel_loss = base_sel + 0.015 * comp["complexity_score"] + violation_pen
        else:
            sel_loss = val_norm
        screened.append(
            {
                "expression": expr_str,
                "train_metrics": tr_metrics,
                "val_metrics": va_metrics,
                "inner_cv_rmse": rec["inner_cv_rmse"],
                "complexity": comp,
                "physics_audit": phys,
                "selection_loss": float(sel_loss),
            }
        )

    if not screened:
        # Fallback to best candidate without ops filter
        rec = candidates[0]
        expr_str, n_params = _trees_to_expression(rec["kept_trees"], rec["beta"], names)
        comp = compute_expression_complexity(expr_str, n_params=n_params, feature_names=names)
        phys = verify_physics_and_domain(expr_str, x_train, target=target, feature_names=names, priors=priors, seed=seed)
        screened.append(
            {
                "expression": expr_str,
                "train_metrics": compute_regression_metrics(y_train, rec["pred_train"]),
                "val_metrics": compute_regression_metrics(y_val, rec["pred_val"]),
                "inner_cv_rmse": rec["inner_cv_rmse"],
                "complexity": comp,
                "physics_audit": phys,
                "selection_loss": float(rec["va_rmse"] / y_std),
            }
        )

    screened.sort(key=lambda item: item["selection_loss"])
    best = screened[0]
    return {
        "best": best,
        "top_candidates": screened[:10],
        "total_unique_evaluated": len(archive),
    }
