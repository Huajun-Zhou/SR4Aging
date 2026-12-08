from __future__ import annotations

import re

import numpy as np
import sympy as sp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data import FEATURE_COLUMNS, PAPER_SYMBOLS


SYMBOLS = {name: sp.Symbol(name, real=True) for name in FEATURE_COLUMNS}
ALIAS_TO_FEATURE = {}
for raw_name in FEATURE_COLUMNS:
    ALIAS_TO_FEATURE[raw_name] = raw_name
    ALIAS_TO_FEATURE[raw_name.lower()] = raw_name
    paper_symbol = PAPER_SYMBOLS[raw_name]
    ALIAS_TO_FEATURE[paper_symbol] = raw_name
    ALIAS_TO_FEATURE[paper_symbol.lower()] = raw_name
EXPR_LOCALS = {alias: SYMBOLS[raw_name] for alias, raw_name in ALIAS_TO_FEATURE.items()}
TRANSFORM_PATTERN = re.compile(r"^(?P<name>[a-zA-Z_]+)\((?P<args>[^)]*)\)$")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def evaluate_expression(expression: str, feature_matrix: np.ndarray) -> np.ndarray:
    expr = sp.sympify(expression, locals=EXPR_LOCALS)
    fn = sp.lambdify(tuple(SYMBOLS[name] for name in FEATURE_COLUMNS), expr, modules="numpy")
    columns = [feature_matrix[:, idx] for idx in range(feature_matrix.shape[1])]
    values = np.asarray(fn(*columns), dtype=float)
    if values.shape == ():
        values = np.full(feature_matrix.shape[0], float(values), dtype=float)
    return values


def _parse_transform(transform: str) -> tuple[str, list[str]] | None:
    match = TRANSFORM_PATTERN.match(transform.strip())
    if not match:
        return None
    name = match.group("name")
    args = [part.strip() for part in match.group("args").split(",") if part.strip()]
    return name, args


def _expand_transform(transform: str) -> list[tuple[str, sp.Expr]]:
    parsed = _parse_transform(transform)
    if parsed is None:
        return []
    name, args = parsed
    resolved_args = [ALIAS_TO_FEATURE.get(arg, arg) for arg in args]
    if name == "bias":
        return []
    if name == "linear" and len(resolved_args) == 1:
        return [(transform, SYMBOLS[resolved_args[0]])]
    if name == "inv" and len(resolved_args) == 1:
        return [(transform, 1 / SYMBOLS[resolved_args[0]])]
    if name == "quadratic" and len(resolved_args) == 1:
        return [(transform, SYMBOLS[resolved_args[0]] ** 2)]
    if name == "log" and len(resolved_args) == 1:
        return [(transform, sp.log(SYMBOLS[resolved_args[0]]))]
    if name == "log_or_inv" and len(resolved_args) == 1:
        feature = resolved_args[0]
        return [(f"log({feature})", sp.log(SYMBOLS[feature])), (f"inv({feature})", 1 / SYMBOLS[feature])]
    if name == "interaction" and len(resolved_args) == 2:
        return [(transform, SYMBOLS[resolved_args[0]] * SYMBOLS[resolved_args[1]])]
    if name == "nonlinear" and len(resolved_args) == 1:
        feature = resolved_args[0]
        return [
            (f"linear({feature})", SYMBOLS[feature]),
            (f"quadratic({feature})", SYMBOLS[feature] ** 2),
        ]
    return []


def candidate_basis(candidate: dict) -> list[tuple[str, sp.Expr]]:
    basis = [("bias", sp.Integer(1))]
    seen = {sp.srepr(sp.Integer(1))}
    for transform in candidate.get("transforms", []):
        for label, expr in _expand_transform(transform):
            key = sp.srepr(expr)
            if key in seen:
                continue
            seen.add(key)
            basis.append((label, expr))
    return basis


def _build_design_matrix(basis: list[tuple[str, sp.Expr]], feature_matrix: np.ndarray) -> np.ndarray:
    columns = []
    for _, expr in basis:
        values = evaluate_expression(sp.sstr(expr), feature_matrix)
        columns.append(values)
    return np.column_stack(columns)


def fit_linear_candidate(candidate: dict, train_matrix: np.ndarray) -> dict:
    feature_matrix = train_matrix[:, :-1]
    target = train_matrix[:, -1]
    basis = candidate_basis(candidate)
    design_matrix = _build_design_matrix(basis, feature_matrix)
    if not np.isfinite(design_matrix).all():
        return {"error": "basis_matrix_contains_non_finite_values"}

    coefficients, _, _, _ = np.linalg.lstsq(design_matrix, target, rcond=None)
    terms = []
    fitted_terms = []
    for index, ((label, expr), coefficient) in enumerate(zip(basis, coefficients), start=1):
        coeff_value = float(coefficient)
        coeff_symbol = f"beta_{index}"
        fitted_terms.append(sp.Float(coeff_value, 8) * expr)
        terms.append(
            {
                "parameter": coeff_symbol,
                "transform": label,
                "basis_expression": sp.sstr(expr),
                "coefficient": coeff_value,
            }
        )
    expression = sp.sstr(sp.expand(sp.Add(*fitted_terms)))
    predictions = evaluate_expression(expression, feature_matrix)
    return {
        "expression": expression,
        "parameters": {item["parameter"]: item["coefficient"] for item in terms},
        "basis_terms": terms,
        "train_metrics": compute_metrics(target, predictions),
    }
