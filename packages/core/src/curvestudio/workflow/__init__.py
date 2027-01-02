"""Headless service layer: import, fit, auto-fit and predict, shared by the desktop app and the API.

Both user interfaces call only this layer, so the numbers they show are identical. Every
result is a pydantic model that serialises to standard JSON (undefined values are ``None``,
never NaN or infinity); every user-caused problem is a :class:`WorkflowError` with a stable
code.
"""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AutoFitConfig": ("curvestudio.discovery", "AutoFitConfig"),
    "run_autofit": ("curvestudio.discovery.engine", "autofit"),
    "format_equation": ("curvestudio.models.spec", "format_equation"),
    "bundle_for_candidate": ("curvestudio.workflow.autofit", "bundle_for_candidate"),
    "MAX_PREDICT_POINTS": ("curvestudio.workflow.bundle", "MAX_PREDICT_POINTS"),
    "CurveSamples": ("curvestudio.workflow.bundle", "CurveSamples"),
    "DataSnapshot": ("curvestudio.workflow.bundle", "DataSnapshot"),
    "FitBundle": ("curvestudio.workflow.bundle", "FitBundle"),
    "Prediction": ("curvestudio.workflow.bundle", "Prediction"),
    "ModelInfo": ("curvestudio.workflow.catalog", "ModelInfo"),
    "ParameterInfo": ("curvestudio.workflow.catalog", "ParameterInfo"),
    "get_model": ("curvestudio.workflow.catalog", "get_model"),
    "list_models": ("curvestudio.workflow.catalog", "list_models"),
    "ImportIssue": ("curvestudio.workflow.dataset_import", "ImportIssue"),
    "ImportLimits": ("curvestudio.workflow.dataset_import", "ImportLimits"),
    "ImportOutcome": ("curvestudio.workflow.dataset_import", "ImportOutcome"),
    "import_dataset": ("curvestudio.workflow.dataset_import", "import_dataset"),
    "WorkflowError": ("curvestudio.workflow.errors", "WorkflowError"),
    "check_spec": ("curvestudio.workflow.service", "check_spec"),
    "fit_dataset": ("curvestudio.workflow.service", "fit_dataset"),
    "fit_view": ("curvestudio.workflow.service", "fit_view"),
    "fitter_for": ("curvestudio.workflow.service", "fitter_for"),
    "predict": ("curvestudio.workflow.service", "predict"),
    "snapshot_xy": ("curvestudio.workflow.service", "snapshot_xy"),
    "CustomRef": ("curvestudio.workflow.spec", "CustomRef"),
    "FitSpec": ("curvestudio.workflow.spec", "FitSpec"),
    "ModelRef": ("curvestudio.workflow.spec", "ModelRef"),
    "PolynomialRef": ("curvestudio.workflow.spec", "PolynomialRef"),
    "RegisteredRef": ("curvestudio.workflow.spec", "RegisteredRef"),
}

__all__ = [
    "MAX_PREDICT_POINTS",
    "AutoFitConfig",
    "CurveSamples",
    "CustomRef",
    "DataSnapshot",
    "FitBundle",
    "FitSpec",
    "ImportIssue",
    "ImportLimits",
    "ImportOutcome",
    "ModelInfo",
    "ModelRef",
    "ParameterInfo",
    "PolynomialRef",
    "Prediction",
    "RegisteredRef",
    "WorkflowError",
    "bundle_for_candidate",
    "check_spec",
    "fit_dataset",
    "fit_view",
    "fitter_for",
    "format_equation",
    "get_model",
    "import_dataset",
    "list_models",
    "predict",
    "run_autofit",
    "snapshot_xy",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
