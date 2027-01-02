"""Model layer: declarative model specifications and their registry."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CustomModelDefinition": ("curvestudio.models.custom", "CustomModelDefinition"),
    "ParameterDefinition": ("curvestudio.models.custom", "ParameterDefinition"),
    "build_custom_model": ("curvestudio.models.custom", "build_custom_model"),
    "GuessRule": ("curvestudio.models.guess", "GuessRule"),
    "guess_from_rules": ("curvestudio.models.guess", "guess_from_rules"),
    "rules_guess": ("curvestudio.models.guess", "rules_guess"),
    "PluginError": ("curvestudio.models.registry", "PluginError"),
    "PluginFailure": ("curvestudio.models.registry", "PluginFailure"),
    "family_errors": ("curvestudio.models.registry", "family_errors"),
    "get_model": ("curvestudio.models.registry", "get_model"),
    "list_model_ids": ("curvestudio.models.registry", "list_model_ids"),
    "list_models": ("curvestudio.models.registry", "list_models"),
    "load_plugins": ("curvestudio.models.registry", "load_plugins"),
    "plugin_failures": ("curvestudio.models.registry", "plugin_failures"),
    "register": ("curvestudio.models.registry", "register"),
    "register_family": ("curvestudio.models.registry", "register_family"),
    "ModelExample": ("curvestudio.models.spec", "ModelExample"),
    "ModelSpec": ("curvestudio.models.spec", "ModelSpec"),
    "Parameter": ("curvestudio.models.spec", "Parameter"),
    "format_equation": ("curvestudio.models.spec", "format_equation"),
}

__all__ = [
    "CustomModelDefinition",
    "GuessRule",
    "ModelExample",
    "ModelSpec",
    "Parameter",
    "ParameterDefinition",
    "PluginError",
    "PluginFailure",
    "build_custom_model",
    "family_errors",
    "format_equation",
    "get_model",
    "guess_from_rules",
    "list_model_ids",
    "list_models",
    "load_plugins",
    "plugin_failures",
    "register",
    "register_family",
    "rules_guess",
]


def __getattr__(name: str) -> Any:
    if name == "starter":
        return import_module("curvestudio.models.starter")
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    # Preserve the historical side effect of importing curvestudio.models: starter models
    # are registered once any public symbol of the model layer is accessed (while leaving
    # direct imports of curvestudio.models.registry — e.g. catalogue_cache hits — light).
    import_module("curvestudio.models.starter")
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
