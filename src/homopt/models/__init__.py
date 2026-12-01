"""Model namespace."""

from __future__ import annotations

from importlib import import_module


_SYMBOL_TO_TARGET = {
    "AdaptiveCNN": ("homopt.models.adversarial", "AdaptiveCNN"),
    "CubeGaugeCvxINN": ("homopt.models.cvxinn", "CubeGaugeCvxINN"),
    "CvxINN": ("homopt.models.cvxinn", "CvxINN"),
    "DecisionPredictorNet": ("homopt.models.nn", "DecisionPredictorNet"),
    "EMA": ("homopt.models.inn", "EMA"),
    "INN": ("homopt.models.inn", "INN"),
    "IPNN": ("homopt.models.ipnn", "IPNN"),
    "MLP": ("homopt.models.condition", "MLP"),
    "ModelTrainer": ("homopt.models.adversarial", "ModelTrainer"),
    "Mixer": ("homopt.models.condition", "Mixer"),
    "NoiseModule": ("homopt.models.ipnn", "NoiseModule"),
    "PINN": ("homopt.models.condition", "PINN"),
    "QuadMixer": ("homopt.models.condition", "QuadMixer"),
    "ResidualBlock": ("homopt.models.adversarial", "ResidualBlock"),
    "ResBlock": ("homopt.models.condition", "ResBlock"),
    "SphereReparam": ("homopt.models.cvxinn", "SphereReparam"),
    "SphereReparamGaugeCvxINN": ("homopt.models.cvxinn", "SphereReparamGaugeCvxINN"),
    "TanhGaugeCvxINN": ("homopt.models.cvxinn", "TanhGaugeCvxINN"),
    "build_condition_encoder": ("homopt.models.condition", "build_condition_encoder"),
    "build_model": ("homopt.models.adversarial", "build_model"),
    "combine_local_stretch_objective": ("homopt.models.local_stretch", "combine_local_stretch_objective"),
    "cube_compactify": ("homopt.models.cvxinn", "cube_compactify"),
    "cube_decompactify": ("homopt.models.cvxinn", "cube_decompactify"),
    "initialize_inn_as_identity": ("homopt.models.inn", "initialize_inn_as_identity"),
    "load_decision_predictor": ("homopt.models.nn", "load_decision_predictor"),
    "load_inn_mapping": ("homopt.models.inn", "load_inn_mapping"),
    "load_ipnn_mapping": ("homopt.models.ipnn", "load_ipnn_mapping"),
    "local_log_stretch_loss": ("homopt.models.local_stretch", "local_log_stretch_loss"),
    "normalize_condition_encoder_type": ("homopt.models.condition", "normalize_condition_encoder_type"),
    "radial_compactify": ("homopt.models.cvxinn", "radial_compactify"),
    "radial_decompactify": ("homopt.models.cvxinn", "radial_decompactify"),
    "save_decision_predictor": ("homopt.models.nn", "save_decision_predictor"),
    "save_inn_mapping": ("homopt.models.inn", "save_inn_mapping"),
    "save_ipnn_mapping": ("homopt.models.ipnn", "save_ipnn_mapping"),
    "train_cvxinn_min_distortion": ("homopt.models.cvxinn", "train_cvxinn_min_distortion"),
}


def __getattr__(name):
    if name not in _SYMBOL_TO_TARGET:
        raise AttributeError(name)
    module_name, attr_name = _SYMBOL_TO_TARGET[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = list(_SYMBOL_TO_TARGET)
