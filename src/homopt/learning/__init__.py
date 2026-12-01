"""Learning-based prediction and refinement namespace."""

from __future__ import annotations

from importlib import import_module


_SYMBOL_TO_TARGET = {
    "BasePredictor": ("homopt.learning.base", "BasePredictor"),
    "BaseRefiner": ("homopt.learning.base", "BaseRefiner"),
    "BisectionConfig": ("homopt.learning.bisection", "BisectionConfig"),
    "BisectionResult": ("homopt.learning.bisection", "BisectionResult"),
    "ConstantDecisionPredictor": ("homopt.learning.predictors", "ConstantDecisionPredictor"),
    "ConstantPredictor": ("homopt.learning.predictors", "ConstantPredictor"),
    "DiffProjectionRefiner": ("homopt.learning.refiners", "DiffProjectionRefiner"),
    "ExactSolverProjectionRefiner": ("homopt.learning.refiners", "ExactSolverProjectionRefiner"),
    "HomeomorphicProjectionRefiner": ("homopt.learning.refiners", "HomeomorphicProjectionRefiner"),
    "IPNNBisectionRefiner": ("homopt.learning.refiners", "IPNNBisectionRefiner"),
    "InitializedOptSolverRefiner": ("homopt.learning.refiners", "InitializedOptSolverRefiner"),
    "IdentityRefiner": ("homopt.learning.refiners", "IdentityRefiner"),
    "NeuralDecisionPredictor": ("homopt.learning.predictors", "NeuralDecisionPredictor"),
    "PredictionResult": ("homopt.learning.base", "PredictionResult"),
    "ProjectionRefiner": ("homopt.learning.refiners", "ProjectionRefiner"),
    "RayBisectionRefiner": ("homopt.learning.refiners", "RayBisectionRefiner"),
    "bisect_segment": ("homopt.learning.bisection", "bisect_segment"),
    "build_learning_mapping_payload": ("homopt.learning.training", "build_learning_mapping_payload"),
    "build_inn_runtime_args": ("homopt.learning.training", "build_inn_runtime_args"),
    "build_predictor_training_payload": ("homopt.learning.training", "build_predictor_training_payload"),
    "build_training_payload": ("homopt.learning.training", "build_training_payload"),
    "load_or_train_decision_predictor": ("homopt.learning.training", "load_or_train_decision_predictor"),
    "load_or_train_learning_mapping": ("homopt.learning.training", "load_or_train_learning_mapping"),
    "load_or_train_mapping": ("homopt.learning.training", "load_or_train_mapping"),
    "load_or_train_inn_mapping": ("homopt.learning.training", "load_or_train_inn_mapping"),
    "load_or_train_ipnn_mapping": ("homopt.learning.training", "load_or_train_ipnn_mapping"),
    "normalize_mapping_type": ("homopt.learning.training", "normalize_mapping_type"),
    "normalize_diff_projection_config": ("homopt.learning.refiners", "normalize_diff_projection_config"),
    "prepare_learning_mapping": ("homopt.learning.training", "prepare_learning_mapping"),
    "prepare_decision_predictor": ("homopt.learning.training", "prepare_decision_predictor"),
    "save_training_record": ("homopt.learning.training", "save_training_record"),
    "summarize_prediction_decisions": ("homopt.learning.eval", "summarize_prediction_decisions"),
    "summarize_prediction_route": ("homopt.learning.eval", "summarize_prediction_route"),
    "train_decision_predictor": ("homopt.learning.training", "train_decision_predictor"),
    "train_ipnn_mapping": ("homopt.learning.training", "train_ipnn_mapping"),
    "train_mdh_mapping": ("homopt.learning.training", "train_mdh_mapping"),
    "training_time_from_record": ("homopt.learning.training", "training_time_from_record"),
    "unsupervised_training_mdh": ("homopt.learning.training", "unsupervised_training_mdh"),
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
