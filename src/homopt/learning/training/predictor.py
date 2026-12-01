"""Training routines for neural decision predictors."""

from __future__ import annotations

import torch
import torch.nn as nn

from homopt.models.nn import DecisionPredictorNet, load_decision_predictor, save_decision_predictor
from homopt.problems.evaluation import evaluate_parametric_constraint_violation
from homopt.utils import set_global_seed, synchronized_perf_counter

from .cache import build_training_payload, load_or_train_mapping, training_identity_path
from .utils import (
    build_adamw_with_step_scheduler,
    draw_batch_indices,
    parse_train_loop_config,
    resolve_training_input,
)


PREDICTOR_TRAINING_SCHEMA = "decision_predictor_explicit_width_v2"


def build_predictor_training_payload(problem_args, model_args, train_args, *, ensure_results_save_freq=False):
    """Build the canonical training payload for neural decision predictors."""

    payload = build_training_payload(
        problem_args,
        model_args,
        train_args,
        problem_key="problem_config",
        model_key="predictor_model_config",
        ensure_results_save_freq=ensure_results_save_freq,
    )
    payload["predictor_training_schema"] = PREDICTOR_TRAINING_SCHEMA
    return payload


def _center_target_for_inputs(data, input_tensor, *, device, dtype):
    input_tensor = input_tensor.to(device=device, dtype=dtype)
    if hasattr(data, "partial_dim"):
        u_center = torch.zeros(
            input_tensor.shape[0],
            int(data.partial_dim),
            dtype=dtype,
            device=device,
        )
        y_partial = data.scale(input_tensor, u_center)
        return data.complete_partial(input_tensor, y_partial)
    center = torch.as_tensor(data.fixed_x0, dtype=dtype, device=device).view(1, -1)
    return center.expand(input_tensor.shape[0], -1)


def _with_predictor_training_identity(args, solver_target_provider):
    """Invalidate pre-contract checkpoints and identify the injected target route."""

    payload = {**args, "predictor_training_schema": PREDICTOR_TRAINING_SCHEMA}
    if payload["predictor_model_config"].get("supervise_target") in {"solver", "exact_solver"}:
        if solver_target_provider is None:
            raise ValueError("Solver-target predictor training requires a solver_target_provider.")
        payload["solver_target_provider"] = (
            f"{solver_target_provider.__module__}.{solver_target_provider.__qualname__}"
        )
    return payload


def train_decision_predictor(
    data,
    args,
    save_dir,
    input_tensor=None,
    target_decision=None,
    training_batch_provenance=None,
    solver_target_provider=None,
):
    paras = dict(args["predictor_model_config"])
    if "training_seed" not in paras:
        raise ValueError("predictor training requires explicit predictor_train_config.training_seed.")
    training_seed = int(paras["training_seed"])
    set_global_seed(training_seed)
    training_start = synchronized_perf_counter(data.device)
    loop = parse_train_loop_config(paras)
    runtime_device = loop["runtime_device"]
    runtime_dtype = loop["runtime_dtype"]
    training_sample = loop["training_sample"]
    batch_size = loop["batch_size"]
    total_iteration = loop["total_iteration"]
    pre_training = loop["pre_training"]
    results_save_freq = loop["results_save_freq"]
    approach = str(paras.get("approach", "supervise")).strip().lower()
    if approach not in {"supervise", "unsupervise"}:
        raise ValueError(f"Unsupported predictor training approach: {approach}")
    supervise_target_raw = paras.get("supervise_target")
    if approach == "supervise" and supervise_target_raw is None:
        raise ValueError("predictor_model_config must set supervise_target for supervised predictor training.")
    supervise_target = None if supervise_target_raw is None else str(supervise_target_raw).strip().lower()
    if supervise_target in {"solver", "exact_solver"} and solver_target_provider is None:
        raise ValueError("Solver-target predictor training requires a solver_target_provider.")

    if input_tensor is None and supervise_target in {"dataset", "reference", "sample"}:
        if not hasattr(data, "sample_supervised_instances"):
            raise ValueError(f"{type(data).__name__} does not provide supervised dataset targets.")
        input_tensor, target_decision = data.sample_supervised_instances(
            n_samples=training_sample,
            seed=training_seed,
            device=runtime_device,
            dtype=runtime_dtype,
        )
        input_tensor = input_tensor.to(device=runtime_device, dtype=runtime_dtype)
        target_decision = target_decision.to(device=runtime_device, dtype=runtime_dtype)
        training_sample = int(input_tensor.shape[0])
        batch_size = min(int(batch_size), training_sample)
    else:
        input_tensor, training_sample, batch_size = resolve_training_input(
            data,
            input_tensor=input_tensor,
            training_sample=training_sample,
            batch_size=batch_size,
            sample_obj=(approach == "unsupervise"),
            seed=training_seed,
            runtime_device=runtime_device,
            runtime_dtype=runtime_dtype,
        )
    if target_decision is not None:
        target_decision = target_decision.to(device=runtime_device, dtype=runtime_dtype)
        if int(target_decision.shape[0]) != int(input_tensor.shape[0]):
            raise ValueError(
                "Predictor training targets must align with the explicit training batch: "
                f"inputs={int(input_tensor.shape[0])}, targets={int(target_decision.shape[0])}."
            )
    model_input = input_tensor.reshape(input_tensor.shape[0], -1)
    in_dim = int(model_input.shape[-1])
    out_dim = int(getattr(data, "partial_dim", data.nvar))
    hidden_dim = int(paras.get("h_dim", 64))
    num_layer = int(paras.get("num_layer", 3))
    model = DecisionPredictorNet(
        in_dim,
        out_dim,
        hidden_dim,
        num_layer,
        outact=paras.get("outact", "tanh"),
        dropout=float(paras.get("dropout", 0.1)),
    ).to(device=runtime_device, dtype=runtime_dtype)

    fallback_target = None
    solver_target_provenance = None
    if supervise_target in {"fixed_center", "center"}:
        fallback_target = _center_target_for_inputs(
            data,
            input_tensor,
            device=runtime_device,
            dtype=runtime_dtype,
        )
        target_decision = fallback_target
    elif supervise_target in {"dataset", "reference", "sample"}:
        if target_decision is None:
            raise ValueError("Dataset supervise_target requires training inputs sampled from the problem dataset.")
    elif supervise_target in {"solver", "exact_solver"}:
        fallback_target = _center_target_for_inputs(
            data,
            input_tensor,
            device=runtime_device,
            dtype=runtime_dtype,
        )
        target_resource = solver_target_provider(
            problem_family=data,
            input_tensor=input_tensor,
            solver_name=str(paras.get("solver_name", "auto")),
            solver_options=dict(paras.get("solver_options", {})),
            allow_fallback=bool(paras.get("allow_target_fallback", False)),
            fallback_target=fallback_target,
        )
        target_decision = torch.as_tensor(
            target_resource["decisions"], device=runtime_device, dtype=runtime_dtype,
        )
        if target_decision.shape != fallback_target.shape or not bool(torch.isfinite(target_decision).all()):
            raise ValueError("Solver target provider must return finite, batch-aligned decisions.")
        solver_target_provenance = dict(target_resource["provenance"])
    elif supervise_target is None and approach == "unsupervise":
        target_decision = None
    else:
        raise ValueError(f"Unsupported predictor supervise_target: {supervise_target}")

    optimizer, scheduler = build_adamw_with_step_scheduler(
        paras,
        model,
        total_iteration=total_iteration,
        default_lr=1e-4,
        weight_decay=1e-5,
    )
    supervise_loss_fn = nn.HuberLoss()

    train_loss_list = []
    penalty_list = []
    objective_list = []
    supervision_loss_list = []
    training_time_list = []

    for iteration in range(pre_training):
        if target_decision is None:
            raise ValueError("pre_training requires a supervised predictor target.")
        batch_idx = draw_batch_indices(training_sample, batch_size)
        input_batch = input_tensor[batch_idx]
        model_input_batch = model_input[batch_idx]
        pred_u = model(model_input_batch)
        pred_y_partial = data.scale(input_batch, pred_u)
        pred_y = data.complete_partial(input_batch, pred_y_partial)
        loss = supervise_loss_fn(pred_y, target_decision[batch_idx])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if iteration % 1000 == 0:
            print(f"Predictor pre-training {iteration}: loss={loss.detach().item():.6f}", end="\r")

    for iteration in range(total_iteration):
        start = synchronized_perf_counter(runtime_device)
        model.train()
        batch_idx = draw_batch_indices(training_sample, batch_size)
        input_batch = input_tensor[batch_idx]
        model_input_batch = model_input[batch_idx]
        pred_u = model(model_input_batch)
        pred_y_partial = data.scale(input_batch, pred_u)
        pred_y = data.complete_partial(input_batch, pred_y_partial)

        violation = evaluate_parametric_constraint_violation(
            data,
            data.constraint_residual_xy(input_batch, pred_y, clip=False),
        )
        penalty_loss = violation.sum(dim=1).mean()
        objective_loss = data.objective_xy(input_batch, pred_y).view(-1).mean()
        if target_decision is None:
            supervision_loss = torch.zeros((), device=runtime_device, dtype=runtime_dtype)
        else:
            supervision_loss = supervise_loss_fn(pred_y, target_decision[batch_idx])

        if approach == "supervise":
            train_loss = supervision_loss + float(paras.get("w_ineq", 1e-3)) * penalty_loss
        else:
            train_loss = (
                float(paras.get("w_ineq", 1e-3)) * penalty_loss
                + float(paras.get("w_obj", 1e-2)) * objective_loss
            )

        train_loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        train_loss_list.append(float(train_loss.detach().cpu().item()))
        penalty_list.append(float(penalty_loss.detach().cpu().item()))
        objective_list.append(float(objective_loss.detach().cpu().item()))
        supervision_loss_list.append(float(supervision_loss.detach().cpu().item()))
        training_time_list.append(float(synchronized_perf_counter(runtime_device) - start))

        if iteration % results_save_freq == 0:
            save_decision_predictor(model, save_dir, filename="decision_predictor_partial.pt")
            print(
                "Predictor iteration: {}/{}, loss: {:.4f}, penalty: {:.4f}, objective: {:.4f}".format(
                    iteration,
                    total_iteration,
                    train_loss_list[-1],
                    penalty_list[-1],
                    objective_list[-1],
                )
            )

    model.eval()
    training_total_time_sec = float(synchronized_perf_counter(runtime_device) - training_start)
    training_record = {
        "approach": approach,
        "supervise_target": supervise_target,
        "training_seed": training_seed,
        "training_instance_batch": training_batch_provenance,
        "train_loss_list": train_loss_list,
        "penalty_list": penalty_list,
        "objective_list": objective_list,
        "supervision_loss_list": supervision_loss_list,
        "training_time_list": training_time_list,
        "training_total_time_sec": training_total_time_sec,
    }
    if solver_target_provenance is not None:
        training_record["solver_target_success_rate"] = solver_target_provenance["success_rate"]
        training_record["solver_target_provenance"] = solver_target_provenance
    return model, training_record


def load_or_train_decision_predictor(
    data,
    args,
    save_dir,
    *,
    retrain=False,
    input_tensor=None,
    target_decision=None,
    training_batch_provenance=None,
    solver_target_provider=None,
):
    args = _with_predictor_training_identity(args, solver_target_provider)
    return load_or_train_mapping(
        data=data,
        args=args,
        save_dir=save_dir,
        retrain=retrain,
        model_filename="decision_predictor.pt",
        record_filename="decision_predictor_training_record.npy",
        load_fn=load_decision_predictor,
        save_fn=save_decision_predictor,
        train_fn=lambda family, payload, target_dir: train_decision_predictor(
            family,
            payload,
            target_dir,
            input_tensor=input_tensor,
            target_decision=target_decision,
            training_batch_provenance=training_batch_provenance,
            solver_target_provider=solver_target_provider,
        ),
    )


def prepare_decision_predictor(
    data,
    *,
    problem_args,
    model_args,
    train_args,
    save_dir,
    retrain=False,
    runtime_device=None,
    runtime_dtype=None,
    ensure_results_save_freq=False,
    training_instance_batch=None,
    training_target_decision=None,
    solver_target_provider=None,
):
    """Build payload and load/train a neural decision predictor."""

    model_payload = dict(model_args or {})
    if runtime_device is not None:
        model_payload["device"] = str(runtime_device)
    if runtime_dtype is not None:
        model_payload["dtype"] = runtime_dtype
    payload = build_predictor_training_payload(
        problem_args,
        model_payload,
        train_args,
        ensure_results_save_freq=ensure_results_save_freq,
    )
    payload = _with_predictor_training_identity(payload, solver_target_provider)
    training_batch_provenance = None
    training_input_tensor = None
    if training_instance_batch is not None:
        from homopt.problems.instances import instance_batch_provenance

        training_batch_provenance = instance_batch_provenance(training_instance_batch)
        payload["training_data_provenance"] = training_batch_provenance
        training_input_tensor = training_instance_batch.inputs
    model, training_record, model_path, record_path = load_or_train_decision_predictor(
        data,
        payload,
        save_dir,
        retrain=retrain,
        input_tensor=training_input_tensor,
        target_decision=training_target_decision,
        training_batch_provenance=training_batch_provenance,
        solver_target_provider=solver_target_provider,
    )
    return {
        "payload": payload,
        "model": model,
        "training_record": training_record,
        "model_path": model_path,
        "record_path": record_path,
        "identity_path": training_identity_path(save_dir, model_path.name),
    }


__all__ = [
    "build_predictor_training_payload",
    "load_or_train_decision_predictor",
    "prepare_decision_predictor",
    "train_decision_predictor",
]
