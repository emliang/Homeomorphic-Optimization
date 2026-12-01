"""Explicit gauge forward-state construction."""

from __future__ import annotations

import torch

from .constants import FAMILY_BOX_LOWER, FAMILY_BOX_UPPER, FAMILY_GENERAL, FAMILY_LINEAR, FAMILY_QUAD, FAMILY_SOC
from .constraints import explicit_candidate_cache
from .gradients import best_beta_gradient_u, smooth_polynomial_beta_gradient_u


def smooth_boundary_candidate_table(
    candidate_cache,
    *,
    general_beta=None,
    batch_size,
    device,
    smooth_family_codes=None,
    smooth_candidate_index=None,
):
    """Flatten smooth boundary candidates in the one canonical family order."""

    beta_columns = []
    family_codes = []
    index_columns = []

    def append_candidate(beta, family_code):
        if beta is None:
            return
        beta = beta.view(batch_size, -1)
        beta_columns.append(beta)
        if smooth_family_codes is None:
            family_codes.extend([family_code] * beta.shape[1])
        if smooth_candidate_index is None:
            index_columns.append(
                torch.arange(beta.shape[1], device=device, dtype=torch.long)
                .view(1, -1)
                .expand(batch_size, -1)
            )

    append_candidate(candidate_cache.get("alpha_lin"), FAMILY_LINEAR)
    append_candidate(candidate_cache.get("alpha_box_lower"), FAMILY_BOX_LOWER)
    append_candidate(candidate_cache.get("alpha_box_upper"), FAMILY_BOX_UPPER)
    append_candidate(candidate_cache.get("alpha_soc"), FAMILY_SOC)
    append_candidate(candidate_cache.get("alpha_quad"), FAMILY_QUAD)
    append_candidate(general_beta, FAMILY_GENERAL)
    if not beta_columns:
        raise ValueError("No supported constraints available for smooth gauge evaluation.")

    candidate_beta = torch.cat(beta_columns, dim=1)
    if smooth_family_codes is not None and smooth_candidate_index is not None:
        candidate_family = smooth_family_codes.view(1, -1).expand(batch_size, -1)
        candidate_index = smooth_candidate_index.view(1, -1).expand(batch_size, -1)
    else:
        candidate_index = torch.cat(index_columns, dim=1)
        family_code_tensor = torch.tensor(family_codes, device=device, dtype=torch.long)
        candidate_family = family_code_tensor.view(1, -1).expand(batch_size, -1)
    return candidate_beta, candidate_family, candidate_index


def select_smooth_boundary_candidates(
    candidate_beta,
    *,
    eps,
    smooth_scope,
    smooth_tie_tol,
    smooth_temperature,
):
    """Select and smooth one canonical flattened boundary-candidate table."""

    if smooth_scope not in {"active", "all"}:
        raise ValueError("smooth_scope must be one of: 'active', 'all'.")
    valid_candidate = torch.isfinite(candidate_beta) & (candidate_beta > eps)
    if not valid_candidate.any(dim=1).all():
        raise ValueError("No valid positive boundary candidate found.")
    finite_candidate_beta = torch.where(
        valid_candidate,
        candidate_beta,
        torch.full_like(candidate_beta, float("-inf")),
    )
    hard_beta, winner = torch.max(finite_candidate_beta, dim=1, keepdim=True)
    if smooth_scope == "active":
        active_mask = valid_candidate & (candidate_beta >= hard_beta - float(smooth_tie_tol))
    else:
        active_mask = valid_candidate
    shifted = torch.where(
        active_mask,
        (candidate_beta - hard_beta) / float(smooth_temperature),
        torch.full_like(candidate_beta, float("-inf")),
    )
    return {
        "beta": hard_beta + float(smooth_temperature) * torch.logsumexp(shifted, dim=1, keepdim=True),
        "hard_beta": hard_beta,
        "winner": winner,
        "active_mask": active_mask,
        "weights": torch.softmax(shifted, dim=1),
    }


def explicit_forward_state(
    z,
    *,
    center,
    eps,
    smooth_tie_tol=None,
    smooth_temperature=1e-4,
    smooth_scope="all",
    A,
    inv_slack,
    inv_lower_denom,
    inv_upper_denom,
    G,
    C,
    Gx0,
    Cx0,
    soc_gradB_const,
    soc_Ccoef,
    Qsym,
    pq,
    quad_gradB_const,
    quad_Ccoef,
    general_beta=None,
    general_grad_u=None,
    smooth_family_codes=None,
    smooth_candidate_index=None,
):
    batch_size, nvar = z.shape
    device, dtype = z.device, z.dtype
    batch_index = torch.arange(batch_size, device=device)
    raw_r = torch.norm(z, dim=1, p=2, keepdim=True)
    center_mask = raw_r <= eps
    r = raw_r.clamp_min(eps)
    u = z / r
    if center_mask.any():
        fallback_u = torch.zeros_like(u)
        fallback_u[:, 0] = 1
        u = torch.where(center_mask, fallback_u, u)

    best_beta = None
    best_family = None
    best_index = None
    smooth_enabled = smooth_tie_tol is not None
    # General-convex candidates come from bisection, so their radial
    # derivative—and every competing candidate in the same map—is evaluated
    # by the implicit rule.  Purely analytic maps retain the vectorized
    # closed-form path.
    gradient_rule = "implicit" if general_beta is not None else "polynomial"
    if smooth_scope not in {"active", "all"}:
        raise ValueError("smooth_scope must be one of: 'active', 'all'.")

    reduce_mode = "full" if smooth_enabled else "winner"
    candidate_cache = explicit_candidate_cache(
        u,
        eps=eps,
        A=A,
        inv_slack=inv_slack,
        inv_lower_denom=inv_lower_denom,
        inv_upper_denom=inv_upper_denom,
        G=G,
        C=C,
        Gx0=Gx0,
        Cx0=Cx0,
        soc_Ccoef=soc_Ccoef,
        Qsym=Qsym,
        quad_gradB_const=quad_gradB_const,
        quad_Ccoef=quad_Ccoef,
        need_grad_aux=not smooth_enabled,
        reduce=reduce_mode,
    )

    beta_columns = []
    family_codes = []
    index_columns = []

    if smooth_enabled:
        candidate_beta, candidate_family, candidate_index = smooth_boundary_candidate_table(
            candidate_cache,
            general_beta=general_beta,
            batch_size=batch_size,
            device=device,
            smooth_family_codes=smooth_family_codes,
            smooth_candidate_index=smooth_candidate_index,
        )
        selection = select_smooth_boundary_candidates(
            candidate_beta,
            eps=eps,
            smooth_scope=smooth_scope,
            smooth_tie_tol=smooth_tie_tol,
            smooth_temperature=smooth_temperature,
        )
        best_beta = selection["beta"]
        hard_pos = selection["winner"]
        active_candidate = selection["active_mask"]
        weights = selection["weights"]
        best_family = candidate_family.gather(1, hard_pos).view(-1)
        best_index = candidate_index.gather(1, hard_pos).view(-1)
        if gradient_rule == "polynomial":
            best_grad_u = smooth_polynomial_beta_gradient_u(
                u,
                candidate_beta=candidate_beta,
                candidate_family=candidate_family,
                candidate_index=candidate_index,
                active_candidate=active_candidate,
                weights=weights,
                candidate_cache=candidate_cache,
                nvar=nvar,
                eps=eps,
                A=A,
                inv_slack=inv_slack,
                inv_lower_denom=inv_lower_denom,
                inv_upper_denom=inv_upper_denom,
                G=G,
                C=C,
                soc_gradB_const=soc_gradB_const,
                soc_Ccoef=soc_Ccoef,
                Qsym=Qsym,
                quad_gradB_const=quad_gradB_const,
                quad_Ccoef=quad_Ccoef,
                general_grad_u=general_grad_u,
            )
        else:
            candidate_cache = explicit_candidate_cache(
                u,
                eps=eps,
                A=A,
                inv_slack=inv_slack,
                inv_lower_denom=inv_lower_denom,
                inv_upper_denom=inv_upper_denom,
                G=G,
                C=C,
                Gx0=Gx0,
                Cx0=Cx0,
                soc_Ccoef=soc_Ccoef,
                Qsym=Qsym,
                quad_gradB_const=quad_gradB_const,
                quad_Ccoef=quad_Ccoef,
                need_grad_aux=True,
                reduce="full",
            )
            best_grad_u = torch.zeros(batch_size, nvar, device=device, dtype=dtype)
            smooth_cache = dict(candidate_cache)
            for active_pos in range(candidate_beta.shape[1]):
                beta_i = torch.where(
                    active_candidate[:, active_pos : active_pos + 1],
                    candidate_beta[:, active_pos : active_pos + 1],
                    torch.ones_like(candidate_beta[:, active_pos : active_pos + 1]),
                )
                smooth_cache["soc_beta"] = beta_i
                smooth_cache["quad_beta"] = beta_i
                family_i = candidate_family[:, active_pos]
                index_i = candidate_index[:, active_pos]
                grad_i = best_beta_gradient_u(
                    u,
                    beta=beta_i,
                    best_family=family_i,
                    best_index=index_i,
                    candidate_cache=smooth_cache,
                    batch_index=batch_index,
                    center=center,
                    nvar=nvar,
                    eps=eps,
                    A=A,
                    inv_slack=inv_slack,
                    inv_lower_denom=inv_lower_denom,
                    inv_upper_denom=inv_upper_denom,
                    G=G,
                    C=C,
                    Gx0=Gx0,
                    soc_gradB_const=soc_gradB_const,
                    soc_Ccoef=soc_Ccoef,
                    Qsym=Qsym,
                    pq=pq,
                    quad_gradB_const=quad_gradB_const,
                    quad_Ccoef=quad_Ccoef,
                    general_grad_u=general_grad_u,
                )
                best_grad_u = best_grad_u + weights[:, active_pos : active_pos + 1] * grad_i

        scaling = torch.ones_like(best_beta) / best_beta.clamp_min(eps)
        x = scaling * z + center
        return {
            "x": x,
            "z": z,
            "u": u,
            "r": r,
            "beta": best_beta,
            "scaling": scaling,
            "best_grad_u": best_grad_u,
            "best_family": best_family,
            "best_index": best_index,
        }

    def _append_candidate(beta, family_code, index):
        beta_columns.append(beta.view(batch_size, 1))
        family_codes.append(family_code)
        index_columns.append(index.view(batch_size, 1))

    local_beta = candidate_cache.get("linear_beta")
    if local_beta is not None:
        _append_candidate(local_beta, FAMILY_LINEAR, candidate_cache["linear_idx"])

    local_beta = candidate_cache.get("box_lower_beta")
    if local_beta is not None:
        _append_candidate(local_beta, FAMILY_BOX_LOWER, candidate_cache["box_lower_idx"])
        _append_candidate(candidate_cache["box_upper_beta"], FAMILY_BOX_UPPER, candidate_cache["box_upper_idx"])

    local_beta = candidate_cache.get("soc_beta")
    if local_beta is not None:
        _append_candidate(local_beta, FAMILY_SOC, candidate_cache["soc_idx"])

    local_beta = candidate_cache.get("quad_beta")
    if local_beta is not None:
        _append_candidate(local_beta, FAMILY_QUAD, candidate_cache["quad_idx"])

    if general_beta is not None:
        general_count = int(general_beta.shape[1])
        general_idx = torch.arange(general_count, device=device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
        beta_columns.append(general_beta)
        family_codes.extend([FAMILY_GENERAL] * general_count)
        index_columns.append(general_idx)

    if beta_columns:
        candidate_beta = torch.cat(beta_columns, dim=1)
        candidate_index = torch.cat(index_columns, dim=1)
        best_beta_flat, best_pos = torch.max(candidate_beta, dim=1)
        gather_pos = best_pos.view(batch_size, 1)
        best_beta = best_beta_flat.view(batch_size, 1)
        family_code_tensor = torch.tensor(family_codes, device=device, dtype=torch.long)
        best_family = family_code_tensor[best_pos]
        best_index = candidate_index.gather(1, gather_pos).view(-1)

    if best_beta is None or best_family is None or best_index is None:
        raise ValueError("No supported constraints available for explicit gauge backward.")
    if (not torch.isfinite(best_beta).all()) or (best_beta <= eps).any():
        raise ValueError("Invalid explicit gauge scaling candidate encountered.")

    best_grad_u = best_beta_gradient_u(
        u,
        beta=best_beta,
        best_family=best_family,
        best_index=best_index,
        candidate_cache=candidate_cache,
        batch_index=batch_index,
        center=center,
        nvar=nvar,
        eps=eps,
        A=A,
        inv_slack=inv_slack,
        inv_lower_denom=inv_lower_denom,
        inv_upper_denom=inv_upper_denom,
        G=G,
        C=C,
        Gx0=Gx0,
        soc_gradB_const=soc_gradB_const,
        soc_Ccoef=soc_Ccoef,
        Qsym=Qsym,
        pq=pq,
        quad_gradB_const=quad_gradB_const,
        quad_Ccoef=quad_Ccoef,
        general_grad_u=general_grad_u,
    )

    beta = best_beta
    scaling = torch.ones_like(beta) / beta.clamp_min(eps)
    x = scaling * z + center
    return {
        "x": x,
        "z": z,
        "u": u,
        "r": r,
        "beta": beta,
        "scaling": scaling,
        "best_grad_u": best_grad_u,
        "best_family": best_family,
        "best_index": best_index,
    }
