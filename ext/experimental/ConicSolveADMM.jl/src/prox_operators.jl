#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

function eval_prox(obj_fn::QuadraticProxObjective, v)
    return (I + λ * A) \ (v - λ * b)
end

function eval_prox(obj_fn::AffineSetProxObjective, v)
    return v - pinv(A) * (A * v - b)
end

function eval_prox(obj_fn::HalfspaceProxObjective, v)
    u_pos = maximum(a' * v - b, 0)
    return v - (u_pos / norm(a, 2)^2 * a)
end

function eval_prox(obj_fn::BoxProxObjective, v)
    if l <= v <= u
        return v
    elseif v <= l
        return l
    else
        return u
    end
end

function eval_prox(obj_fn::NonNegativeOrthantProxObjective, v)
    for i in eachindex(v)
        v[i] = maximum(0, v[i])
    end
end

function eval_prox(obj_fn::SecondOrderConeProxObjective, v)
    norm_v = norm(v, 2)
    if norm_v <= -s
        return 0
    elseif norm_v <= s
        v[1] = s
        return v
    else
        c = (1/2) * (1 + (s/norm_v))
        v[1] = c * norm_v
        v[2:end] *= c
    end
end

function eval_prox(obj_fn::PSDConeProxObjective, V)
    λs, vs = eigen(V)
    V_pos = zeros(Float64, size(V))
    for (i, λ) in enumerate(λs)
        if λ > 0
            V_pos += λ * vs[i] * vs[i]'
        end
    end
    return V_pos
end

function eval_prox(obj_fn::L1ProxObjective, v)
    λ = obj_fn.λ
    for i in eachindex(v)
        if v[i] >= λ
            v[i] -= λ
        elseif abs(v[i]) <= λ
            v[i] = 0
        else
            v[i] += λ
        end
    end
    return v
end

function eval_prox(obj_fn::L2ProxObjective, v)
    norm_v = norm(v, 2)
    if norm_v >= λ
        return (1 - (λ/norm_v)) * v
    else
        return 0
    end
end

function eval_prox(obj_fn::FrobeniusNormProxObjective, A)
    norm_F = sqrt(tr(A' * A))
    if norm_F >= λ
        return (1 - (λ/norm_F)) * A
    else
        return zeros(Float64, size(A))
    end
end

function eval_prox(obj_fn::NuclearNormProxObjective, A)
    U, S, Vt = svd(A)
    A_pos = zeros(Float64, size(A))
    for (i, σ_i) in enumerate(S)
        A_pos += maximum(σ_i - λ, 0) * U[i] * Vt[i]
    end
    return A_pos
end