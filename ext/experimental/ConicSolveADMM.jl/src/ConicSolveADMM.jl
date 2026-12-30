#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

module ConicSolveADMM

using ConicSolve
using LinearAlgebra

abstract type ProxObjective
end

mutable struct ConeQPProxObjective <: ProxObjective
end

mutable struct QuadraticProxObjective <: ProxObjective
    A
    b
    λ
end

mutable struct AffineSetProxObjective <: ProxObjective
    A
    b
end

mutable struct HalfspaceProxObjective <: ProxObjective
    a
    b
end

mutable struct BoxProxObjective <: ProxObjective
    l
    u
end

mutable struct NonNegativeOrthantProxObjective <: ProxObjective
end

mutable struct SecondOrderConeProxObjective <: ProxObjective
    s
end

mutable struct PSDConeProxObjective <: ProxObjective
end

mutable struct L1ProxObjective <: ProxObjective
    λ
end

mutable struct L2ProxObjective <: ProxObjective
    λ
end

mutable struct FrobeniusNormProxObjective <: ProxObjective
    λ
end

mutable struct NuclearNormProxObjective <: ProxObjective
    λ
end

function run_admm_solver(solver::ConicSolve.Solver,
                         g::ProxObjective,
                         max_iterations::Int=5,
                         ϵ::Float64=1e-2)
    i = 1
    program = solver.program
    n = get_size(program.vars)
    u = zeros(Float64, n)
    z = zeros(Float64, n)
    @info "Initialized ADMM"
    while true
        @info "ADMM iteration $(i)"
        solver.program = get_cone_prog(z - u, solver.program)
        ConicSolve.run_solver(solver, false, false, false)
        x = get_solution(solver)
        status = get_solver_status(solver)
        if status.status_termination == ConicSolve.INFEASIBLE
            @info "Failed to produce feasible solution during ADMM iteration, exiting"
            break
        end
        z = eval_prox(g, x + u)
        u = u + x - z
        if i == max_iterations
            @info "Max iterations reached, exiting"
            break
        end
        if norm(x - z, 2) <= ϵ
            @info "Convergence reached, exiting"
            break
        end
        i += 1
    end
end

function get_cone_prog(v::Vector{Float64}, program::ConeQP)
    prox_f_qp = ConeQP()
    num_vars = get_size(prox_f_qp.vars) * 2

    # set value of v for evaluating prox objective
    prox_f_qp.A = zeros(Float64, (num_vars÷2, num_vars))
    prox_f_qp.A[:, num_vars÷2+1:end] = Matrix{Float64}(I, (num_vars÷2, num_vars÷2))
    prox_f_qp.b = v

    # default inequality constraint Gx + s = h, s >= 0; s = x;
    prox_f_qp.G = -Matrix{Float64}(I, (num_vars, num_vars))
    prox_f_qp.h = zeros(Float64, size(prox_f_qp.G, 1))

    # express (1/2λ)(||x-v||_2)^2 term in prox_{λf}(v) objective
    # (||x-v||_2)^2 expressed as x^2 - 2xv + v^2
    prox_f_qp.P = zeros(Float64, (num_vars, num_vars))
    prox_f_qp.P[1:num_vars÷2, 1:num_vars÷2] = 1 / (2*λ) * Matrix{Float64}(I, (num_vars÷2, num_vars÷2))
    prox_f_qp.P[num_vars÷2+1:end, num_vars÷2+1:end] = -1 / (2*λ) * Matrix{Float64}(I, (num_vars÷2, num_vars÷2))
    for i in 1:num_vars÷2
        prox_f_qp.P[i, num_vars÷2+i] = -1 / (2*λ)
        prox_f_qp.P[num_vars÷2+i, i] = -1 / (2*λ)
    end

    # set c^Tx of cone qp objective
    c = zeros(Float64, num_vars)
    c[1:length(program.c)] = program.c
    prox_f_qp.c = c
    return prox_f_qp
end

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

export L1ProxObjective
export L2ProxObjective
export FrobeniusNormProxObjective
export NuclearNormProxObjective
export run_admm_solver

end