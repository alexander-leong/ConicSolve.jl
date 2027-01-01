#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

module ConicSolveADMM

include("prox_types.jl")
include("prox_operators.jl")

using ConicSolve
using LinearAlgebra
using SparseArrays

function get_obj_solution(solver::ConicSolve.Solver, obj_var)
    program = solver.program
    inds = get_inds(program.vars, obj_var)
    x = get_solution(solver)[inds[1]+1:inds[end]]
    return x
end

function run_admm_solver(solver::ConicSolve.Solver,
                         g,
                         obj_var,
                         max_iterations::Int=4,
                         min_iterations::Int=4,
                         ϵ::Float64=1e-2)
    i = 1
    program = solver.program
    solver.presolve_scaling_method = "none"
    inds = get_inds(program.vars, obj_var)
    u = zeros(Float64, length(inds)-1)
    z = zeros(Float64, length(inds)-1)
    ConicSolve.run_solver(solver, false, false, false)
    statuses = []
    @info "Initialized ADMM"
    while true
        @info "ADMM iteration $(i)"
        if i <= 2
            solver = Solver(get_prox_cone_prog(z - u, solver.program, obj_var, g.λ))
            solver.max_iterations = max_iterations
            solver.min_iterations = min_iterations
            solver.η = 0.0
            solver.γ = 1.0
            initialize!(solver)

            # matrix sparsity for debugging
            show(stdout, "text/plain", sparse(solver.program.A))
            show(stdout, "text/plain", sparse(solver.program.G))
            show(stdout, "text/plain", sparse(solver.program.P))

            x = get_solution(program)
            warm_start!(solver, solver.program.KKT_x)
            optimize_main!(solver, nothing)
        elseif i > 2
            @info "ADMM successfully terminated"
            return
        end
        x = get_obj_solution(solver, obj_var)
        status = get_solver_status(solver)
        push!(statuses, status)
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
    return statuses
end

function get_prox_cone_prog(v::Vector{Float64}, program::ConeQP, obj_var, λ)
    n = get_size(obj_var)
    prox_f_qp = ConeQP()
    num_vars = get_size(program.vars)
    # copy vars to prox program
    for cone in program.vars.cones
        add_variable(prox_f_qp, cone, cone.p)
        println(cone.p)
    end
    # add additional prox vars
    add_variable(prox_f_qp, SecondOrderCone(n), n)

    # set value of v for evaluating prox objective
    prox_f_qp.A = zeros(Float64, ((n-1), num_vars+n))
    I_n = Matrix{Float64}(I, (n-1, n-1))
    I_n = [zeros(Float64, n-1) I_n]
    offset = num_vars
    prox_f_qp.A[1:n-1, offset+1:end] = I_n
    inds = get_inds(program.vars, obj_var)
    prox_f_qp.A[1:end, inds] = I_n
    prox_f_qp.A[1:end, offset+1:end] = -I_n
    m = size(program.A, 1)
    A = zeros(Float64, (m, num_vars+n))
    A[:, 1:size(program.A, 2)] = program.A
    prox_f_qp.A = [A; prox_f_qp.A]
    prox_f_qp.b = [program.b..., v...]

    # default inequality constraint Gx + s = h, s >= 0; s = x;
    prox_f_qp.G = -Matrix{Float64}(I, (n, n))
    prox_f_qp.G = collect(blockdiag(sparse(program.G), sparse(prox_f_qp.G)))
    prox_f_qp.h = [program.h..., zeros(Float64, n)...]

    # express (1/2λ)(||x-v||_2)^2 term in prox_{λf}(v) objective
    # (||x-v||_2)^2 expressed as x^2 - 2xv + v^2
    prox_f_qp.P = collect(blockdiag(sparse(program.P), sparse(zeros(Float64, (n, n)))))

    # set c^Tx of cone qp objective
    c = zeros(Float64, num_vars+n)
    c[1:length(program.c)] = program.c
    c[num_vars+1] = 1/2*λ
    prox_f_qp.c = c
    return prox_f_qp
end

export run_admm_solver
export get_prox_cone_prog

export L1ProxObjective
export L2ProxObjective
export FrobeniusNormProxObjective
export NuclearNormProxObjective
export run_admm_solver

end