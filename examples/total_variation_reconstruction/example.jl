#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using LinearAlgebra
using SparseArrays
import Random

function run_example()
    Random.seed!(1)
    sig = sin.(0:1:8)[1:end-1]
    n = length(sig)
    noise = rand(0:0.1:1, n)
    b = sig .+ noise # raw signal
    λ = 0.5 # l1 smoothing parameter
    
    # construct 1-d finite difference matrix
    D = zeros(Float64, (n-1, n+1))
    inds = map(x -> CartesianIndex(x, x+1), 1:n-1)
    D[inds] .= -1
    inds = map(x -> CartesianIndex(x, x+2), 1:n-1)
    D[inds] .= 1

    program = ConeQP()

    x_diff_l2 = add_variable(program, SecondOrderCone(n+1), n+1) # for l2 term x_diff_l2 = x_est - x_cor
    x_est = add_variable(program, NonNegativeOrthant(n+1), n+1)

    I_n = Matrix{Float64}(I, n, n)
    A = zeros(Float64, (n, n+1))
    A[:, 2:n+1] = I_n
    program = define_program(program,
                minimize(l2(I_n, x_diff_l2) + λ * l1(D, x_est)),
                (A * x_diff_l2) + (-A * x_est) == b[1:end])
    program = build_program(program)

    # matrix sparsity for debugging
    show(stdout, "text/plain", sparse(program.A))
    show(stdout, "text/plain", sparse(program.G))
    show(stdout, "text/plain", sparse(program.P))
    
    solver = Solver(program)
    solver.max_iterations = 10
    solver.min_iterations = 5
    solver.η = nothing
    solver.γ = 1.0
    run_solver(solver, false, false, false)
    x = get_solution(solver)
    return x, program
end

run_example()