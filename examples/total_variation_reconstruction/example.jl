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
    b = sig .+ rand(0:0.1:1, n) # signal + random noise
    λ = 1. # smoothing parameter
    
    # construct 1-d finite difference matrix
    D = zeros(Float64, (n-1, n+1))
    inds = map(x -> CartesianIndex(x, x+1), 1:n-1)
    D[inds] .= -1
    inds = map(x -> CartesianIndex(x, x+2), 1:n-1)
    D[inds] .= 1

    program = ConeQP()

    x_diff_l2 = add_variable(program, SecondOrderCone(n+1), n+1) # for l2 term x_diff = x_est - x_cor
    x_cor = add_variable(program, SecondOrderCone(n+1), n+1)
    x_est = add_variable(program, SecondOrderCone(n+1), n+1)

    I_n = Matrix{Float64}(I, n, n+1)
    A = zeros(Float64, (n, n+1))
    A[:, 1:n+1] = I_n
    program = define_program(program,
                minimize(l2(I_n, x_diff_l2) + λ * l1(D, x_est)),
                (I_n * x_est) - (I_n * x_cor) - (I_n * x_diff_l2) == zeros(Float64, n),
                A * x_cor == b)
    program = build_program(program)
    show(stdout, "text/plain", sparse(program.A))
    @info rank(program.A)
    @info size(program.A)
    @info size(program.b)
    @info program.c
    
    solver = Solver(program)
    solver.max_iterations = 20
    status = run_solver(solver, false, false, false)
    @info get_solution(solver)
    # return x, cone_qp
end

run_example()