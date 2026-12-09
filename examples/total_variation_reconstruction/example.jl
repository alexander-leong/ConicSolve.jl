#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using LinearAlgebra
import Random

function run_example()
    Random.seed!(1)
    sig = sin.(0:1:8)[1:end-1]
    n = length(sig)
    b = sig .+ rand(0:0.1:1, n) # signal + random noise
    λ = 1. # smoothing parameter
    
    # construct 1-d finite difference matrix
    D = Matrix{Float64}(-1.0I, n-1, n)
    inds = map(x -> CartesianIndex(x, x+1), 1:n-1)
    D[inds] .= 1

    program = ConeQP()

    x_diff = add_variable(program, SecondOrderCone(n+1), n+1) # for l2 term x_diff = x_est - x_cor
    x_cor = add_variable(program, SecondOrderCone(n+1), n+1)
    x_est = add_variable(program, SecondOrderCone(n+1), n+1)

    I_n = Matrix{Float64}(I, n, n)
    A = zeros(Float64, (n, n+1))
    A[:, 2:n+1] = I_n
    program = define_program(program,
                minimize(l2(I_n, x_diff) + λ * l1(D, x_est)),
                (I_n * x_est) - (I_n * x_cor) - (I_n * x_diff) == zeros(Float64, n),
                A * x_cor == b)
    program = build_program(program)
    for i = 1:size(program.A, 1)
        @info program.A[i, :]
    end
    @info rank(program.A)
    @info program.b
    @info program.c
    
    solver = Solver(program)
    solver.max_iterations = 20
    # status = run_solver(solver, false, false, false)
    # return x, cone_qp
end

run_example()