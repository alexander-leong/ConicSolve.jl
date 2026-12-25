#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using CSV
using DataFrames
using Distributions
using LinearAlgebra
using SparseArrays
using Statistics

function get_expected_return(pf)
    p_bar = mean.(eachcol(pf))
    return p_bar
end

function get_price_covariance(pf)
    Σ = cov(pf)
    return Σ
end

function get_inv_cdf_std_normal(p)
    return quantile.(Normal(), p)
end

function run_example()
    # α - level of loss
    α = 1e0
    # β - risks
    β = 0.375
    # load data
    df = CSV.read("data/portfolio.csv", DataFrame)
    pf = Matrix(df)
    for j in 1:length(pf[1, :])
        pf[:, j] = pf[:, j] ./ pf[1, j]
    end
    
    inv_Φ_β = get_inv_cdf_std_normal(β)
    @assert inv_Φ_β <= 0.
    c = get_expected_return(pf)
    println(c)
    Σ = get_price_covariance(pf)
    sqrt_Σ = collect(cholesky(Σ).L)
    A = sqrt_Σ * inv_Φ_β
    I_c = Matrix{Float64}(I, (size(A, 2)+1, size(A, 2)+1))

    program = ConeQP()

    x1 = add_variable(program, SecondOrderCone(size(A, 1)+1), size(A, 1)+1, true)
    
    G = [c'; A]
    G = [zeros(Float64, size(A, 1)+1) G]
    G[1, 1] = 1.
    
    program = define_program(program,
                minimize(-[0., c...] * x1),
                [0., ones(1, size(A)[2])...] * x1 == [1.0],
                -G * x1 >= [-α; zeros(Float64, size(Σ, 1))],
                -I_c * x1 ∈ NonNegativeOrthant(size(A, 2)+1))
    program = build_program(program)

    # matrix sparsity for debugging
    show(stdout, "text/plain", sparse(program.A))
    show(stdout, "text/plain", sparse(program.G))
    show(stdout, "text/plain", sparse(program.P))
    
    solver = Solver(program)
    solver.max_iterations = 10
    solver.min_iterations = 5
    solver.η = nothing
    solver.γ = 0.0
    run_solver(solver, false, false, false)
    x = get_solution(solver)
    return x, program
end

run_example()