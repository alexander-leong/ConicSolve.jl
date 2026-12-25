#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using LinearAlgebra
using SparseArrays
import Random

Random.seed!(1)

n_samples, n_features, n_informative = 10, 20, 2
step = (4 + (4 / n_samples)) / n_samples
time_step = collect(-2:step:2)
freqs = 2 * pi * sort(rand(n_features)) / 0.01
X = zeros(Float64, (n_samples, n_features))

for i in 1:n_features
    X[:, i] = sin.(freqs[i] .* time_step)
end

idx = collect(1:n_features)
true_coef = (-1) .^ idx .* exp.(-idx ./ 10)
true_coef[n_informative:end] .= 0.
y = X * true_coef

λ = 0.5

program = ConeQP()

x_l2 = add_variable(program, SecondOrderCone(n_features+1), n_features+1)
x_l1 = add_variable(program, NonNegativeOrthant(n_features+1), n_features+1)
ϵ = add_variable(program, SecondOrderCone(size(X, 1)+1), size(X, 1)+1)

I_n = zeros(Float64, (n_features, n_features+1))
I_n[:, 2:end] = Matrix{Float64}(I, (n_features, n_features))
I_ϵ = zeros(Float64, (size(X, 1), size(X, 1)+1))
I_ϵ[:, 2:end] = Matrix{Float64}(I, (size(X, 1), size(X, 1)))
A = zeros(Float64, (size(X, 1), n_features+1))
A[:, 2:n_features+1] = X

program = define_program(program,
            minimize(l2(I_ϵ, ϵ) + λ * l1(I_n, x_l1, true)),
            A * x_l2 + I_ϵ * ϵ == y,
            I_n * x_l1 + I_n * x_l2 ∈ NonNegativeOrthant(n_features),
            I_n * x_l1 - I_n * x_l2 ∈ NonNegativeOrthant(n_features))
program = build_program(program)

# matrix sparsity for debugging
show(stdout, "text/plain", sparse(program.A))
show(stdout, "text/plain", sparse(program.G))
show(stdout, "text/plain", sparse(program.P))

solver = Solver(program)
solver.max_iterations = 10
solver.min_iterations = 5
solver.η = 0.0
solver.γ = 1.0
run_solver(solver, false, false, false)
x = get_solution(solver)