#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using LinearAlgebra
using DynamicPolynomials

@polyvar x
@polyvar y
x_dot = -y - (3/2)*x^2 - (1/2)*x^3
y_dot = 3*x - y

basis = unique([monomials(x_dot)..., monomials(y_dot)...])

A = [-1 -(3/2) -(1/2) 0; -1 0 0 3; 0 0 0 2; 0 3 0 0]
X = (A + A') * basis
result = [get_polynomial_equality_constraint_from_coefficients(x, basis) for (i, x) in enumerate(X)]
G = vcat([diagm(result[i][2]) for i in 1:length(X)]...)
G = dropzero_rows(G)
n = length(basis)
c = zeros(Float64, n)
h = zeros(Float64, size(G, 1))

program = ConeQP()
x = add_variable(program, PSDCone(n), n)

program = define_program(program,
            minimize(c * x),
            ones(length(basis)) * x == [1.],
            G * x >= h)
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
# run_solver(solver, false, false, false)
# x = get_solution(solver)