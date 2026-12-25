#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using LinearAlgebra

mutable struct L2Norm <: BaseExpression
    λ::Float64
    constraint::ConicExpression{SecondOrderCone}

    intersecting_constraint::Union{IntersectingConstraint{<:Cone}, Nothing}

    function L2Norm(cone::SecondOrderCone,
                    lhs::Matrix{Float64}=Matrix{Float64}(I, get_size(cone), get_size(cone)))
        obj = new()
        obj.λ = 1.
        obj.constraint = ConicExpression(cone, lhs, zeros(size(lhs, 1)))
        obj.intersecting_constraint = nothing
        return obj
    end

    function L2Norm(cone::NonNegativeOrthant, lhs::Vector{Float64})
        obj = L2Norm(cone, diagm(lhs))
        return obj
    end
end

# function get_expressions(cone::Cone, lhs::VecOrMat{Float64}, rhs=zeros(size(lhs, 1)))
#     expression_1 = ConicExpression(cone, -lhs, rhs)
#     expression_4 = ConicExpression(cone, lhs, rhs)
#     return [expression_1, expression_4]
# end

function Base.:*(lhs::Float64, obj::L2Norm)
    obj.λ = lhs
end

function Base.:-(obj::L2Norm)
    obj.λ = -1.
end

function l2(lhs::VecOrMat{Float64}, cone::Cone)
    return L2Norm(cone, lhs)
end

function parse_arg(program_int::ProgramInterface, arg::L2Norm)
    expression = arg.constraint
    cone = expression.cone
    n = get_size(cone)
    @info "Handling l2 constraint"
end

function parse_obj_arg(program_int::ProgramInterface, arg::L2Norm)
    n = get_size(arg.constraint.cone)
    parse_arg(program_int, arg)
    c = zeros(Float64, n)
    c[1] = arg.λ
    P = zeros(Float64, (n, n))
    set_objective(program_int.ir, arg.constraint.cone, P, c)
    return program_int
end

export l2