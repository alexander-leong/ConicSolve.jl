#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using LinearAlgebra

mutable struct L1Norm <: BaseExpression
    λ::Float64
    cone::Cone
    slack_vars::Vector{Cone}
    constraints::Vector{ConicExpression{<:Cone}}

    intersecting_constraints::Vector{IntersectingConstraint{<:Cone}}
    ignore_slack::Bool
    
    function L1Norm(cone::T, ignore_slack=false) where T<:Cone
        p = get_size(cone)
        obj = L1Norm(cone, Matrix{Float64}(I, p, p), ignore_slack)
        return obj
    end
    
    function L1Norm(cone::T, lhs::Matrix{Float64}, ignore_slack=false) where T<:Cone
        p = size(lhs, 1)
        obj = new()
        obj.cone = cone

        obj.slack_vars = Vector{<:Cone}[]
        if !ignore_slack
            push!(obj.slack_vars, NonNegativeOrthant(p))
            push!(obj.slack_vars, NonNegativeOrthant(p))
            obj.constraints = get_expressions(cone, lhs)
        else
            obj.constraints = []
        end
        obj.intersecting_constraints = IntersectingConstraint{<:Cone}[]
        return obj
    end
end

function get_expressions(cone::Cone, lhs::VecOrMat{Float64}, rhs=zeros(size(lhs, 1)))
    # -aux_var <= cone <= aux_var
    # aux_var - cone >= 0
    # aux_var + cone >= 0
    # aux_var >= 0
    expression_1 = ConicExpression(cone, -lhs, rhs)
    expression_4 = ConicExpression(cone, lhs, rhs)
    return [expression_1, expression_4]
end

function Base.:*(lhs::Float64, obj::L1Norm)
    obj.λ = lhs
    return obj
end

function Base.:-(obj::L1Norm)
    obj.λ = -1.
end

function l1(lhs::VecOrMat{Float64}, cone::Cone, ignore_slack=false)
    return L1Norm(cone, lhs, ignore_slack)
end

function parse_arg(program_int::ProgramInterface, arg::L1Norm)
    constraints = arg.constraints
    @info "Handling l1 constraint"
    for expression in constraints
        inequality_expression = IntersectingConstraint(arg.cone, expression)
        parse_arg(program_int, inequality_expression)
    end
end

function parse_obj_arg(program_int::ProgramInterface, arg::L1Norm)
    if length(arg.constraints) > 0
        p = size(arg.constraints[2].lhs, 1)
        cone = NonNegativeOrthant(p)
        add_slack_variable(program_int.cone_qp, cone, cone.p)
        add_slack_variable(program_int.cone_qp, arg.slack_vars[2], size(arg.constraints[2].lhs, 1))
        parse_arg(program_int, arg)
    end
    c = arg.λ * ones(get_size(arg.cone))
    set_objective(program_int, arg.cone, c)
    return program_int
end

export l1