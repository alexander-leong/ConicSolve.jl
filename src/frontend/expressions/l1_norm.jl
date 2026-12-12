#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using LinearAlgebra

mutable struct L1Norm <: BaseExpression
    λ::Float64
    cone::Cone
    aux_vars::Vector{Cone}
    constraints::Vector{ConicExpression{<:Cone}}

    intersecting_constraints::Vector{IntersectingConstraint{<:Cone}}

    function L1Norm(cone::NonNegativeOrthant, lhs::Matrix{Float64})
        obj = new()
        obj.cone = cone
        obj.constraints = ConicExpression{<:Cone}[]
        obj.intersecting_constraints = IntersectingConstraint{<:Cone}[]
        p = get_size(cone)
        rhs = zeros(size(lhs, 1))

        obj.aux_vars = Vector{<:Cone}[]
        push!(obj.aux_vars, NonNegativeOrthant(p-1))
        push!(obj.aux_vars, NonNegativeOrthant(p-1))
        expression_1, expression_3 = get_expressions(cone, aux_vars, lhs, rhs)
        push!(obj.constraints, expression_1)
        push!(obj.constraints, expression_3)

        return obj
    end
    function L1Norm(cone::NonNegativeOrthant)
        p = get_size(cone)
        obj = L1Norm(cone, Matrix{Float64}(I, p, p))
        return obj
    end
    function L1Norm(cone::NonNegativeOrthant, lhs::Vector{Float64})
        obj = L1Norm(cone, diagm(lhs))
        return obj
    end
    function L1Norm(cone::SecondOrderCone, lhs::Matrix{Float64})
        p = get_size(cone)
        obj = new()
        obj.cone = cone

        obj.aux_vars = Vector{<:Cone}[]
        push!(obj.aux_vars, NonNegativeOrthant(p-2))
        push!(obj.aux_vars, NonNegativeOrthant(p-2))
        obj.constraints = []
        obj.intersecting_constraints = IntersectingConstraint{<:Cone}[]
        constraints = get_expressions(cone, obj.aux_vars, lhs)
        for constraint in constraints
            push!(obj.constraints, constraint)
        end
        return obj
    end
end

function get_expressions(cone::Cone, aux_vars::Vector{Cone}, lhs::VecOrMat{Float64}, rhs=zeros(size(lhs, 1)))
    n = length(rhs)
    I_n = Matrix{Float64}(I, (n, n))

    # -aux_var <= cone <= aux_var
    # aux_var - cone >= 0
    # aux_var + cone >= 0
    # aux_var >= 0
    expression_1 = ConicExpression(cone, -lhs, rhs)
    expression_2 = ConicExpression(aux_vars[1], I_n, rhs)
    push!(expression_1.link_constraints, expression_2)
    
    expression_4 = ConicExpression(cone, lhs, rhs)
    expression_5 = ConicExpression(aux_vars[1], I_n, rhs)
    push!(expression_4.link_constraints, expression_5)
    return [expression_1, expression_4]
end

function Base.:*(lhs::Float64, obj::L1Norm)
    obj.λ = lhs
    return obj
end

function Base.:-(obj::L1Norm)
    obj.λ = -1.
end

function l1(lhs::VecOrMat{Float64}, cone::Cone)
    return L1Norm(cone, lhs)
end

function parse_arg(program_int::ProgramInterface, arg::L1Norm)
    constraints = arg.constraints
    @info "Handling $(length(constraints)) l1 constraints"
    for expression in constraints
        inequality_expression = IntersectingConstraint(arg.cone, expression)
        parse_arg(program_int, inequality_expression)
    end
end

function parse_obj_arg(program_int::ProgramInterface, arg::L1Norm)
    add_variable(program_int.cone_qp, arg.aux_vars[1], get_size(arg.aux_vars[1]))
    add_slack_variable(program_int.cone_qp, arg.aux_vars[2], get_size(arg.aux_vars[2]))
    parse_arg(program_int, arg)
    c = arg.λ * ones(get_size(arg.aux_vars[1]))
    set_objective(program_int, arg.aux_vars[1], c)
    c = zeros(get_size(arg.cone))
    set_objective(program_int, arg.cone, c)
    return program_int
end

export l1