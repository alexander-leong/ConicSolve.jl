#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using JSON
using JSONSchema
using Logging

function validate(document::String, schema_filepath::String)
    schema = Schema(JSON.parsefile(schema_filepath))
    json_obj = JSON.parse(document)
    err = JSONSchema.validate(schema, json_obj)
    if !isnothing(err)
        @error "$(err)"
        return Dict("error" => err), true
    end
    return json_obj, false
end

function getDimensions(values, num_vars)
    row_count = 0
    col_count = num_vars
    for value in values
        if length(value["lhs"]) % num_vars != 0
            throw(DimensionMismatch("One or more constraints do not have the same number of variables"))
        end
        row_count += length(value["lhs"]) ÷ num_vars
    end
    return (row_count, col_count)
end

function getMat(values, n)
    m, _ = getDimensions(values, n)
    A = zeros(Float64, (m, n))
    row_l, row_u = 1, 0
    for value in values
        lhs = value["lhs"]
        m_i = length(lhs) ÷ n
        lhs = permutedims(reshape(lhs, (n, m_i)), [2, 1])
        row_u += size(lhs, 1)
        A[row_l:row_u, :] = lhs
        row_l += size(lhs, 1)
    end
    return A
end

function getVec(values)
    v = []
    for value in values
        append!(v, value["rhs"])
    end
    return Vector{Float64}(v)
end

function getCones(json_obj, slack=false)
    cone_variables = json_obj["coneVariables"]
    cones::Vector{Cone} = []
    for value in cone_variables
        p = value["size"]
        cone_type = value["type"]
        is_slack = value["is_slack"]
        if slack == is_slack
            if cone_type == "NonNegativeOrthant"
                push!(cones, NonNegativeOrthant(p))
            elseif cone_type == "SecondOrderCone"
                push!(cones, SecondOrderCone(p))
            elseif cone_type == "PSDCone"
                push!(cones, PSDCone(p))
            else
                @error "Unexpected cone type"
            end
        end
    end
    return cones
end

function getConeQP(json_obj)
    program = json_obj["program"]
    equality_constraints = program["equalityConstraints"]
    inequality_constraints = program["inequalityConstraints"]
    cones = getCones(program, false)
    n = sum([get_size(cone_var) for cone_var in cones])
    A = getMat(equality_constraints, n)
    b = getVec(equality_constraints)
    G = getMat(inequality_constraints, n)
    h = getVec(inequality_constraints)
    obj_fn = program["objectiveFunction"]
    if haskey(obj_fn, "quadratic_obj")
        P = obj_fn["quadratic_obj"]
    else
        P = zeros(Float64, (n, n))
    end
    c = Vector{Float64}(obj_fn["affine_obj"])
    slack_vars = getCones(program, true)
    append!(cones, slack_vars)
    cone_qp = ConeQP(A, G, P, b, c, h, cones)
    return cone_qp
end

function getValue(json_obj, key)
    try
        value = json_obj[key]
        return value
    catch ex
        @info "Default solver parameter value for $(ex.key) used"
    end
end

function getSolver(json_obj, program)
    try
        solver = Solver(program)
        solverProperties = json_obj["solverProperties"]
        solver.kktsolve = getValue(solverProperties, "kktsolve")
        solver.preconditioner = getValue(solverProperties, "preconditioner")
        solver.limit_obj = getValue(solverProperties, "limit_obj")
        solver.limit_soln = getValue(solverProperties, "limit_soln")
        solver.tol_gap_abs = getValue(solverProperties, "tol_gap_abs")
        solver.tol_gap_rel = getValue(solverProperties, "tol_gap_rel")
        solver.tol_optimality = getValue(solverProperties, "tol_optimality")
        solver.max_iterations = getValue(solverProperties, "max_iterations")
        solver.min_iterations = getValue(solverProperties, "min_iterations")
        solver.time_limit_sec = getValue(solverProperties, "time_limit_sec")
        solver.η = getValue(solverProperties, "eta")
        solver.γ = getValue(solverProperties, "gamma")
        return solver
    catch ex
        if isa(ex, KeyError)
            if ex.key == "solverProperties"
                @info "Default solver parameter values used"
                return Solver(program)
            end
        end
    end
    return nothing
end

function getResultAsJson(solver)
    status = get_solver_status(solver)
    result = Dict{String, Any}()
    iterates = []
    for i in 1:status.current_iteration
        iterate = Dict{String, Any}()
        iterate["gap"] = status.duality_gap[i]
        iterate["obj_dual"] = status.dual_obj[i]
        iterate["obj_primal"] = status.primal_obj[i]
        iterate["residual_x"] = status.residual_x[i]
        iterate["residual_y"] = status.residual_y[i]
        iterate["residual_z"] = status.residual_z[i]
        iterate["residual_centrality"] = status.residual_centrality[i]
        append!(iterates, iterate)
    end
    result["status"] = iterates
    solution = get_solution(solver)
    result["solution"] = solution
    result["termination_status"] = status.status_termination
    json_str = JSON.json(result)
    return json_str
end

export validate
export getConeQP
export getSolver
export getResultAsJson
