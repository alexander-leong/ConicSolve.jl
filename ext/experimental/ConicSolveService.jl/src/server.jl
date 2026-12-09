#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

using ConicSolve
using HTTP
using JSON

timeout = HTTP.Handlers.handlertimeout(150.0; status = 503)
router = HTTP.Router(req -> HTTP.Response(404),
                     req -> HTTP.Response(405),
                     timeout)

HTTP.register!(router, "GET", "/solve") do req
    if req.body == HTTP.EmptyBody()
        json_obj = Dict("error" => "Empty body!")
        json_resp = JSON.json(json_obj)
        return HTTP.Response(200; body = json_resp)
    end
    schema_path = "../../../src/frontend/json_api/ConicSolve.schema.json"
    json_obj, err = validate(String(req.body), schema_path)
    if err == true
        json_resp = JSON.json(json_obj)
        return HTTP.Response(200; body = json_resp)
    end
    try
        cone_qp = getConeQP(json_obj)
        solver = getSolver(json_obj, cone_qp)
        run_solver(solver)
        json_resp = getResultAsJson(solver)
        return HTTP.Response(200; body = json_resp)
    catch ex
        json_obj = Dict("error" => "$(ex.msg)")
        json_resp = JSON.json(json_obj)
        return HTTP.Response(200; body = json_resp)
    end
end

server = HTTP.serve!(HTTP.Handlers.logging_middleware(router), "127.0.0.1", 8080)

wait(server)