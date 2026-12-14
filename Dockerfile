FROM julia:1.11.6
WORKDIR /
COPY . ConicSolve.jl
RUN julia --project=ConicSolve.jl/ext/experimental/ConicSolveService.jl -e 'using Pkg; Pkg.instantiate();'
ENTRYPOINT ["julia", "--project=/ConicSolve.jl/ext/experimental/ConicSolveService.jl", "ConicSolve.jl/ext/experimental/ConicSolveService.jl/src/server.jl"]