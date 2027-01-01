#=
Copyright (c) 2025 Alexander Leong, and contributors

This Julia package ConicSolve.jl is released under the MIT license; see LICENSE.md
file in the root directory
=#

abstract type ProxObjective
end

mutable struct ConeQPProxObjective <: ProxObjective
end

mutable struct QuadraticProxObjective <: ProxObjective
    A
    b
    λ
end

mutable struct AffineSetProxObjective <: ProxObjective
    A
    b
end

mutable struct HalfspaceProxObjective <: ProxObjective
    a
    b
end

mutable struct BoxProxObjective <: ProxObjective
    l
    u
end

mutable struct NonNegativeOrthantProxObjective <: ProxObjective
end

mutable struct SecondOrderConeProxObjective <: ProxObjective
    s
end

mutable struct PSDConeProxObjective <: ProxObjective
end

mutable struct L1ProxObjective <: ProxObjective
    λ
end

mutable struct L2ProxObjective <: ProxObjective
    λ
end

mutable struct FrobeniusNormProxObjective <: ProxObjective
    λ
end

mutable struct NuclearNormProxObjective <: ProxObjective
    λ
end