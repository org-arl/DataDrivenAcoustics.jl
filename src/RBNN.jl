import Lux: LuxCore
import Random: AbstractRNG

export RayBasisNN_2D, RBNN_2D

"""
    RayBasisNN_2D(nrays)

Ray basis neural network (RBNN) Lux layer for 2D acoustic propagation.
`nrays` is the number of basis rays.

Each basis ray is a plane wave with amplitude `A`, phase `ϕ` and direction of
travel `θ`. The time dependence is `exp(+iωt)`, so a ray with unit direction
vector `k̂` contributes `A * cis(2π * ϕ - k * k̂ ⋅ x)` to the acoustic field at
position `x` for wavenumber `k`.
"""
struct RayBasisNN_2D <: LuxCore.AbstractLuxLayer
  nrays::Int
end

# alias for backward compatibility with pre-release versions
const RBNN_2D = RayBasisNN_2D

LuxCore.initialparameters(rng::AbstractRNG, l::RayBasisNN_2D) = (
  A = 1e-4 * randn(rng, Float32, l.nrays),  # amplitudes
  ϕ = rand(rng, Float32, l.nrays),          # phases (scaled by 1/2π)
  θ = rand(rng, Float32, l.nrays)           # ray directions of travel (scaled by 1/2π)
)

LuxCore.initialstates(::AbstractRNG, ::RayBasisNN_2D) = NamedTuple()

function (l::RayBasisNN_2D)(inp::AbstractMatrix, ps, st::NamedTuple)
  xz = @view inp[1:2, :]
  k = @view inp[3:3, :]
  k̂ = hcat(cospi.(2ps.θ), sinpi.(2ps.θ))
  kr = k .* (k̂ * xz)
  y_re = sum(ps.A .* cos.(2f0 * π * ps.ϕ .- kr); dims=1)
  y_im = sum(ps.A .* sin.(2f0 * π * ps.ϕ .- kr); dims=1)
  vcat(y_re, y_im), st
end

_sparsity_penalty(::RayBasisNN_2D, ps) = sum(abs, ps.A)
