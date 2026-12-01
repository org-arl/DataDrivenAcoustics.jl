# Switching models across an unknown environment

This example shows how to use `DataDrivenAcoustics` when you know almost
nothing about the environment: not the sound-speed profile, not the seabed, not
the source level. From measurements in one small patch of a large waveguide, it

1. learns the environment once, with `WavenumberIntegrationNN_2D` (WI);
2. calculates from that environment which model is valid in which range region;
3. hands the learned environment to the model chosen for each region, without
   retraining, and stitches their predictions into one field.

Paste each block into the Julia REPL in order.

To check the result, the ground truth is a **randomly generated environment**:
a random water depth, sound-speed profile and seabed, drawn from a seed. The
models are never told any of it. Change the seed to get a different world.

> [!NOTE]
> The wavenumber-integration kernel is evaluated in parallel. Start Julia with
> threads enabled, otherwise training runs on a single core:
> ```
> julia -t auto
> ```

## 1. The idea

WI and the parabolic equation (PE) both learn the **environment**: the water
sound speed c(z), and the seabed sound speed, density and attenuation. They
share the same parameters, so an environment learned by one can be handed to
the other. What differs is where each one is accurate and what it costs:

| Model | Accurate | Cost |
|---|---|---|
| WI | Everywhere, including near the source and at steep angles | Grows with the furthest range |
| PE | Away from the source, for energy within moderate angles | One cheap march in range |

So the plan is to learn the environment once with WI, which is valid at every
range, then use the physics of that environment to decide where PE can take
over. RBNN and MBNN are not candidates here: they learn the field rather than
the environment, so they only know the field where they were trained.

| You provide | Learned |
|---|---|
| Complex pressure at each receiver | Water sound-speed profile c(z) |
| Receiver positions (range, depth) | Seabed sound speed, density and attenuation |
| Source depth and frequency | Source level and phase |
| Water depth D | |

## 2. Load packages

`AcousticsToolbox` provides Kraken, which computes the ground truth:

```julia
using UnderwaterAcoustics
using DataDrivenAcoustics
using AcousticsToolbox
using StableRNGs
using Random, Statistics
using Plots
```

## 3. Generate a random environment

Every quantity is drawn from a seeded generator, within ranges typical of a
shallow continental shelf: the water depth, a sound-speed profile with a mixed
layer and a thermocline of random depth, thickness and strength, a fluid
seabed, and the source depth:

```julia
seed = 7                                         # change for a different environment
rng = StableRNG(seed)
draw(lo, hi) = lo + (hi - lo) * rand(rng)

D  = round(draw(100.0, 300.0))                   # water depth (m)
f  = 100.0                                       # frequency (Hz)
zs = -round(draw(0.1D, 0.8D))                    # source depth (m, negative)

c_surface = draw(1500.0, 1530.0)                 # sound speed in the mixed layer
mixed     = draw(0.05D, 0.2D)                    # mixed-layer depth
thick     = draw(0.15D, 0.35D)                   # thermocline thickness
dc        = draw(15.0, 35.0)                     # sound-speed drop across it
rise      = draw(-3.0, 8.0)                      # change from thermocline base to seabed
true_ssp = SampledField(
  [c_surface, c_surface, c_surface - 0.6dc, c_surface - dc, c_surface - dc + rise];
  z=-[0.0, mixed, mixed + thick / 2, mixed + thick, D], interp=Linear())
hidden = (c = draw(1600.0, 2200.0), ρ = draw(1.3, 2.2))   # seabed sound speed and density

println("water depth $(D) m, source at $(-zs) m")
```

The depth and source position are printed because you would know them in
practice. The sound-speed profile and seabed stay hidden until step 10.

## 4. The ground truth and the measurements

Kraken computes the true field out to 20 km. The measurements are 400 random
receivers in a 2 km window at a random range, between 10% and 90% of the water
depth; a fifth of them are held out from training:

```julia
const RMAX = 20000.0
true_env = UnderwaterEnvironment(bathymetry=D, soundspeed=true_ssp,
                                 seabed=FluidBoundary(1000 * hidden.ρ, hidden.c))
kraken = Kraken(true_env; rmax=RMAX)
tx = AcousticSource(0.0, zs, f)

w0 = round(draw(2000.0, 16000.0))
window = (w0, w0 + 2000.0)
rpos = rand(StableRNG(seed + 1), 2, 400) .* [2000.0, 0.8D] .+ [w0, -0.9D]
rxs = [AcousticReceiver(rpos[1, i], rpos[2, i]) for i ∈ 1:size(rpos, 2)]
data = ComplexF64.(acoustic_field(kraken, tx, rxs))

idx = randperm(StableRNG(seed + 2), length(rxs))
ival, itrain = idx[1:length(rxs) ÷ 5], idx[length(rxs) ÷ 5 + 1:end]
println("measurements from $(window[1]) to $(window[2]) m")
```

The ground truth over the whole waveguide, with the measurements as dots
(black for training, white for held-out). This is what has to be recovered,
from the dots alone:

```julia
ranges = 100.0:50.0:RMAX
depths = -(D - 5):5.0:-5.0
grid = AcousticReceiverGrid2D(ranges, depths)
tl_true = transmission_loss(kraken, tx, grid)

function mark_measurements!(p)
  scatter!(p, rpos[1, itrain], rpos[2, itrain]; markersize=1, color=:black,
           markerstrokewidth=0, label="training")
  scatter!(p, rpos[1, ival], rpos[2, ival]; markersize=1, color=:white,
           markerstrokewidth=0, label="held out")
  vline!(p, collect(window); color=:black, lw=1.2, label="")
end

p_true = plot(grid, tl_true; clim=(50, 100), title="Ground truth (seed $(seed))")
mark_measurements!(p_true)
plot(p_true; size=(1300, 450), margin=5Plots.mm)
```

<img src="../docs/images/unknown-gt.png" width="900">

With your own data, replace steps 3 and 4 with `D`, `f`, `zs`, `tx`, `rxs`,
`data` and the split, and skip every comparison against `kraken` and `hidden`.

## 5. Learn the environment with WI

WI is valid at every range, so it is the one model that can be trusted to
learn the environment wherever the measurements happen to be. `rmax` covers
the full 20 km, since WI also serves as the reference in step 9:

```julia
model_wi = WavenumberIntegrationNN_2D(D, f, zs; rmax=RMAX)
pm_wi = DataDrivenPropagationModel(model_wi; rng=StableRNG(42));
```

The loss is a relative complex-field misfit. The source level and phase are a
single complex number that enters the field linearly, so it is solved exactly
by least squares on every evaluation rather than trained. The time convention
is unknown, so both are tried:

```julia
best_source_factor(p, y) = sum(conj.(p) .* y) / sum(abs2, p)

relative_misfit(y) = (ps, _) -> begin
  p = acoustic_field(pm_wi(ps), tx, rxs[itrain])
  sum(abs2, best_source_factor(p, y[itrain]) .* p .- y[itrain]) / sum(abs2, y[itrain])
end

flip = relative_misfit(conj.(data))(pm_wi.params, nothing) <
       relative_misfit(data)(pm_wi.params, nothing)
y = flip ? conj.(data) : data
loss = relative_misfit(y)
```

A coarse scan over the seabed sound speed picks the starting point, since the
misfit has local minima there, and `fit!` then trains the model:

```julia
seabed_logit(cb) = log((cb - model_wi.cb_lo) / (model_wi.cb_hi - cb))
cb_scan = 1525.0:50.0:2475.0
scan = map(cb_scan) do cb
  pm_wi.params.seabed.qc = seabed_logit(cb)
  loss(pm_wi.params, nothing)
end
pm_wi.params.seabed.qc = seabed_logit(cb_scan[argmin(scan)])

DataDrivenAcoustics.fit!(pm_wi, loss; optimizer=BFGS(), maxiters=50, show_progress=5)
```

The least-squares source factor is folded into the model, so it predicts the
measured field directly. `fold_source!` is used again for PE in step 8:

```julia
function fold_source!(pm)
  s = best_source_factor(acoustic_field(pm, tx, rxs[itrain]), y[itrain]) *
      complex(pm.params.s_re, pm.params.s_im)
  pm.params.s_re, pm.params.s_im = real(s), imag(s)
  pm
end
fold_source!(pm_wi)

pval = acoustic_field(pm_wi, tx, rxs[ival])
println("held-out relative error: ", round(sum(abs2, pval .- y[ival]) / sum(abs2, y[ival]); sigdigits=2))
```

## 6. Calculate the physics of the learned environment

From the learned c(z) and seabed sound speed c_b, with k(z) = ω/c(z) and
k_b = ω/c_b:

The steepest grazing angle of energy that stays trapped in the waveguide:

$$
\theta_c = \arccos\left(\frac{\min_z c(z)}{c_b}\right)
$$

The number of trapped modes:

$$
M \approx \frac{1}{\pi}\int_0^D \sqrt{\max\left(k(z)^2 - k_b^2,\, 0\right)}\,dz
$$

The range beyond which leaky modes and the near-field continuum have decayed,
leaving only the trapped field:

$$
r_n \approx 3D
$$

```julia
sb = seabed_parameters(model_wi, pm_wi.params)
zg = range(0.0, -D; length=201)
c = sound_speed_grid(model_wi, pm_wi.params).(zg)
k, kb = 2π * f ./ c, 2π * f / sb.c

θc = acosd(minimum(c) / sb.c)
M  = sum(sqrt.(max.(k .^ 2 .- kb^2, 0.0))) * (D / (length(zg) - 1)) / π
rn = 3D
println("trapped modes M ≈ $(round(Int, M)), steepest trapped angle θc = $(round(θc; digits=1))°, ",
        "near field up to r_n = $(rn) m")
```

## 7. Assign a model to each region

The four-term Padé march used by PE is accurate for energy up to about 60° from
the horizontal. So:

| Region | Model | Condition |
|---|---|---|
| r < r_n | WI | Near field and steep angles, where PE is not accurate |
| r ≥ r_n | PE | If θc ≤ 60°: all trapped energy is within PE's angles |
| r ≥ r_n | WI | If θc > 60°: PE would be wrong, so WI is kept |

```julia
θ_PE = 60.0                                      # steepest angle the 4-term Padé march handles
regions = θc <= θ_PE ? [(0.0, rn, :WI), (rn, RMAX, :PE)] : [(0.0, RMAX, :WI)]
for (lo, hi, name) ∈ regions
  println("$(lo)–$(hi) m: $(name)")
end
```

## 8. Hand the environment to PE

PE uses the same parameters as WI: the same sound-speed network, the same
seabed parameters and the same bounds, so the learned environment is copied
across as it is, with no training. The only thing not shared is the source
normalisation, which is calibrated against the training measurements in one
march:

```julia
model_pe = ParabolicEquationNN_2D(D, f, zs)
pm_pe = DataDrivenPropagationModel(model_pe, copy(pm_wi.params), pm_wi.c)
fold_source!(pm_pe);
```

## 9. Predict each region and stitch

Each model predicts the complex field over the grid, and the two are blended
with a linear crossfade 200 m wide at each region boundary, so the stitched
field has no jump. Both models are evaluated everywhere here, so they can also
be compared on their own in step 10; in practice WI is only needed up to the
boundary:

```julia
models = Dict(:WI => pm_wi, :PE => pm_pe)
p, t = Dict{Symbol,Matrix{ComplexF64}}(), Dict{Symbol,Float64}()
for name ∈ keys(models)
  t[name] = @elapsed p[name] = acoustic_field(models[name], tx, grid)
  println("$(name): $(round(t[name]; digits=1)) s over the full grid")
end

fade = 200.0
ramp(x) = clamp(x, 0.0, 1.0)
weight(r, lo, hi) = min(lo == 0.0 ? 1.0 : ramp((r - lo) / fade + 0.5),
                        hi == RMAX ? 1.0 : ramp((hi - r) / fade + 0.5))
p_stitched = sum(weight.(ranges, lo, hi) .* p[name] for (lo, hi, name) ∈ regions)

tl(x) = -20 .* log10.(abs.(x))
tl_stitched = tl(p_stitched)
```

The stitched field against the ground truth. The dashed lines mark the region
boundaries:

```julia
p_st = plot(grid, tl_stitched; clim=(50, 100),
            title="Stitched: " * join(["$(name) $(Int(lo))–$(Int(hi)) m" for (lo, hi, name) ∈ regions], ", "))
mark_measurements!(p_st)
for (lo, _, _) ∈ regions[2:end]
  vline!(p_true, [lo]; color=:red, ls=:dash, lw=1.5, label="")
  vline!(p_st, [lo]; color=:red, ls=:dash, lw=1.5, label="")
end
plot(p_true, p_st; layout=(2, 1), size=(1300, 800), margin=5Plots.mm)
```

<img src="../docs/images/unknown-regions.png" width="900">

## 10. Accuracy

Transmission-loss error against the ground truth, region by region, for WI
alone, PE alone and the stitched field. The measurement window is left out,
so every number is a prediction. A switch that works matches WI near the
source and PE further out:

```julia
outside = [r < window[1] || r > window[2] for r ∈ ranges]
rmse(x, rows) = sqrt(mean(abs2, (x .- tl_true)[rows, :]))
fields = (WI = tl(p[:WI]), PE = tl(p[:PE]), stitched = tl_stitched)

println(rpad("region", 18), join(rpad.(string.(keys(fields)), 12)))
for (lo, hi) ∈ ((0.0, rn), (rn, 5000.0), (5000.0, 10000.0), (10000.0, RMAX), (0.0, RMAX))
  rows = (lo .<= ranges .< hi) .& outside
  any(rows) || continue
  println(rpad("$(Int(lo))–$(Int(hi)) m", 18),
          join([rpad(round(rmse(x, rows); digits=2), 12) for x ∈ fields]))
end
```

Transmission loss along the source depth, through the boundary and the window:

```julia
iz = argmin(abs.(depths .- zs))
plot(ranges, tl_true[:, iz]; label="ground truth", xlabel="range (m)", ylabel="TL (dB)",
     title="TL at the source depth ($(-zs) m)", yflip=true, lw=2)
plot!(ranges, tl_stitched[:, iz]; label="stitched", ls=:dash, lw=1.5)
vspan!(collect(window); alpha=0.15, color=:gray, label="measurements")
for (lo, _, _) ∈ regions[2:end]
  vline!([lo]; color=:red, ls=:dash, label="WI → PE")
end
plot!(xlims=(0, RMAX))
```

<img src="../docs/images/unknown-tl.png" width="900">

Close to the source, the comparison is limited by the ground truth itself:
Kraken includes only the trapped modes, so it also lacks the near-field
continuum that WI computes.

## 11. Reveal the hidden environment

The environment learned in step 5, against the one the models were never
given:

```julia
println("seabed c: learned ", round(sb.c; digits=1), " m/s, hidden ", round(hidden.c; digits=1))
println("seabed ρ: learned ", round(sb.ρ; digits=2), ", hidden ", round(hidden.ρ; digits=2))
println("water c RMSE: ", round(sqrt(mean(abs2, c .- true_ssp.(zg))); digits=2), " m/s")

plot(true_ssp.(zg), zg; lw=2.5, label="hidden c(z)", xlabel="c (m/s)", ylabel="z (m)",
     title="seed $(seed): c_b = $(round(Int, sb.c)) m/s (hidden $(round(Int, hidden.c)))")
plot!(c, zg; lw=2.5, ls=:dash, label="learned c(z)")
```

<img src="../docs/images/unknown-ssp.png" width="600">

## Notes

- **Other environments.** Changing `seed` draws a new depth, sound-speed
  profile, seabed, source depth and measurement window, and the regions are
  recalculated from whatever is learned.
- **Thresholds.** r_n = 3D and the 60° limit are rules of thumb. Step 10 shows
  whether they hold for a given environment, and they can be tuned against it.
- **Range-dependent environments.** Everything here assumes the environment is
  the same at every range. Over large areas it often is not; the learned
  environment then fits the window but drifts further away, which shows up in
  step 10 as error growing with distance from the window. PE is the natural
  model to extend to that case, since it marches in range.
