# Choosing the right model for each region of an unknown environment

The package has four propagation models, and each is accurate in a different
part of the sea. This example **chooses which model to use at which range**,
automatically, when almost nothing is known about the environment: not the
sound-speed profile, not the seabed, not the source level. The choice is made
from the physics of the environment, learned from measurements in one 2 km
patch of a 20 km waveguide.

## How the model is chosen

From the measurements, WI learns the environment once. Three quantities of
that environment then decide the model for each range region:

- the **near-field range** r_n ≈ 3D, within which leaky modes and the
  near-field continuum still matter;
- the **number of trapped modes** M;
- the **critical angle** θ_c, the steepest angle at which energy stays trapped.

| Region | Model | When |
|---|---|---|
| r < r_n | WI | Always: only WI computes the near field |
| Where the measurements are (±1 dB of spreading) | RBNN | Many modes (M > 60): the field there is a sum of plane waves, fitted directly to the data, and WI becomes expensive |
| Up to the end of WI's grid | WI | Otherwise: WI is exact and already computed there |
| Everywhere else | WI | θ_c > 60°: too steep for PE |
| Everywhere else | MBNN | θ_c ≤ 60° and few modes (M ≤ 20) |
| Everywhere else | PE | θ_c ≤ 60° and M > 20 |

The selected models are stitched into a single field, with a 200 m crossfade
at each boundary. Which models appear depends on the world: at `f = 100.0`,
seed 7 gives WI then PE; `f = 50.0` gives few enough modes for MBNN; and at
higher frequencies (`f = 300.0`, slower to train) RBNN takes over around the
measurements.

## How the example runs

1. WI, the only model that is trained, learns the environment from the
   measurements.
2. θ_c, M and the mode wavenumbers are calculated from the learned
   environment, and the rules above assign a model to each region.
3. Every model is built from the learned environment, without further
   training. The selected ones are stitched; the others are built only so the
   accuracy section can show how they would have done.

To check the result, the ground truth is a **randomly generated environment**:
a random water depth, sound-speed profile and seabed, drawn from a seed. The
models are never told any of it. Paste each block into the Julia REPL in order;
change `seed` or `f` to try a different world.

> [!NOTE]
> The wavenumber-integration kernel is evaluated in parallel. Start Julia with
> threads enabled, otherwise training runs on a single core:
> ```
> julia -t auto
> ```

## 1. What is known and what is learned

| Known | Learned |
|---|---|
| Complex pressure at each receiver | Water sound-speed profile c(z) |
| Receiver positions (range, depth) | Seabed sound speed, density and attenuation |
| Source depth and frequency | Source level and phase |
| Water depth D | |

The four models in the package cover different regimes:

| Model | Represents the field as | Suited to |
|---|---|---|
| `WavenumberIntegrationNN_2D` (WI) | A wavenumber integral over the learned environment | Every range, including the near field; cost grows with range |
| `ParabolicEquationNN_2D` (PE) | A one-way march through the learned environment | Away from the source, energy within moderate angles; cheap per km |
| `ModalBasisNN_2D` (MBNN) | A sum of trapped modes | Few modes, away from the source |
| `RayBasisNN_2D` (RBNN) | A sum of plane waves (rays) | Many modes, close to the measurements |

WI and PE learn the environment itself and share the same parameters, so an
environment learned by one can be handed to the other. MBNN and RBNN are built
from the mode wavenumbers of the learned environment, with only their
amplitudes fitted to the measurements by linear least squares.

## 2. Load packages

`AcousticsToolbox` provides Kraken, which computes the ground truth:

```julia
using UnderwaterAcoustics, DataDrivenAcoustics, AcousticsToolbox
using StableRNGs, Random, Statistics, Plots
```

## 3. Generate a random environment

Every quantity is drawn from a seeded generator, within ranges typical of a
shallow continental shelf: the water depth, a sound-speed profile with a mixed
layer and a thermocline of random depth, thickness and strength, a fluid
seabed, and the source depth.

```julia
seed = 7                   # change for a different environment
f = 100.0                  # try 50 (few modes → MBNN beyond the WI range)
rng = StableRNG(seed)
draw(lo, hi) = lo + (hi - lo) * rand(rng)
D  = round(draw(100.0, 300.0))
zs = -round(draw(0.1D, 0.8D))
c_surface = draw(1500.0, 1530.0); mixed = draw(0.05D, 0.2D); thick = draw(0.15D, 0.35D)
dc = draw(15.0, 35.0); rise = draw(-3.0, 8.0)
true_ssp = SampledField(
  [c_surface, c_surface, c_surface - 0.6dc, c_surface - dc, c_surface - dc + rise];
  z=-[0.0, mixed, mixed + thick / 2, mixed + thick, D], interp=Linear())
hidden = (c = draw(1600.0, 2200.0), ρ = draw(1.3, 2.2))
RMAX = 20000.0
println("water depth $(D) m, source at $(-zs) m, $(f) Hz")
```

For seed 7 this gives a 285 m waveguide with the source at 106 m. The
sound-speed profile and seabed stay hidden until step 10.

## 4. Ground truth and measurements

Kraken computes the true field. The measurements are 400 random receivers in
a 2 km window at a random range, between 10% and 90% of the water depth; a
fifth of them are held out from training:

```julia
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

With your own data, replace steps 3 and 4 with `D`, `f`, `zs`, `tx`, `rxs`,
`data` and the split, and skip every comparison against `kraken` and `hidden`.

## 5. Learn the environment with WI

WI is the only model that is trained. Its integration grid only has to reach
the measurements, which keeps every training step cheap.

The loss is a relative complex-field misfit. The source level and phase are a
single complex number that enters the field linearly, so it is solved exactly
by least squares on every evaluation rather than trained. WI follows the
e^{+iωt} convention of UnderwaterAcoustics, so Kraken's data are used directly.
A coarse scan over the seabed sound speed picks the starting point, since the
misfit has local minima there:

```julia
rmax_train = window[2] + 1000.0
model_wi = WavenumberIntegrationNN_2D(D, f, zs; rmax=rmax_train,
                                      ngrid=max(101, ceil(Int, 6D * f / 1400) + 1));
pm_wi = DataDrivenPropagationModel(model_wi; rng=StableRNG(42));

best_source_factor(p, y) = sum(conj.(p) .* y) / sum(abs2, p)
misfit(pm, y) = (ps, _) -> begin
  p = acoustic_field(pm(ps), tx, rxs[itrain])
  sum(abs2, best_source_factor(p, y[itrain]) .* p .- y[itrain]) / sum(abs2, y[itrain])
end
y = data
loss = misfit(pm_wi, y)

seabed_logit(cb) = log((cb - model_wi.cb_lo) / (model_wi.cb_hi - cb))
cb_scan = 1525.0:50.0:2475.0
scan = map(cb_scan) do cb
  pm_wi.params.seabed.qc = seabed_logit(cb)
  loss(pm_wi.params, nothing)
end
pm_wi.params.seabed.qc = seabed_logit(cb_scan[argmin(scan)])

DataDrivenAcoustics.fit!(pm_wi, loss; optimizer=BFGS(), maxiters=150, show_progress=10);
```

The least-squares source factor is then folded into the model, so it predicts
the measured field directly:

```julia
function fold_source!(pm)
  s = best_source_factor(acoustic_field(pm, tx, rxs[itrain]), y[itrain]) *
      complex(pm.params.s_re, pm.params.s_im)
  pm.params.s_re, pm.params.s_im = real(s), imag(s)
  pm
end
fold_source!(pm_wi);
heldout(pm) = (p = acoustic_field(pm, tx, rxs[ival]); sum(abs2, p .- y[ival]) / sum(abs2, y[ival]))
```

## 6. Calculate the physics of the learned environment

With k(z) = ω/c(z) and k_b = ω/c_b from the learned sound speed and seabed:

The steepest grazing angle of energy that stays trapped in the waveguide:

$$
\theta_c = \arccos\left(\frac{\min_z c(z)}{c_b}\right)
$$

The number of trapped modes:

$$
M \approx \frac{1}{\pi}\int_0^D \sqrt{\max\left(k(z)^2 - k_b^2,\, 0\right)}\,dz
$$

The mode wavenumbers themselves are read off the learned kernel g(kᵣ, z): each
trapped mode is a peak of the depth-integrated power

$$
S(k_r) = \int_0^D \left|g(k_r, z)\right|^2 dz, \qquad k_b < k_r < \frac{\omega}{\min_z c(z)}
$$

refined to below the grid spacing by fitting a parabola to log S around each
peak:

```julia
sb = seabed_parameters(model_wi, pm_wi.params)
zg = range(0.0, -D; length=201)
c = sound_speed_grid(model_wi, pm_wi.params).(zg)
kz, kb = 2π * f ./ c, 2π * f / sb.c
θc = acosd(minimum(c) / sb.c)
M  = sum(sqrt.(max.(kz .^ 2 .- kb^2, 0.0))) * (D / (length(zg) - 1)) / π

G = wavenumber_kernel(model_wi, pm_wi.params)
S = vec(sum(abs2, G; dims=1))
klo_t, khi_t = 2π * f / sb.c, 2π * f / minimum(c)
band = (klo_t .< model_wi.kr .< khi_t)
Smax = maximum(S[band])
kr_modes = Float64[]
for i ∈ 2:length(S)-1
  if band[i] && S[i] > S[i-1] && S[i] >= S[i+1] && S[i] > 1e-3Smax
    y1, y2, y3 = log(S[i-1]), log(S[i]), log(S[i+1])
    push!(kr_modes, model_wi.kr[i] + 0.5model_wi.Δkr * (y1 - y3) / (y1 - 2y2 + y3))
  end
end
sort!(kr_modes; rev=true)
println("trapped modes M ≈ $(round(Int, M)) ($(length(kr_modes)) kernel peaks), θc = $(round(θc; digits=1))°")
```

For seed 7 at 100 Hz: about 26 trapped modes and θ_c ≈ 44°.

## 7. Choose a model for each region

This applies the rules from the top of the page to the quantities calculated
in step 6:

```julia
θ_PE, M_mode, M_ray, fade = 60.0, 20, 60, 200.0
rn = 3D
far = θc > θ_PE ? :WI : (M <= M_mode ? :MBNN : :PE)
if M > M_ray && far == :PE
  # many modes: WI only in the near field, RBNN where the measurements are, PE elsewhere
  a, b = max(rn, window[1] / 1.12), min(RMAX, window[2] * 1.12)
  regions = [(0.0, rn, :WI), (rn, a, :PE), (a, b, :RBNN), (b, RMAX, :PE)]
else
  # WI as far as its grid already reaches, then the far-field model
  r_wi = rmax_train - fade
  regions = [(0.0, r_wi, :WI), (r_wi, RMAX, far)]
end
filter!(r -> r[2] - r[1] > 1.0, regions)
println("M = $(round(Int, M)), θc = $(round(θc; digits=1))°")
for (lo, hi, name) ∈ regions
  println("  $(lo)–$(hi) m: $(name)")
end
```

For seed 7 at 100 Hz the choice works out as follows:

| Check | Value | Outcome |
|---|---|---|
| M > 60? | M ≈ 26 | No, so RBNN is not used; WI covers up to the end of its grid, 7375 m |
| θ_c > 60°? | θ_c ≈ 44° | No, so PE is accurate enough beyond the WI range |
| M ≤ 20? | M ≈ 26 | No, too many modes for MBNN |

So the field is WI up to 7375 m and PE from there to 20 km.

## 8. Build the models from the learned environment

None of these models is trained by gradient descent. All four are built so
step 11 can compare them; only the ones chosen in step 7 go into the stitched
field.

**PE** uses the same parameters as WI, so the environment is copied across as
it is. A finer depth step and a reference sound speed equal to the mean of the
learned profile keep PE's own approximation error small; only the source
normalisation is recalibrated:

```julia
model_pe = ParabolicEquationNN_2D(D, f, zs; c0=mean(c), dz=0.25);
pm_pe = DataDrivenPropagationModel(model_pe, copy(pm_wi.params), pm_wi.c);
fold_source!(pm_pe);
```

**MBNN** gets WI's sound-speed network and the mode wavenumbers from step 6.
Its field is linear in the mode amplitudes, so they are fitted to the training
measurements by linear least squares:

```julia
nm = length(kr_modes)
model_mb = ModalBasisNN_2D(D, f; rref=sum(window) / 2, nmodes=nm, nhidden=model_wi.nhidden);
pm_mb = DataDrivenPropagationModel(model_mb; rng=StableRNG(42));
for s ∈ (:W1, :b1, :W2)
  getproperty(pm_mb.params.ssp, s) .= Float32.(getproperty(pm_wi.params.ssp, s))
end
pm_mb.params.ssp.b2 = Float32(pm_wi.params.ssp.b2)
tk = (kr_modes .- model_mb.klo) ./ (model_mb.khi - model_mb.klo)
pm_mb.params.qkr .= Float32.(log.(tk ./ (1 .- tk)))
amps = collect(Iterators.product((:A_re, :A_im, :B_re, :B_im), 1:nm))
for (a, m) ∈ amps
  getproperty(pm_mb.params, a)[m] = 0f0
end
P = Matrix{ComplexF64}(undef, length(itrain), length(amps))
for (j, (a, m)) ∈ enumerate(amps)
  getproperty(pm_mb.params, a)[m] = 1f0
  P[:, j] = acoustic_field(pm_mb, tx, rxs[itrain])
  getproperty(pm_mb.params, a)[m] = 0f0
end
v = [real.(P); imag.(P)] \ [real.(y[itrain]); imag.(y[itrain])]
for (j, (a, m)) ∈ enumerate(amps)
  getproperty(pm_mb.params, a)[m] = Float32(v[j])
end
```

**RBNN** represents each mode as an up-going and a down-going plane wave at
grazing angle arccos(kᵣ/k), with complex amplitudes fitted by least squares.
Like every model in the package, each plane wave's phase falls along its
direction of travel:

```julia
angs = vcat(acos.(min.(kr_modes ./ khi_t, 1.0)), -acos.(min.(kr_modes ./ khi_t, 1.0)))
pm_rb = DataDrivenPropagationModel(RayBasisNN_2D(length(angs)); rng=StableRNG(42),
                                   soundspeed=minimum(c));
kw = 2π * f / Float64(pm_rb.c)
Φ = [exp(-im * kw * (cos(θ) * location(r).x + sin(θ) * location(r).z)) for r ∈ rxs[itrain], θ ∈ angs]
av = Φ \ y[itrain]
pm_rb.params.A .= Float32.(abs.(av))
pm_rb.params.ϕ .= Float32.(angle.(av) ./ 2π)
pm_rb.params.θ .= Float32.(angs ./ 2π)
```

The held-out error of each model, on the 80 measurements none of them saw:

```julia
models = Dict(:WI => pm_wi, :PE => pm_pe, :MBNN => pm_mb, :RBNN => pm_rb)
for name ∈ (:WI, :PE, :MBNN, :RBNN)
  println("$(name) held-out relative error: ", round(heldout(models[name]); sigdigits=2))
end
if far == :WI
  model_far = WavenumberIntegrationNN_2D(D, f, zs; rmax=RMAX + fade, ngrid=length(model_wi.zgrid));
  models[:WI] = DataDrivenPropagationModel(model_far, copy(pm_wi.params), pm_wi.c)
end
```

For seed 7:

| Model | Held-out relative error |
|---|---|
| WI | 0.0096 |
| PE | 0.0092 |
| MBNN | 0.26 |
| RBNN | 0.11 |

## 9. Predict each region and stitch

```julia
ranges = 100.0:5.0:RMAX
depths = -(D - 5):5.0:-5.0
grid = AcousticReceiverGrid2D(ranges, depths)
p_true = acoustic_field(kraken, tx, grid)
ramp(x) = clamp(x, 0.0, 1.0)
weight(r, lo, hi) = min(lo == 0.0 ? 1.0 : ramp((r - lo) / fade + 0.5),
                        hi == RMAX ? 1.0 : ramp((hi - r) / fade + 0.5))
p_st = zeros(ComplexF64, length(ranges), length(depths))
for (lo, hi, name) ∈ regions
  rows = findall(r -> lo - fade / 2 <= r <= hi + fade / 2, ranges)
  sub = ranges[first(rows):last(rows)]
  p_st[rows, :] .+= weight.(sub, lo, hi) .* acoustic_field(models[name], tx, AcousticReceiverGrid2D(sub, depths))
end
p_alone = Dict(name => ComplexF64.(acoustic_field(models[name], tx, grid)) for name ∈ (:PE, :MBNN, :RBNN))
```

The stitched field against the ground truth over the full waveguide. The dots
are the measurements (black for training, white for held-out), the dashed
red lines are the boundaries between the chosen models, and each region of the
stitched field is labelled with the model used there:

```julia
tl(p) = -20 .* log10.(abs.(p) .+ 1e-30)
function mark!(p)
  scatter!(p, rpos[1, itrain], rpos[2, itrain]; markersize=1, color=:black,
           markerstrokewidth=0, label="training")
  scatter!(p, rpos[1, ival], rpos[2, ival]; markersize=1, color=:white,
           markerstrokewidth=0, label="held out")
  vline!(p, collect(window); color=:black, lw=1.2, label="")
  for (lo, _, _) ∈ regions[2:end]
    vline!(p, [lo]; color=:red, ls=:dash, lw=1.5, label="")
  end
  p
end
function label_regions!(p)
  for (lo, hi, name) ∈ regions
    annotate!(p, (lo + hi) / 2, -0.08D, text(string(name), :white, 12, :bold))
  end
  p
end
regions_title = join(["$(name) $(Int(lo))–$(Int(hi)) m" for (lo, hi, name) ∈ regions], ", ")
g_true = mark!(plot(grid, tl(p_true); clim=(50, 100), title="Ground truth (seed $(seed), $(Int(f)) Hz)"))
g_st = label_regions!(mark!(plot(grid, tl(p_st); clim=(50, 100), title="Stitched: $(regions_title)")))
plot(g_true, g_st; layout=(2, 1), size=(1300, 800), margin=5Plots.mm)
```

<img src="../docs/images/unknown-regions.png" width="900">

## 10. Reveal the hidden environment

The environment learned in step 5, against the one the models were never
given:

```julia
println("seabed c: learned $(round(sb.c; digits=1)), hidden $(round(hidden.c; digits=1)) m/s; ",
        "ρ: learned $(round(sb.ρ; digits=2)), hidden $(round(hidden.ρ; digits=2))")
println("water c RMSE: $(round(sqrt(mean(abs2, c .- true_ssp.(zg))); digits=2)) m/s")
plot(true_ssp.(zg), zg; lw=2.5, label="hidden c(z)", xlabel="c (m/s)", ylabel="z (m)",
     title="seed $(seed): c_b = $(round(Int, sb.c)) m/s (hidden $(round(Int, hidden.c)))")
plot!(c, zg; lw=2.5, ls=:dash, label="learned c(z)")
```

<img src="../docs/images/unknown-ssp.png" width="600">

For seed 7 the seabed sound speed is recovered to within 1% (2092 vs 2073 m/s),
the density ratio to 1.64 (true 1.53), and the water sound-speed profile to
0.57 m/s RMS.

## 11. Accuracy along 100 m depth over the full 20 km

Pointwise transmission loss compares the exact interference pattern; far from
the measurements it is very sensitive to small errors in the mode
wavenumbers, since a mode's phase error grows as Δkᵣ·r. Transmission loss
averaged over 500 m of range compares the energy level instead, which is the
fair test of extrapolation:

```julia
function range_average(p, len)
  I = abs2.(p)
  n = round(Int, len / step(ranges)) ÷ 2
  out = similar(I)
  for j ∈ axes(I, 2), i ∈ axes(I, 1)
    out[i, j] = mean(@view I[max(1, i - n):min(size(I, 1), i + n), j])
  end
  -10 .* log10.(out)
end

iz = argmin(abs.(depths .+ 100.0))
zline = -depths[iz]
cols = [:stitched, :PE, :MBNN, :RBNN]
line = Dict(:stitched => p_st[:, iz:iz], (n => p_alone[n][:, iz:iz] for n ∈ (:PE, :MBNN, :RBNN))...)
avg = Dict(n => range_average(line[n], 500.0)[:, 1] for n ∈ cols)
pt  = Dict(n => tl(line[n])[:, 1] for n ∈ cols)
avg_t = range_average(p_true[:, iz:iz], 500.0)[:, 1]
pt_t  = tl(p_true[:, iz])

function shade!(p)
  vspan!(p, collect(window); alpha=0.15, color=:gray, label="measurements")
  for (lo, _, name) ∈ regions[2:end]
    vline!(p, [lo]; color=:red, ls=:dash, label="→ $(name)")
  end
  p
end
```

Range-averaged transmission loss from every model, against the ground truth:

```julia
fig = plot(ranges, avg_t; lw=3, color=:black, label="ground truth", xlabel="range (m)",
           ylabel="TL (dB)", yflip=true, size=(1300, 500), margin=5Plots.mm,
           title="TL at $(zline) m, averaged over 500 m of range")
for n ∈ cols
  plot!(fig, ranges, avg[n]; lw=n == :stitched ? 2 : 1.2, ls=n == :stitched ? :solid : :dash,
        label=string(n))
end
shade!(fig)
```

<img src="../docs/images/unknown-tl100.png" width="900">

Pointwise transmission loss, stitched against the ground truth:

```julia
fig = plot(ranges, pt_t; lw=1, color=:black, label="ground truth", xlabel="range (m)",
           ylabel="TL (dB)", yflip=true, size=(1300, 500), margin=5Plots.mm,
           title="TL at $(zline) m, pointwise", ylims=(40, 100))
plot!(fig, ranges, pt[:stitched]; lw=1, alpha=0.8, label="stitched")
shade!(fig)
```

<img src="../docs/images/unknown-tl100-pointwise.png" width="900">

The range-averaged error of each model in 1 km bins:

```julia
bins = 0.0:1000.0:RMAX-1000.0
binerr(x, ref) = [(i = lo .<= ranges .< lo + 1000.0; any(i) ? sqrt(mean(abs2, x[i] .- ref[i])) : NaN)
                  for lo ∈ bins]
fig = plot(xlabel="range (m)", ylabel="TL RMSE (dB)", size=(1300, 500), margin=5Plots.mm,
           title="Range-averaged TL error at $(zline) m, in 1 km bins")
for n ∈ cols
  plot!(fig, bins .+ 500.0, binerr(avg[n], avg_t); marker=:circle, lw=n == :stitched ? 2.5 : 1.2,
        label=string(n))
end
shade!(fig)
```

<img src="../docs/images/unknown-error.png" width="900">

And the same errors in 2 km bands:

```julia
e(x, ref, i) = rpad(round(sqrt(mean(abs2, x[i] .- ref[i])); digits=2), 10)
println(rpad("range (m)", 18), rpad("range-averaged", 40), "pointwise")
println(rpad("", 18), join(rpad.(string.(cols), 10)), join(rpad.(string.(cols), 10)))
for lo ∈ 0.0:2000.0:RMAX-2000.0
  i = lo .<= ranges .< lo + 2000.0
  tag = lo < window[2] && lo + 2000.0 > window[1] ? " *" : ""
  println(rpad("$(Int(lo))–$(Int(lo + 2000))$(tag)", 18),
          join([e(avg[n], avg_t, i) for n ∈ cols]), join([e(pt[n], pt_t, i) for n ∈ cols]))
end
```

For seed 7 (TL RMSE in dB at 100 m depth; * marks bands overlapping the
measurement window):

| Range (m) | Averaged: stitched | PE | MBNN | RBNN | Pointwise: stitched | PE | MBNN | RBNN |
|---|---|---|---|---|---|---|---|---|
| 0–2000 | 0.44 | 0.27 | 3.47 | 10.69 | 2.30 | 1.90 | 7.23 | 11.26 |
| 2000–4000 | 0.25 | 0.21 | 1.00 | 2.10 | 1.71 | 1.36 | 4.78 | 5.66 |
| 4000–6000 * | 0.20 | 0.22 | 1.89 | 0.87 | 2.23 | 1.53 | 6.02 | 4.35 |
| 6000–8000 * | 0.18 | 0.15 | 3.05 | 1.40 | 1.92 | 1.34 | 7.46 | 5.23 |
| 8000–10000 | 0.39 | 0.39 | 1.88 | 2.95 | 2.17 | 2.17 | 5.05 | 4.79 |
| 10000–12000 | 0.38 | 0.38 | 3.07 | 1.98 | 1.44 | 1.44 | 7.21 | 4.42 |
| 12000–14000 | 0.40 | 0.40 | 1.61 | 4.68 | 2.75 | 2.75 | 5.65 | 7.20 |
| 14000–16000 | 0.67 | 0.67 | 1.81 | 5.19 | 2.76 | 2.76 | 6.35 | 7.93 |
| 16000–18000 | 0.31 | 0.31 | 3.31 | 3.54 | 2.18 | 2.18 | 7.59 | 6.72 |
| 18000–20000 | 0.73 | 0.73 | 3.39 | 5.35 | 3.19 | 3.19 | 7.52 | 8.49 |

From measurements in a single 2 km patch, the stitched field stays within
0.2–0.7 dB of the ground truth in range-averaged transmission loss across the
full 20 km, 13 km beyond the last measurement. MBNN and RBNN, which describe
the field rather than the environment, are least accurate away from the data,
which is why the rules in step 7 only use them where their assumptions hold.

## Notes

- **The near field.** Kraken, which computes the ground truth, includes only
  the trapped modes, so within a few water depths of the source the truth
  itself lacks the near-field continuum that WI computes. The 0–2000 m band
  partly reflects that.
- **Thresholds.** The 60° and 20-mode limits are rules of thumb. They can be
  tuned by running several seeds and frequencies and comparing the selected
  model with the most accurate one.
- **Range-dependent environments.** Everything here assumes the environment is
  the same at every range. Over large areas it often is not; the learned
  environment then fits the measurements but drifts further away. PE is the
  natural model to extend to that case, since it marches in range.
