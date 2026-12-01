# Predicting the field in an unknown environment

This example shows how to use `DataDrivenAcoustics` when you know almost
nothing about the environment: not the sound-speed profile, not the seabed, not
the source level. From complex-field measurements in one small patch of a
large waveguide, it recovers the environment, checks the fit, and then
predicts the field everywhere else. Paste each block into the Julia REPL in
order.

To test this honestly, the ground truth is a **randomly generated environment**:
a random water depth, sound-speed profile and seabed, drawn fresh from a seed.
The model is never told any of it. Measurements come from a 2 km window
somewhere inside a 20 km waveguide, and the prediction is compared against the
true field over the full 20 km. Change the seed to get a different world.

The model used is `WavenumberIntegrationNN_2D`. It learns the environment
itself (the water sound speed c(z), and the seabed sound speed, density and
attenuation) and computes the field from it by wavenumber integration. Because
one environment explains the whole field, a model fitted in one window carries
over to every range.

> [!NOTE]
> The kernel is evaluated in parallel, and a 20 km waveguide makes it large.
> Start Julia with threads enabled, otherwise training runs on a single core:
> ```
> julia -t auto
> ```

## 1. What you need to know

| You provide | The model learns |
|---|---|
| Complex pressure at each receiver | Water sound-speed profile c(z) |
| Receiver positions (range, depth) | Seabed sound speed, density and attenuation |
| Source depth and frequency | Source level and phase |
| Water depth D | |

The environment is assumed to be the same at every range (no sloping seabed
or changing sediment). The random environment below satisfies this, so any
error in the prediction comes from the inversion, not the assumption.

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

Every quantity is drawn at random from a seeded generator, within ranges
typical of a shallow continental shelf:

- the water depth D, between 100 and 300 m;
- a sound-speed profile with a surface mixed layer, a thermocline of random
  depth, thickness and strength, and a slow change towards the seabed;
- a fluid seabed with random sound speed and density;
- the source depth.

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

The depth and source position are printed because they are the inputs you
would know in practice. The sound-speed profile and seabed stay hidden until
step 8.

## 4. Generate the ground truth and the measurements

Kraken computes the true field in the hidden environment, out to 20 km. The
measurements are 400 random receivers inside a 2 km window that starts at a
random range, between 10% and 90% of the water depth:

```julia
const RMAX = 20000.0
true_env = UnderwaterEnvironment(bathymetry=D, soundspeed=true_ssp,
                                 seabed=FluidBoundary(1000 * hidden.ρ, hidden.c))
kraken = Kraken(true_env; rmax=RMAX)
tx = AcousticSource(0.0, zs, f)

w0 = round(draw(2000.0, 16000.0))                # start of the measurement window
window = (w0, w0 + 2000.0)
rpos = rand(StableRNG(seed + 1), 2, 400) .* [2000.0, 0.8D] .+ [w0, -0.9D]
rxs = [AcousticReceiver(rpos[1, i], rpos[2, i]) for i ∈ 1:size(rpos, 2)]
data = ComplexF64.(acoustic_field(kraken, tx, rxs))
println("measurements from $(window[1]) to $(window[2]) m")
```

With your own data, replace steps 3 and 4 with `D`, `f`, `zs`, `rxs`, `data`
and `tx = AcousticSource(0.0, zs, f)`, and skip the comparisons against
`kraken` and `hidden` later on.

## 5. Hold some measurements back

A fifth of the measurements are kept aside and never used for training, so
step 7 can check the fit on data the model has not seen:

```julia
idx = randperm(StableRNG(seed + 2), length(rxs))
nval = length(rxs) ÷ 5
ival, itrain = idx[1:nval], idx[nval+1:end]
```

## 6. Learn the environment

Only the water depth, frequency and source depth go into the model. `rmax`
sets the integration grid, and covers the full 20 km we will predict over, not
just the window. The sound-speed and seabed bounds are left at their defaults,
which cover the random environments above:

```julia
model = WavenumberIntegrationNN_2D(D, f, zs; rmax=RMAX)
pm = DataDrivenPropagationModel(model; rng=StableRNG(42))
```

The loss is a relative complex-field misfit on the training measurements. The
source level and phase are unknown, but they are a single complex number that
enters the field linearly, so rather than training it, it is solved exactly by
least squares on every evaluation:

```julia
best_source_factor(p, y) = sum(conj.(p) .* y) / sum(abs2, p)

relative_misfit(y) = (ps, _) -> begin
  p = acoustic_field(pm(ps), tx, rxs[itrain])
  sum(abs2, best_source_factor(p, y[itrain]) .* p .- y[itrain]) / sum(abs2, y[itrain])
end
```

The model assumes e^{-iωt} time dependence. If the data use the opposite
convention, the field is the complex conjugate, and the conjugated data will
fit much better, so both are tried:

```julia
flip = relative_misfit(conj.(data))(pm.params, nothing) <
       relative_misfit(data)(pm.params, nothing)
y = flip ? conj.(data) : data
loss = relative_misfit(y)
println("time convention: ", flip ? "conjugated" : "as is")
```

The misfit has local minima in the seabed sound speed, so a coarse scan picks
the starting point:

```julia
seabed_logit(cb) = log((cb - model.cb_lo) / (model.cb_hi - cb))
cb_scan = 1525.0:50.0:2475.0
scan = map(cb_scan) do cb
  pm.params.seabed.qc = seabed_logit(cb)
  loss(pm.params, nothing)
end
pm.params.seabed.qc = seabed_logit(cb_scan[argmin(scan)])
```

`fit!` then trains the model with forward-mode AD. The first iteration
includes compilation, and the 20 km integration grid makes each iteration
slower than in the other examples, so this takes a while:

```julia
DataDrivenAcoustics.fit!(pm, loss; optimizer=BFGS(), maxiters=50, show_progress=5)
println("training misfit: ", round(loss(pm.params, nothing); sigdigits=3))
```

The least-squares source factor is then folded into the model, so it predicts
the measured field directly:

```julia
s = best_source_factor(acoustic_field(pm, tx, rxs[itrain]), y[itrain]) *
    complex(pm.params.s_re, pm.params.s_im)
pm.params.s_re, pm.params.s_im = real(s), imag(s)
```

## 7. Check the fit on held-out data

The relative complex-field error on the held-out measurements. This is the
check available with real data, where there is no ground truth:

```julia
pval = acoustic_field(pm, tx, rxs[ival])
println("held-out relative error: ",
        round(sum(abs2, pval .- y[ival]) / sum(abs2, y[ival]); sigdigits=2))
```

## 8. Reveal the hidden environment

The inverted seabed and sound-speed profile, against the random environment
the model was never given:

```julia
sb = seabed_parameters(model, pm.params)
println("seabed c: learned ", round(sb.c; digits=1), " m/s, hidden ", round(hidden.c; digits=1))
println("seabed ρ: learned ", round(sb.ρ; digits=2), ", hidden ", round(hidden.ρ; digits=2))

z = -model.zgrid
c_pred = sound_speed_grid(model, pm.params).(z)
println("water c RMSE: ", round(sqrt(mean(abs2, c_pred .- true_ssp.(z))); digits=2), " m/s")

plot(true_ssp.(z), z; lw=2.5, label="hidden c(z)", xlabel="c (m/s)", ylabel="z (m)",
     title="seed $(seed): c_b = $(round(Int, sb.c)) m/s (hidden $(round(Int, hidden.c)))")
plot!(c_pred, z; lw=2.5, ls=:dash, label="learned c(z)")
```

<img src="../docs/images/unknown-ssp.png" width="600">

## 9. Compare the field over the full 20 km

Transmission loss over the whole waveguide, from the hidden environment and
from the learned one. The black dots are the measurements the model was
trained on, the white dots the held-out ones, and the black lines mark the
2 km window; the other 18 km is pure prediction:

```julia
ranges = 500.0:50.0:RMAX
depths = -(D - 5):5.0:-5.0
rx = AcousticReceiverGrid2D(ranges, depths)
tl_true = transmission_loss(kraken, tx, rx)
tl_pred = transmission_loss(pm, tx, rx)

function mark_measurements!(p)
  scatter!(p, rpos[1, itrain], rpos[2, itrain]; markersize=1, color=:black,
           markerstrokewidth=0, label="training")
  scatter!(p, rpos[1, ival], rpos[2, ival]; markersize=1, color=:white,
           markerstrokewidth=0, label="held out")
  vline!(p, collect(window); color=:black, lw=1.2, label="")
end

p1 = plot(rx, tl_true; clim=(50, 100), title="Ground truth (hidden environment)")
mark_measurements!(p1)
p2 = plot(rx, tl_pred; clim=(50, 100), title="Prediction (learned environment)")
mark_measurements!(p2)
plot(p1, p2; layout=(2, 1), size=(1300, 800), margin=5Plots.mm)
```

<img src="../docs/images/unknown-field.png" width="900">

The whole 20 km is a lot to show at once, so the window itself can be hard to
see. The same plots zoomed in on it, with 1 km either side:

```julia
zoom = (window[1] - 1000.0, window[2] + 1000.0)
plot(plot(p1; xlims=zoom), plot(p2; xlims=zoom); layout=(1, 2), size=(1300, 450),
     margin=5Plots.mm)
```

<img src="../docs/images/unknown-window.png" width="900">

The error in 2.5 km bands shows how well the prediction holds up with
distance from the window:

```julia
for lo ∈ 0.0:2500.0:RMAX-2500.0
  i = lo .<= ranges .< lo + 2500.0
  rmse = sqrt(mean(abs2, tl_pred[i, :] .- tl_true[i, :]))
  inside = lo < window[2] && lo + 2500.0 > window[1] ? "  (includes the window)" : ""
  println("$(Int(lo))–$(Int(lo + 2500)) m: TL RMSE ", round(rmse; digits=2), " dB", inside)
end
```

And transmission loss along one depth, through the window and beyond:

```julia
iz = argmin(abs.(depths .- zs))
plot(ranges, tl_true[:, iz]; label="ground truth", xlabel="range (m)", ylabel="TL (dB)",
     title="TL at the source depth ($(-zs) m)", yflip=true)
plot!(ranges, tl_pred[:, iz]; label="prediction", ls=:dash)
vspan!(collect(window); alpha=0.15, color=:gray, label="measurement window")
```

<img src="../docs/images/unknown-tl.png" width="900">

## Notes

- **Other environments.** Changing `seed` draws a new depth, sound-speed
  profile, seabed, source depth and measurement window. Most seeds should
  invert well; a seed where they do not is a useful test case in its own
  right.
- **Complex data.** The model is fitted to the complex field, which carries
  phase as well as amplitude. With transmission loss only (amplitude, no
  phase), the misfit would compare `abs.(p)` instead; the inversion still
  works, but less reliably.
- **Water depth.** D is the one environmental quantity the model needs. If it
  is uncertain, the same scan used for the seabed in step 6 can be run over a
  few candidate depths, keeping the one with the lowest misfit.
- **Range-dependent environments.** In real data over large areas, the seabed
  and sound speed often change with range. A single learned environment then
  fits the measurement window but drifts further away, which shows up in
  step 9 as error growing with distance from the window.
