[![CI](https://github.com/org-arl/DataDrivenAcoustics.jl/workflows/CI/badge.svg)](https://github.com/org-arl/DataDrivenAcoustics.jl/actions)

# DataDrivenAcoustics

This package provides physics-based data-driven acoustic propagation models for use with UnderwaterAcoustics.jl. Four model families are currently available: a ray-basis neural network (RBNN) for deep and mid-water propagation; a modal-basis neural network (MBNN) for shallow-water waveguides, which additionally inverts for the sound-speed profile; and two full-wave models that learn the environment itself, a learnable wavenumber-integration model (a learnable fast-field program) and a learnable parabolic-equation model, both of which invert for the sound-speed profile and the seabed.

This package first builds upon the ideas discussed in our journal paper "Data-Aided Underwater Acoustic Ray Propagation Modeling" published on IEEE Journal of Oceanic Engineering (available [online](https://ieeexplore.ieee.org/abstract/document/10224658)). It provides a Ray-basis neural network implementation for use with [`UnderwaterAcoustics.jl`](https://github.com/org-arl/UnderwaterAcoustics.jl).

This package also builds upon the ideas discussed in our journal paper "Physics-Aided Data-Driven Modal Ocean Acoustic Propagation Modeling", (available [online](https://arl.nus.edu.sg/wp-content/uploads/2022/09/Kexin_Physics-aided_ICAKorea2022.pdf)). It provides a Modal-basis neural network implementation for use with [`UnderwaterAcoustics.jl`](https://github.com/org-arl/UnderwaterAcoustics.jl).

Conventional acoustic propagation models require accurate environmental knowledge to be available beforehand. While data-driven techniques might allow us to model acoustic propagation without the need for extensive prior environmental knowledge, such techniques tend to be data-hungry. We propose physics-based data-driven acoustic propagation modeling approaches that enable us to train models with only a small amount of data. The proposed modeling frameworks are not only data-efficient, but also offer flexibility to incorporate varying degrees of environmental knowledge, and generalize well to permit extrapolation beyond the area where data were collected.

## Choosing a model

| Model | Best suited for | Range of validity | What it learns | Main limitations |
|---|---|---|---|---|
| `RayBasisNN_2D` (RBNN) | Deep and mid-water propagation at higher frequencies, where the field is well described by a few ray paths | Moderate ranges with a small number of boundary bounces | Ray amplitudes and arrivals, fitted to transmission loss | No environmental inversion; ray theory is less accurate at low frequency in shallow water |
| `ModalBasisNN_2D` (MBNN) | Shallow-water, low-frequency waveguides with a few propagating modes | Far field, beyond a few water depths from the source | Modal wavenumbers and amplitudes, plus the sound-speed profile | Range-independent; omits leaky modes and the near-field continuum; single frequency |
| `WavenumberIntegrationNN_2D` (WI) | Range-independent waveguides where the full field is wanted, including near the source | All ranges up to the chosen `rmax`, including the near field and steep angles | The environment: sound-speed profile, plus seabed sound speed, density and attenuation | Range-independent; fluid half-space seabed; single frequency and known source depth; slower training (`ForwardDiff`) |
| `ParabolicEquationNN_2D` (PE) | Mid- to long-range propagation, with fast training | Away from the immediate vicinity of the source, for energy within moderate angles of the horizontal | The environment: sound-speed profile, plus seabed sound speed, density and attenuation | One-way (no backscatter); less accurate very close to the source and at very steep angles; single frequency and known source depth |

> [!NOTE]
> The API for `DataDrivenAcoustics.jl` changed significantly in `v0.3` to align itself with newer versions of `UnderwaterAcoustics.jl`. Some of the functionality from `v0.2` has not yet been ported to `v0.3`, so if you need older functionality, please use `v0.2`. We will add back much of the functionality and more soon!

## Installation

```julia
julia> # press ]
pkg> add UnderwaterAcoustics, DataDrivenAcoustics
```

## Usage

We first start by loading some helpful dependencies:
```julia
using UnderwaterAcoustics
using DataDrivenAcoustics
using StableRNGs
using Plots
```

### Ray models

We prepare a dataset by sampling transmission loss at 1000 random locations from a `PekerisRayTracer` propagation model:
```julia
env = UnderwaterEnvironment(seabed=Rock, bathymetry=200.0)
pm1 = PekerisRayTracer(env; max_bounces=3)
tx = AcousticSource(0, -11, 250)
rxpos = rand(StableRNG(27), 2, 1000) .* [200.0, 40.0] .+ [5500.0, -110.0]
rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
xloss = Float32.(transmission_loss(pm1, tx, rxs))
```
We use a `StableRNG` random number generator for reproducibility of this example. We now have transmission loss data measured at 1000 random locations in a 5.5 to 5.7 km range and 70 to 110 m depth.

We would like to use this data to build a data-driven propagation model:
```julia
pm = DataDrivenPropagationModel(RayBasisNN_2D(60); rng=StableRNG(42))
```
This creates an untrained model, initialized with random weights. We next prepare a loss function that measures the prediction error for the dataset we created:
```julia
rxs = [AcousticReceiver(x, z) for (x, z) ∈ zip(rxpos[1,:], rxpos[2,:])]
loss = TransmissionLossMSE(pm, AcousticSource(nothing, 250), rxs, xloss)
```
Once we have the loss function, we can train the propagation model. We do the training in 2-phases, as is common for physics-guided problems. The first phase uses an `Adam` optimizer to find a good solution:
```julia
DataDrivenAcoustics.fit!(pm, loss;
  optimizer = Adam(5e-6),           # ADAM with specified learning rate
  minloss = 100,                    # minimize until loss < 100
  maxiters = 5000,                  # or until 5000 epochs have passed
  show_progress = 100)              # print progress every 100 epochs
```
The second phase uses a `BFGS` optimizer to refine the solution to a local minimum:
```julia
DataDrivenAcoustics.fit!(pm, loss;
  optimizer = BFGS(),               # BFGS quasi-Newton optimizer
  maxiters = 200,                   # minimize to a maximum of 200 iterations
  show_progress = 1)                # print progress every iteration
```
We can now use the model to predict transmission loss in an area of interest. Note that the model is able to extrapolate well beyond the area where measurements were made (shown as block dots below):
```julia
rx = AcousticReceiverGrid2D(5300:6000, -200:-20)
x = transmission_loss(pm, AcousticSource(nothing, 250), rx)
plot(rx, x; clim=(50,100), xlims=(5300,6000), ylims=(-200,-20))
scatter!([p for p ∈ zip(rxpos[1,:], rxpos[2,:])]; markersize=0.5, color=:black)
```
![](docs/images/ex1.png)

We compare this with the ground truth from the original physics-based propagation model:
```julia
x = transmission_loss(pm1, tx, rx)
plot(rx, x; clim=(50,100), xlims=(5300,6000), ylims=(-200,-20))
scatter!([p for p ∈ zip(rxpos[1,:], rxpos[2,:])]; markersize=0.5, color=:black)
```
![](docs/images/ex1-gt.png)

While we see that the match is not perfect, it is pretty impressive given that we have no measurements in the extrapolated area!

### Modal models

For shallow-water waveguides, where the field is well described by a small number of propagating modes, we use `ModalBasisNN_2D` instead. The workflow is the same as above, with three differences: the model is trained on the complex field (magnitude and phase) rather than transmission loss, it is tied to a single frequency fixed at construction time, and it additionally recovers the sound-speed profile.

The dataset comes from a `PekerisModeSolver`, sampled at 400 random locations:
```julia
env = UnderwaterEnvironment(bathymetry=200.0, soundspeed=1500.0,
                            seabed=FluidBoundary(1800.0, 1650.0))
pm1 = PekerisModeSolver(env; nmodes=12)
tx = AcousticSource(0.0, -40.0, 100.0)
rxpos = rand(StableRNG(1224), 2, 400) .* [400.0, 170.0] .+ [2000.0, -185.0]
rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
xfield = ComplexF32.(acoustic_field(pm1, tx, rxs))
```
This gives complex field samples in a 2.0 to 2.4 km range and 15 to 185 m depth, in a 200 m waveguide at 100 Hz.

The model takes the waveguide depth and source frequency, and is wrapped in the same framework:
```julia
pm = DataDrivenPropagationModel(
  ModalBasisNN_2D(200.0, 100.0; nmodes=12, nhidden=16, cinit=1500.0,
                  rref=2200.0, seabed=FluidBoundary(1800.0, 1650.0));
  rng=StableRNG(42))
```
The learned c(z) is squashed into (`cmin`, `cmax`), 1400–1600 m/s by default, and cannot reach either endpoint, so pass other bounds if the true sound speed may lie outside that range. `rref` is required; choose a range near the middle of the measurement band. `seabed` should match the ground-truth environment where possible — it's only used to warm-start the initial wavenumber guess, but a mismatched seabed can slow convergence noticeably.

The loss measures complex field error with L1 regularization on the modal coefficients:
```julia
loss = ComplexAmplitudeMSE(pm, tx, rxs, xfield; sparsity=1f-4)
```
The `sparsity` weight must be scaled to the magnitude of the data — too large a value drives the coefficients to zero and the model predicts a null field.

Training uses the package's own `fit!`:
```julia
DataDrivenAcoustics.fit!(pm, loss;
  optimizer = Adam(5e-6),           # ADAM with specified learning rate
  maxiters = 5000,                  # minimize for 5000 epochs
  show_progress = 100)              # print progress every 100 epochs

DataDrivenAcoustics.fit!(pm, loss;
  optimizer = BFGS(),               # BFGS quasi-Newton optimizer
  maxiters = 200,                   # minimize to a maximum of 200 iterations
  show_progress = 1)                # print progress every iteration
```
For faster training, load `Zygote` and `ADTypes` and pass `AutoZygote()` as the third argument to `fit!`.

Prediction and comparison work exactly as before:
```julia
rx = AcousticReceiverGrid2D(1000.0:5.0:4000.0, -195.0:1.0:-5.0)
x = transmission_loss(pm, tx, rx)
x_true = transmission_loss(pm1, tx, rx)

p1 = plot(rx, x_true; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Ground truth")
scatter!(p1, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

p2 = plot(rx, x; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Prediction")
scatter!(p2, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

plot(p1, p2; layout=(1,2), size=(1200,550),
     left_margin=8*Plots.mm, bottom_margin=5*Plots.mm)
```
<img src="docs/images/ex2.png" width="700">

Agreement is best near the measurements; further away, small errors in the learned wavenumbers accumulate as phase errors, so the interference pattern gradually drifts.

Unlike the ray model, the modal parameters are physically meaningful, so the trained model also gives us the inverted sound-speed profile and the per-mode horizontal wavenumbers:
```julia
julia> modes = arrivals(pm, tx, rxs[1])   # ModeArrival per mode: m, kᵣ, vₚ = ω/kᵣ
12-element Vector{ModeArrival}:
 mode 1:  kᵣ = 0.41864 + 0.0im rad/m, vₚ = 1500.86 m/s
 mode 2:  kᵣ = 0.417227 + 0.0im rad/m, vₚ = 1505.94 m/s
 mode 3:  kᵣ = 0.416555 + 0.0im rad/m, vₚ = 1508.37 m/s
 mode 4:  kᵣ = 0.414513 + 0.0im rad/m, vₚ = 1515.80 m/s
 mode 5:  kᵣ = 0.412938 + 0.0im rad/m, vₚ = 1521.58 m/s
 mode 6:  kᵣ = 0.40918 + 0.0im rad/m, vₚ = 1535.56 m/s
 mode 7:  kᵣ = 0.40554 + 0.0im rad/m, vₚ = 1549.34 m/s
 mode 8:  kᵣ = 0.40193 + 0.0im rad/m, vₚ = 1563.26 m/s
 mode 9:  kᵣ = 0.397208 + 0.0im rad/m, vₚ = 1581.84 m/s
 mode 10: kᵣ = 0.391107 + 0.0im rad/m, vₚ = 1606.51 m/s
 mode 11: kᵣ = 0.384128 + 0.0im rad/m, vₚ = 1635.70 m/s
 mode 12: kᵣ = 0.37883 + 0.0im rad/m, vₚ = 1658.58 m/s
```

For a complete example of joint field prediction and sound-speed inversion, see [`examples/`](examples/).

### Wavenumber integration models

`WavenumberIntegrationNN_2D` is a learnable fast-field program. It learns the environment (the sound-speed profile, plus the seabed sound speed, density and attenuation) and computes the field by wavenumber integration, so it captures the full field, including the near field, and also inverts for the seabed.

The dataset comes from `Kraken`, sampled at 400 random locations:
```julia
using AcousticsToolbox

env = UnderwaterEnvironment(bathymetry=200.0, soundspeed=1500.0,
                            seabed=FluidBoundary(1800.0, 1650.0))
pm1 = Kraken(env)
tx = AcousticSource(0.0, -40.0, 100.0)
rxpos = rand(StableRNG(1224), 2, 400) .* [400.0, 170.0] .+ [2000.0, -185.0]
rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
xfield = ComplexF32.(acoustic_field(pm1, tx, rxs))
```
This gives complex field samples in a 2.0 to 2.4 km range and 15 to 185 m depth, in a 200 m waveguide at 100 Hz.

The model takes the waveguide depth, source frequency and source depth. `rmax` should cover the furthest range you intend to predict at:
```julia
pm = DataDrivenPropagationModel(
  WavenumberIntegrationNN_2D(200.0, 100.0, -40.0; rmax=4000.0);
  rng=StableRNG(42))
loss = ComplexAmplitudeMSE(pm, tx, rxs, xfield)
```
The learned c(z) is squashed into (`cmin`, `cmax`), 1400–1600 m/s by default, and cannot reach either endpoint, so pass other bounds if the true sound speed may lie outside that range.

Training uses the package's own `fit!`, which picks forward-mode AD for this model, since the kernel's depth solver updates arrays in place. Start Julia with `-t auto`, as the kernel is evaluated in parallel:
```julia
DataDrivenAcoustics.fit!(pm, loss;
  optimizer = BFGS(),               # BFGS quasi-Newton optimizer
  maxiters = 50,                    # minimize to a maximum of 50 iterations
  show_progress = 5)                # print progress every 5 iterations
```
The loss typically falls slowly for the first dozen or so iterations and then drops sharply once the seabed parameters settle, so it is worth allowing the full 50 iterations.

We can now predict transmission loss over a much wider area than the measurements cover, and compare it with the ground truth:
```julia
rx = AcousticReceiverGrid2D(1000.0:5.0:4000.0, -195.0:1.0:-5.0)
x = transmission_loss(pm, tx, rx)
x_true = transmission_loss(pm1, tx, rx)

p1 = plot(rx, x_true; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Ground truth")
scatter!(p1, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

p2 = plot(rx, x; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Prediction")
scatter!(p2, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

plot(p1, p2; layout=(1,2), size=(1200,550),
     left_margin=8*Plots.mm, bottom_margin=5*Plots.mm)
```
<img src="docs/images/ex3.png" width="700">

The model is able to extrapolate well beyond the area where measurements were made. Its parameters are the environment itself, so the trained model also gives us the inverted seabed:
```julia
seabed_parameters(pm.model, pm.params)    # (c = …, ρ = …, α = …)
```
For this dataset the recovered seabed sound speed and density ratio closely match the true values (≈ 1650.7 m/s vs 1650 m/s, and ≈ 1.80 vs 1.8). The attenuation is not well constrained by data at these ranges and stays near its initial value (≈ 0.10 vs 0), since it mainly affects how the field decays over longer ranges. The inverted water sound-speed profile is available from `sound_speed_grid(pm.model, pm.params)`.

### Parabolic equation models

`ParabolicEquationNN_2D` learns the environment (the sound-speed profile, plus the seabed sound speed, density and attenuation) and computes the field by marching a Padé parabolic equation out in range. It also inverts for the seabed.

The dataset comes from `Kraken`, sampled at 400 random locations:
```julia
using AcousticsToolbox

env = UnderwaterEnvironment(bathymetry=200.0, soundspeed=1500.0,
                            seabed=FluidBoundary(1800.0, 1650.0))
pm1 = Kraken(env)
tx = AcousticSource(0.0, -40.0, 100.0)
rxpos = rand(StableRNG(1224), 2, 400) .* [400.0, 170.0] .+ [2000.0, -185.0]
rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
xfield = ComplexF32.(acoustic_field(pm1, tx, rxs))
```
This gives complex field samples in a 2.0 to 2.4 km range and 15 to 185 m depth, in a 200 m waveguide at 100 Hz.

The model takes the waveguide depth, source frequency and source depth:
```julia
pm = DataDrivenPropagationModel(
  ParabolicEquationNN_2D(200.0, 100.0, -40.0);
  rng=StableRNG(42))
loss = ComplexAmplitudeMSE(pm, tx, rxs, xfield)
```
The learned c(z) is squashed into (`cmin`, `cmax`), 1400–1600 m/s by default, and cannot reach either endpoint, so pass other bounds if the true sound speed may lie outside that range.

Training uses the package's own `fit!`:
```julia
DataDrivenAcoustics.fit!(pm, loss;
  optimizer = BFGS(),               # BFGS quasi-Newton optimizer
  maxiters = 50,                    # minimize to a maximum of 50 iterations
  show_progress = 5)                # print progress every 5 iterations
```
We can now predict transmission loss over a much wider area than the measurements cover, and compare it with the ground truth:
```julia
rx = AcousticReceiverGrid2D(1000.0:5.0:4000.0, -195.0:1.0:-5.0)
x = transmission_loss(pm, tx, rx)
x_true = transmission_loss(pm1, tx, rx)

p1 = plot(rx, x_true; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Ground truth")
scatter!(p1, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

p2 = plot(rx, x; xlims=(1000,4000), ylims=(-195,-5), clim=(50,90), title="Prediction")
scatter!(p2, rxpos[1,:], rxpos[2,:]; markersize=0.5, color=:black, label="")

plot(p1, p2; layout=(1,2), size=(1200,550),
     left_margin=8*Plots.mm, bottom_margin=5*Plots.mm)
```
<img src="docs/images/ex4.png" width="700">

For faster training, load `Zygote` and `ADTypes` and pass `AutoZygote()` as the third argument to `fit!`; the layer's built-in adjoint then gives a gradient for about the cost of three marches.

The model is able to extrapolate well beyond the area where measurements were made. Its parameters are the environment itself, so the trained model also gives us the inverted seabed:
```julia
seabed_parameters(pm.model, pm.params)    # (c = …, ρ = …, α = …)
```
For this dataset the recovered seabed sound speed is close to the true 1650 m/s (≈ 1646 m/s). The density ratio and attenuation are less well constrained by data at these ranges (≈ 1.58 vs 1.8, and ≈ 0.10 vs 0), since they mainly affect how the field decays over longer ranges. The inverted water sound-speed profile is available from `sound_speed_grid(pm.model, pm.params)`.

## Publications
### Primary papers

- K. Li and M. Chitre, “Data-aided underwater acoustic ray propagation modeling,” 2023. [(online)](https://ieeexplore.ieee.org/abstract/document/10224658)
- K. Li and M. Chitre, "Physics-aided data-driven modal ocean acoustic
  propagation modeling," in International Congress of Acoustics, 2022.

### Other useful papers

- K. Li and M. Chitre, “Ocean acoustic propagation modeling using scientific machine learning,” in OCEANS: San Diego–Porto. IEEE, 2021, pp. 1–5.
- F. B. Jensen, W. A. Kuperman, M. B. Porter, and H. Schmidt, *Computational Ocean Acoustics*, 2nd ed. New York: Springer, 2011.
