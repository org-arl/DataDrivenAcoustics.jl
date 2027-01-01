using DataDrivenAcoustics
using UnderwaterAcoustics
using StableRNGs
using Test

###Ray Models

# prepare dataset
rng = StableRNG(27)
env = UnderwaterEnvironment(seabed=Rock, bathymetry=200.0)
pm = PekerisRayTracer(env; max_bounces=3)
tx = AcousticSource(0, -11, 250)
rxpos = rand(rng, 2, 1000) .* [200.0, 40.0] .+ [5500.0, -110.0]
rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
xloss = Float32.(transmission_loss(pm, tx, rxs))

# train data-driven model
pm = DataDrivenPropagationModel(RayBasisNN_2D(60); rng=StableRNG(42))
rxs = [AcousticReceiver(x, z) for (x, z) ∈ zip(rxpos[1,:], rxpos[2,:])]
loss = TransmissionLossMSE(pm, AcousticSource(nothing, 250), rxs, xloss)
DataDrivenAcoustics.fit!(pm, loss; optimizer=Adam(5e-6), minloss=100, maxiters=5000)
DataDrivenAcoustics.fit!(pm, loss; optimizer=BFGS(), maxiters=200)
@test loss(pm.params, nothing) < 20

# a single ray traveling along +x has a phase of -kx
pm = DataDrivenPropagationModel(RayBasisNN_2D(1); soundspeed=1500.0)
params = copy(pm.params)
params.A .= 1
params.ϕ .= 0
params.θ .= 0
x = acoustic_field(pm(params), AcousticSource(nothing, 250), AcousticReceiver(10.0, -5.0))
@test x ≈ cis(-2π * 250 / 1500 * 10) atol=1e-3

###Modal Models

@testset "Modal Models" begin

  # prepare dataset from a known Pekeris environment
  rng = StableRNG(1224)
  D, freq = 25.0, 500.0
  env = UnderwaterEnvironment(bathymetry=D, soundspeed=1500.0,
                              seabed=FluidBoundary(1800.0, 1650.0))
  pm1 = PekerisModeSolver(env; nmodes=6)
  tx = AcousticSource(0.0, -5.0, freq)
  rxpos = rand(rng, 2, 200) .* [50.0, 22.0] .+ [650.0, -23.0]
  rxs = [AcousticReceiver(rxpos[1,i], rxpos[2,i]) for i ∈ 1:size(rxpos,2)]
  xfield = ComplexF32.(acoustic_field(pm1, tx, rxs))

  # model construction and parameter initialisation
  model = ModalBasisNN_2D(D, freq; nmodes=6, nhidden=12, rref=675.0)
  pm0 = DataDrivenPropagationModel(model; rng)
  ps, st = pm0.params, NamedTuple()
  @test length(model.ζ) == 201
  @test length(ps.A_re) == 6 && length(ps.ssp.W1) == 12

  # learned sound speed and wavenumbers respect their physical bounds
  ssp = sound_speed_grid(model, ps)
  c = [ssp(z) for z ∈ range(0, -model.D; length=201)]
  kr = [m.kᵣ for m in arrivals(pm0, tx, rxs[1])]
  @test all(model.cmin .< c .< model.cmax)
  @test length(kr) == 6
  @test all(model.klo .< kr .< model.khi)
  @test issorted(kr; rev=true)

  # the layer takes a 3-row [x; z; k] input, with z <= 0 below the surface
  krow = model.ω / model.cref
  X = Float32.(vcat(rxpos[1,:]', rxpos[2,:]',
                    fill(krow, 1, size(rxpos, 2))))

  # forward pass returns finite real/imaginary pressure
  yfield, _ = model(X, ps, st)
  @test size(yfield) == (2, size(X, 2))
  @test all(isfinite, yfield)

  # the input contract is enforced rather than silently accepted
  @test_throws ErrorException model(X[1:2, :], ps, st)            # missing k row
  @test_throws ErrorException model(vcat(X[1:1,:], abs.(X[2:2,:]), X[3:3,:]), ps, st)  # z > 0
  @test_throws ErrorException model(vcat(X[1:2,:], 0.6f0 .* X[3:3,:]), ps, st)         # wrong frequency

  # the model trains through the package's own fit!, starting from a seabed and
  # sound speed close to the environment
  model_fit = ModalBasisNN_2D(D, freq; nmodes=6, nhidden=12, rref=675.0, cinit=1500.0,
                              seabed=FluidBoundary(1800.0, 1650.0))
  pm = DataDrivenPropagationModel(model_fit; rng=StableRNG(42))
  loss = ComplexAmplitudeMSE(pm, tx, rxs, xfield; sparsity=1f-6)
  initial_loss = loss(pm.params, nothing)
  DataDrivenAcoustics.fit!(pm, loss; optimizer=Adam(1f-3), maxiters=2000)
  DataDrivenAcoustics.fit!(pm, loss; optimizer=BFGS(), maxiters=100)
  final_loss = loss(pm.params, nothing)
  @test final_loss < initial_loss / 50

  # the model also trains on transmission loss
  xloss = Float32.(transmission_loss(pm1, tx, rxs))
  pm_tl = DataDrivenPropagationModel(model_fit; rng=StableRNG(42))
  loss_tl = TransmissionLossMSE(pm_tl, tx, rxs, xloss; sparsity=1f-6)
  initial_loss_tl = loss_tl(pm_tl.params, nothing)
  DataDrivenAcoustics.fit!(pm_tl, loss_tl; optimizer=Adam(1f-3), maxiters=500)
  @test loss_tl(pm_tl.params, nothing) < initial_loss_tl / 5

  # amplitudes come through the standard API, and are non-negative and finite
  amp = abs.(acoustic_field(pm, tx, rxs))
  @test length(amp) == length(rxs)
  @test all(isfinite, amp)
  
  # querying a trained model at the wrong frequency is a loud error
  rx = AcousticReceiver(675.0, -12.0)
  @test_throws ErrorException acoustic_field(pm, AcousticSource(0.0, -5.0, 300.0), rx)

  # a reference sound speed that differs between the model and the layer is an error
  pm_c = DataDrivenPropagationModel(model; soundspeed=1500.0)
  @test_throws ErrorException acoustic_field(pm_c, tx, rx)

  # the sound speed profile stays physical after training
  ssp_trained = sound_speed_grid(pm.model, pm.params)
  c_trained = [ssp_trained(z) for z ∈ range(0, -model.D; length=201)]
  @test all(model.cmin .< c_trained .< model.cmax)
  @test maximum(c_trained) - minimum(c_trained) < 100f0

  # the field follows the exp(+iωt) convention, so a single mode's phase falls as -kᵣr
  m1 = ModalBasisNN_2D(D, freq; nmodes=1, nhidden=4, rref=675.0)
  pm_1 = DataDrivenPropagationModel(m1; rng=StableRNG(1))
  kr1 = arrivals(pm_1, tx, rxs[1])[1].kᵣ
  p_a = acoustic_field(pm_1, tx, AcousticReceiver(675.0, -12.0))
  p_b = acoustic_field(pm_1, tx, AcousticReceiver(676.0, -12.0))
  @test angle(p_b / p_a) ≈ -kr1 atol=1e-3

end