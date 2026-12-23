# Pulse calibration: rotating-frame model
With z=P0−P1 and Ω=A·d, H/ℏ=(ΩX+ΔZ)/2. The existing Bloch solver uses ẋ=−Δy−γx, ẏ=Δx−Ωz−γy, ż=Ωy−γ(z−1). At γ=0, P1(t)=Ω²/(Ω²+Δ²) sin²(t√(Ω²+Δ²)/2). The test compares this analytic solution with the ODE at independent settings.

The lab fixes t=π in normalized units, scans 41 amplitudes in [0.1,2], then locally refines the best grid point. This is a bounded numerical search, not a proof of global optimality or demonstrated reinforcement learning. A numerical drift scale is provided to the model, not inferred from hardware. Real calibration requires measured populations, uncertainty, pulse constraints and a validated noise model.

Reference: M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, Ch. 2 and 8 (Cambridge, 2010).
