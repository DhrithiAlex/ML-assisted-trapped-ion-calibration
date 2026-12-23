import numpy as np
from scipy.integrate import solve_ivp
from typing import Optional, Tuple

class RabiSimulator:
    '''Two-level rotating-frame model H=(Omega X + detuning Z)/2 (hbar=1).
    z=P0-P1. The phenomenological rate gamma sets longitudinal and transverse
    decay to gamma (equivalent to relaxation gamma and pure dephasing gamma/2).
    All times/rates must use mutually consistent units.
    '''
    def __init__(self, detuning: float=0., decoherence_rate: float=0.):
        if not np.isfinite(detuning) or not np.isfinite(decoherence_rate) or decoherence_rate<0:
            raise ValueError("finite detuning and nonnegative decay required")
        self.detuning=detuning
        self.decoherence_rate=decoherence_rate

    def simulate_rabi(self, amplitude: float, drift_factor: float=1.,
                      duration: float=np.pi, t_final: Optional[float]=None,
                      n_points: int=200) -> Tuple[float,np.ndarray,np.ndarray]:
        if t_final is None: t_final=duration
        if not all(np.isfinite([amplitude,drift_factor,duration,t_final])) or duration<0 or t_final<duration or drift_factor<=0 or n_points<2:
            raise ValueError("invalid pulse or time interval")
        omega=amplitude*drift_factor
        gamma=self.decoherence_rate
        def evolve(t0,t1,v,drive,grid):
            def rhs(_,r):
                x,y,z=r
                return [-self.detuning*y-gamma*x,self.detuning*x-drive*z-gamma*y,drive*y-gamma*(z-1)]
            if t0==t1:return np.repeat(np.asarray(v)[:,None],len(grid),axis=1)
            sol=solve_ivp(rhs,[t0,t1],v,t_eval=grid,rtol=1e-10,atol=1e-12)
            if not sol.success:raise RuntimeError(sol.message)
            return sol.y
        t=np.linspace(0,t_final,n_points)
        before=t<=duration
        grid=np.unique(np.r_[t[before],duration])
        v=evolve(0,duration,[0.,0.,1.],omega,grid)
        z=np.empty(len(t));z[before]=v[2,:len(t[before])]
        if np.any(~before):
            z[~before]=evolve(duration,t_final,v[:,-1],0.,t[~before])[2]
        p=(1-z)/2
        if p.min() < -1e-8 or p.max()>1+1e-8:raise ArithmeticError("unphysical probability")
        p=np.clip(p,0,1)
        return float(p[-1]),t,p

class TrappedIonRabiSimulator(RabiSimulator):
    '''Compatibility adapter for the optional RL examples; returns named results.'''
    def __init__(self, levels=2, detuning=0., decoherence_rate=0., rabi_freq_max=1.):
        if levels!=2 or not np.isfinite(rabi_freq_max) or rabi_freq_max<=0:
            raise ValueError("Only a two-level model with positive rabi_freq_max is supported")
        super().__init__(detuning,decoherence_rate)
        self.rabi_freq_max=rabi_freq_max
    def simulate_rabi(self, amplitude, drift_factor=1., duration=np.pi, t_final=None,n_points=200):
        final,t,p=super().simulate_rabi(amplitude*self.rabi_freq_max,drift_factor,duration,t_final,n_points)
        return dict(final_p1=final,time=t,p1_trajectory=p,amplitude=amplitude,drift_factor=drift_factor,
                    effective_rabi_freq=amplitude*drift_factor*self.rabi_freq_max)
