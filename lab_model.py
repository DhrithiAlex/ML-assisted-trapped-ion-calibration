import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
def number(label,default,lo,hi,step=None,integer=False):
    return dict(label=label,default=default,min=lo,max=hi,step=step,integer=integer)
def choice(label,default,choices):return dict(label=label,default=default,choices=choices)
def series(name,x,y):return dict(name=name,x=np.asarray(x,float).tolist(),y=np.asarray(y,float).tolist())
def result(metrics,xlabel,ylabel,curves,note):return dict(metrics=metrics,plot=dict(xlabel=xlabel,ylabel=ylabel,series=curves),note=note)

from ti_calib.simulation import RabiSimulator
from scipy.optimize import minimize_scalar
TITLE="Trapped-ion pulse calibration"
DESCRIPTION="A bounded numerical pulse search under drive drift, detuning and phenomenological decoherence."
PARAMS={"drift":number("Drive scale",.82,.5,1.5,.01),"detuning":number("Detuning (normalized angular frequency)",.12,0,.7,.01),"decay":number("Decay rate (normalized)",.04,0,.3,.01)}
def run(drift,detuning,decay):
    sim=RabiSimulator(detuning,decay)
    def f(a):return sim.simulate_rabi(a,drift,np.pi,n_points=2)[0]
    a=np.linspace(.1,2.0,41);p=np.array([f(x) for x in a]);i=int(np.argmax(p))
    opt=minimize_scalar(lambda x:-f(x),bounds=(a[max(0,i-1)],a[min(len(a)-1,i+1)]),method="bounded")
    best=max([(float(a[i]),float(p[i])),(float(opt.x),float(-opt.fun))],key=lambda pair:pair[1])
    return result({"Uncalibrated P1":f(1.),"Calibrated P1":best[1],"Amplitude":best[0]},"Drive amplitude","Excited-state probability",[series("Pulse scan",a,p),series("Selected", [best[0]],[best[1]])],"Numerical optimization in a two-level model; no learned controller, experimental drift estimate or measured fidelity.")
def verify():
    ideal=RabiSimulator()
    assert abs(ideal.simulate_rabi(1.,1.,np.pi)[0]-1)<1e-8
    for a in [.25,.8,1.3]:
        assert abs(RabiSimulator(.2).simulate_rabi(a,1.,np.pi)[0]-a*a/(a*a+.04)*np.sin(np.pi*np.sqrt(a*a+.04)/2)**2)<1e-8
    r=run(.82,.12,.04)["metrics"];assert r["Calibrated P1"]>=r["Uncalibrated P1"]
