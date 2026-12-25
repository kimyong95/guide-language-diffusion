import os
import re

# Let Python resolve tasks.* imports while keeping tasks.py as the entry point.
__path__ = [os.path.join(os.path.dirname(__file__), "tasks")]

from tasks.common import load_module, subprocess_run
from tasks.aerodynamic import Aerodynamic, OpenFOAM, FluidX3D
from tasks.scs import (
    ScsTask,
    CirclePacking,
    KissingNumber,
    SumDifferenceSets,
    FirstAutocorrelationInequality,
    SecondAutocorrelationInequality,
    ErdosMinimumOverlap,
    UncertaintyInequality,
    HeilbronnTriangles,
    MaxMinDistanceRatio,
)
from tasks.story import Story
from tasks.docking import Docking, Docking3PBL, Docking2RGP, Docking3EML
from tasks.crystal_structure_prediction import CrystalStructurePrediction, CspKZnF3, CspBi2F8, CspAg6O2
from tasks.analogue_circuit import AnalogueCircuit, AnalogueCircuit54, AnalogueCircuit58, AnalogueCircuit62
from tasks.symbolic_regression import (
    SymbolicRegression,
    NonlinearOscillator1,
    NonlinearOscillator2,
    BacterialGrowth,
    StressStrain,
)


TASKS_CLS = {
    "openfoam": OpenFOAM,
    "fluidx3d": FluidX3D,
    "circle-packing": CirclePacking,
    "kissing-number": KissingNumber,
    "sum-difference-sets": SumDifferenceSets,
    "first-autocorrelation-inequality": FirstAutocorrelationInequality,
    "second-autocorrelation-inequality": SecondAutocorrelationInequality,
    "erdos-minimum-overlap": ErdosMinimumOverlap,
    "uncertainty-inequality": UncertaintyInequality,
    "heilbronn-triangles": HeilbronnTriangles,
    "max-min-distance-ratio": MaxMinDistanceRatio,
    "story": Story,
    "docking-3pbl": Docking3PBL,
    "docking-2rgp": Docking2RGP,
    "docking-3eml": Docking3EML,
    "csp-kznf3": CspKZnF3,
    "csp-bi2f8": CspBi2F8,
    "csp-ag6o2": CspAg6O2,
    "analogue-circuit-54": AnalogueCircuit54,
    "analogue-circuit-58": AnalogueCircuit58,
    "analogue-circuit-62": AnalogueCircuit62,
    "nonlinear-oscillator-1": NonlinearOscillator1,
    "nonlinear-oscillator-2": NonlinearOscillator2,
    "bacterial-growth": BacterialGrowth,
    "stress-strain": StressStrain,
}

def get_reward_fn(task_name: str, concurrency: int):
    """
    Args:
        task_name: str, a TASKS_CLS name, e.g. "circle-packing", optionally followed by the class's arguments after
            concurrency in brackets, comma-separated and passed positionally as str
        concurrency: int, the task's evaluations at once
    """
    name, *args = re.findall(r"[\w-]+", task_name)
    return TASKS_CLS[name](concurrency, *args)
