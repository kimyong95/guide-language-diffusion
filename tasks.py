import ast
import asyncio
import atexit
import concurrent.futures
import csv
import dataclasses
import glob
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import multiprocessing
import os
import queue
import random
import re
import select
import shutil
import subprocess
import sys
import tempfile
import textwrap
import uuid
import numpy as np
import pandas as pd
import shapely
import torch
import trimesh
from baselines.problems.problem_utils import PROBLEMS_DIR, ProblemConfig
from llmsr import code_manipulation, config as llmsr_config, evaluator as llmsr_evaluator, sampler as llmsr_sampler
from pymatgen.core import Composition, Structure
from transformers import AutoModelForSequenceClassification, AutoTokenizer


async def subprocess_run(args, input=None, **kwargs):
    """subprocess.run(args, input=input, check=True, **kwargs) on asyncio, killing the process if cancelled.

    Returns:
        bytes, the process's stdout if kwargs pipe it, else None

    Raises:
        subprocess.CalledProcessError: the process exits non-zero
    """
    process = await asyncio.create_subprocess_exec(*args, **kwargs)
    try:
        stdout, _ = await process.communicate(input)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args)
    return stdout


def load_module(path: str, without_relative_imports: bool = False):
    """Executes the Python file at path as a new module, outside sys.modules.

    Args:
        path: str
        without_relative_imports: bool, whether to leave out the file's module-level relative imports, so that it runs
          outside its package

    Returns:
        types.ModuleType
    """
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    with open(path) as file:
        tree = ast.parse(file.read(), path)
    if without_relative_imports:
        tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.level)]
    exec(compile(tree, path, "exec"), module.__dict__)
    return module


class Aerodynamic:
    """Drag coefficient of a car built by a response's bpy script, simulated by a subclass's evaluate_one_async.

    build_car runs the script in headless Blender and exports the scene to STL, BLENDER_SCRIPT as execute-blender.py
    does before rendering. The car is in metres, its length along x and its front facing -x. [ours] It is moved down
    onto the ground and sideways to be symmetric about y = 0, and its wheels do not rotate, being part of the car's one
    surface. The reward is -C_d over the car's frontal reference area.
    """

    PROMPT_TEMPLATE = inspect.cleandoc("""
        Design a car with the lowest possible drag coefficient, evaluated with {simulation}.

        Write a Blender Python script using bpy to build the car, including its wheels, in metres.
        Place its length along x, its front facing -x, and its front axle at x = 0.
        The scene is exported to STL, centered along y and placed on the ground before simulation.
        The metric is the drag coefficient C_d; lower is better.

        Write the script within a ```python block.
    """)
    SIMULATION = None  # Named in PROMPT_TEMPLATE, e.g. "OpenFOAM".
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got a drag coefficient C_d of {metric}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        ```python
        {code}
        ```

        Please now provide your new, better solution.
    """)
    CODE_BLOCK = re.compile(r"```(?:python)?\n?(.*?)```", re.DOTALL)

    BLENDER_SCRIPT = inspect.cleandoc("""
        import runpy
        import bpy
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        runpy.run_path("car.py", run_name="__main__")
        bpy.ops.wm.stl_export(filepath="car.stl")
    """)

    def __init__(self, concurrency: int):
        """
        Args:
            concurrency: int, cars simulated at once
        """
        self.concurrency = concurrency

    def prompt(self) -> str:
        """Returns the instruction for the first generation."""
        return self.PROMPT_TEMPLATE.format(simulation=self.SIMULATION)

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Returns the instruction with previous solutions and their drag coefficients.

        Args:
            responses: Responses containing scripts, in example order.
            rewards: Corresponding finite rewards, each equal to -C_d.

        Returns:
            One prompt requesting an improved solution.
        """
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, code=self.extract_code(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def prompt_with_response(self, response: str) -> str:
        """Returns the instruction with one previous solution, without its drag coefficient.

        Args:
            response: Response containing a script.

        Returns:
            One prompt requesting an improved solution.
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.prompt(), code=self.extract_code(response))

    def extract_code(self, response: str) -> str | None:
        """Returns the last code block stripped of its python tag, dedented, or None without code."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Ctrl+C cancels every evaluate_one_async, each cleaning up its processes and temporary directory, then raises
        KeyboardInterrupt.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -C_d, higher is better; -inf where it failed.
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def build_car(self, script: str, home: str) -> tuple[trimesh.Trimesh, float]:
        """Builds the script's car in headless Blender, then moves it onto the ground and symmetric about y = 0.

        Args:
            script: str, a bpy script building the car in metres
            home: str, a directory for the script and its exported car.stl

        Returns:
            The car's mesh in metres and its frontal reference area in m², the area of its projection on the y-z plane.

        Raises:
            subprocess.CalledProcessError: Blender fails
        """
        with open(f"{home}/car.py", "w") as f:
            f.write(script)
        await subprocess_run("blender -b --factory-startup --python-exit-code 1 --python-expr".split() + [self.BLENDER_SCRIPT], cwd=home, stdout=subprocess.DEVNULL)
        mesh = trimesh.load_mesh(f"{home}/car.stl")
        mesh.apply_translation([0, -mesh.bounds[:, 1].mean(), -mesh.bounds[0, 2]])  # [ours]
        Aref = shapely.union_all(shapely.polygons(mesh.triangles[mesh.area_faces * np.abs(mesh.face_normals[:, 0]) > 1e-12][:, :, 1:])).area
        return mesh, Aref

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Builds the response's car with build_car and simulates it.

        Args:
            response: str, its last python code block a bpy script building the car in metres
            semaphore: asyncio.Semaphore, held from building the car to the end of its simulation

        Returns:
            -C_d; -inf without code, for a nonfinite C_d or when any step raises.
        """
        raise NotImplementedError


class OpenFOAM(Aerodynamic):
    """Drag coefficient of a car, simulated with OpenFOAM v14 (Foundation) following its official drivaerFastback case.

    evaluate_one_async runs IMAGE, microfluidica's docker image of the Foundation's own packages, on a copy of the
    image's tutorials/incompressibleFluid/drivaerFastback. OPENFOAM_COMMAND changes only the entries tagged by their
    source: [DrivAerNet++] following Elrefaie et al. (NeurIPS 2024), [ours] otherwise. Everything else is the official
    case run by its own Allrun, MESH_SIZE being one of its mesh sizes: the domain, snappyHexMesh refinement, k-ω SST
    model, numerics, moving ground, 16 m/s inlet and 1000 iterations.

    The car keeps its scale and x position, so the prompt's frame is the official one: front axle at x = 0.
    """

    SIMULATION = "OpenFOAM"
    IMAGE = "microfluidica/openfoam:14"
    AVERAGE_LAST = 100
    N_CPUS = 6
    MESH_SIZE = "S"  # S, M, L, XL
    OPENFOAM_COMMAND = inspect.cleandoc("""
        set -e
        {
            cp -r $FOAM_TUTORIALS/incompressibleFluid/drivaerFastback case && cd case
            rm constant/geometry/*.obj.gz && mv ../car.obj constant/geometry/body.obj
            foamDictionary system/snappyHexMeshDict.orig -entry geometry/frontWheels -remove
            foamDictionary system/snappyHexMeshDict.orig -entry geometry/rearWheels -remove
            foamDictionary system/snappyHexMeshDict.orig -entry "castellatedMeshControls/refinementSurfaces/.*Wheels" -remove
            foamDictionary system/forceCoeffsIncompressible -entry Aref -set $AREF
            ./Allrun -cores $N_CPUS -mesh $MESH_SIZE
        } >&2
        cat postProcessing/forceCoeffsIncompressible/0/forceCoeffs.dat
    """)

    def __init__(self, concurrency: int):
        """
        Args:
            concurrency: int, cars simulated at once, each in its own container of N_CPUS
        """
        super().__init__(concurrency)

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Builds the response's car in Blender, simulates it in a docker container and reads its drag coefficient.

        Every file lives in one temporary directory, removed with the container on any exception or cancellation.

        Args:
            response: str, its last python code block a bpy script building the car in metres
            semaphore: asyncio.Semaphore, held from building the car to the end of its simulation

        Returns:
            Negated C_d averaged over the last AVERAGE_LAST iterations, using the car's frontal reference area;
            -inf without code, for a nonfinite metric or when any step raises, with exceptions printed to stderr.
        """
        script = self.extract_code(response)
        if not script:
            return -math.inf
        name = f"openfoam-{uuid.uuid4().hex}"
        async with semaphore:
            with tempfile.TemporaryDirectory() as home:
                try:
                    mesh, Aref = await self.build_car(script, home)
                    mesh.export(f"{home}/car.obj", include_normals=False, include_texture=False)
                    lines = (await subprocess_run(
                        f"docker run --rm --name {name} --cpus {self.N_CPUS} --user {os.getuid()}:{os.getgid()} -v {home}:/home/openfoam -e AREF={Aref} -e N_CPUS={self.N_CPUS} -e MESH_SIZE={self.MESH_SIZE} {self.IMAGE} bash -c".split() + [self.OPENFOAM_COMMAND],
                        stdout=subprocess.PIPE,
                    )).decode().splitlines()
                    header = [line for line in lines if line.startswith("#")][-1].lstrip("#").split()
                    Cd = float(np.loadtxt(lines, comments="#")[-self.AVERAGE_LAST:, header.index("Cd")].mean())
                except Exception as exception:
                    print(f"OpenFOAM.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                    return -math.inf
                finally:
                    subprocess.run(f"docker rm -f {name}".split(), capture_output=True)
        return -Cd if math.isfinite(Cd) else -math.inf


class FluidX3D(Aerodynamic):
    """Drag coefficient of a car, simulated on a GPU with FluidX3D v3.9's lattice Boltzmann method following its Ahmed
    body setup.

    SETUP is the Ahmed body's main_setup with its extensions, DEFINES: FP16C,
    D3Q19, SRT with Smagorinsky-Lilly LES, a box of BOX_SCALE car lengths by BOX_SCALE car widths by (BOX_SCALE - 1) / 2
    car widths above the car's height, sized to MEMORY megabytes, the car's front half of (BOX_SCALE / 2 car lengths
    less one car width) from the inlet, one cell above a stationary no-slip floor, equilibrium boundaries of LBM_U on
    the other faces, the whole fluid starting at LBM_U, air of SI_NU and SI_RHO, and the drag from object_force over
    ½ SI_RHO SI_U² Aref. [ours] The flow is along x, the car's length, instead of y; the inlet speed SI_U is
    OpenFOAM's 16 m/s; each of the car's parts is voxelized on its own, as the setup of the Mercedes F1 car does, so
    overlapping parts are solid; the run lasts FLOW_PASSES passes of the flow through the box, and the drag is averaged
    every FORCE_INTERVAL steps over the last pass; the reference area is build_car's.

    FluidX3D is built once per SETUP and DEFINES into FLUIDX3D_DIR/build, linked to FluidX3D's bundled OpenCL loader.
    Each car is simulated in its own process on the GPU FluidX3D picks, the fastest visible one, without the caller's
    LD_LIBRARY_PATH and with NVIDIA's compute cache disabled.
    """

    SIMULATION = "a lattice Boltzmann CFD simulation"
    FLUIDX3D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages/FluidX3D")
    DEFINES = {
        r"^#define FP16S\b": "//#define FP16S",
        r"^//#define FP16C\b": "#define FP16C",
        r"^#define BENCHMARK\b": "//#define BENCHMARK",
        r"^//#define FORCE_FIELD\b": "#define FORCE_FIELD",
        r"^//#define EQUILIBRIUM_BOUNDARIES\b": "#define EQUILIBRIUM_BOUNDARIES",
        r"^//#define SUBGRID\b": "#define SUBGRID",
    }
    SETUP = inspect.cleandoc("""
        #include "setup.hpp"

        void main_setup() { // car in a wind tunnel, following the Ahmed body setup; parameters from FX3D_* environment variables
            const uint memory = (uint)atoi(getenv("FX3D_MEMORY"));
            const float lbm_u = (float)atof(getenv("FX3D_LBM_U"));
            const float box_scale = (float)atof(getenv("FX3D_BOX_SCALE"));
            const float si_u = (float)atof(getenv("FX3D_SI_U"));
            const float si_nu = (float)atof(getenv("FX3D_SI_NU")), si_rho = (float)atof(getenv("FX3D_SI_RHO"));
            const float si_length = (float)atof(getenv("FX3D_LENGTH")), si_width = (float)atof(getenv("FX3D_WIDTH")), si_height = (float)atof(getenv("FX3D_HEIGHT"));
            const float si_A = (float)atof(getenv("FX3D_AREA"));
            const float flow_passes = (float)atof(getenv("FX3D_FLOW_PASSES"));
            const uint force_interval = (uint)atoi(getenv("FX3D_FORCE_INTERVAL"));
            const uint parts = (uint)atoi(getenv("FX3D_PARTS"));
            const uint3 lbm_N = resolution(float3(box_scale*si_length, box_scale*si_width, 0.5f*(box_scale-1.0f)*si_width+si_height), memory);
            units.set_m_kg_s((float)lbm_N.x, lbm_u, 1.0f, box_scale*si_length, si_u, si_rho);
            const float lbm_nu = units.nu(si_nu);
            const ulong lbm_T = units.t(flow_passes*box_scale*si_length/si_u);
            const ulong lbm_T_average = units.t(box_scale*si_length/si_u);
            print_info("Re = "+to_string(to_uint(units.si_Re(si_width, si_u, si_nu))));
            LBM lbm(lbm_N, lbm_nu);
            const float3 offset = float3(units.x(0.5f*(0.5f*box_scale*si_length-si_width)), 0.5f*(float)lbm_N.y, 1.0f);
            for(uint i=0u; i<parts; i++) {
                Mesh* mesh = read_stl("car"+to_string(i)+".stl", units.x(1.0f), float3x3(1.0f), offset);
                lbm.voxelize_mesh_on_device(mesh, TYPE_S|TYPE_X);
            }
            const uint Nx=lbm.get_Nx(), Ny=lbm.get_Ny(), Nz=lbm.get_Nz(); parallel_for(lbm.get_N(), [&](ulong n) { uint x=0u, y=0u, z=0u; lbm.coordinates(n, x, y, z);
                if(z==0u) lbm.flags[n] = TYPE_S;
                if(lbm.flags[n]!=TYPE_S) lbm.u.x[n] = lbm_u;
                if(x==0u||x==Nx-1u||y==0u||y==Ny-1u||z==Nz-1u) lbm.flags[n] = TYPE_E;
            });
            lbm.run(0u, lbm_T);
            double force = 0.0;
            ulong samples = 0ull;
            while(lbm.get_t()<lbm_T) {
                lbm.run(force_interval, lbm_T);
                if(lbm.get_t()+lbm_T_average>lbm_T) {
                    force += (double)lbm.object_force(TYPE_S|TYPE_X).x;
                    samples++;
                }
            }
            const float Cd = units.si_F((float)(force/(double)samples))/(0.5f*si_rho*sq(si_u)*si_A);
            print_info("C_d = "+to_string(Cd, 6u));
        }
    """)
    MEMORY = 2000
    LBM_U = 0.05
    BOX_SCALE = 6.0
    SI_U = 16.0
    SI_NU = 1.48e-5
    SI_RHO = 1.225
    FLOW_PASSES = 2.0
    FORCE_INTERVAL = 10

    def __init__(self, concurrency: int):
        """Builds FluidX3D with SETUP and DEFINES unless already built.

        Args:
            concurrency: int, cars simulated at once, all on the GPU FluidX3D picks

        Raises:
            subprocess.CalledProcessError: g++ fails
        """
        super().__init__(concurrency)
        self.binary = self.build()

    @classmethod
    def build(cls) -> str:
        """Compiles FluidX3D's sources with SETUP as setup.cpp and DEFINES applied to defines.hpp, unless already built.

        The build happens in a temporary directory moved into place at the end, so concurrent builds do not collide.

        Returns:
            str, the binary's path, FLUIDX3D_DIR/build/{hash of SETUP and DEFINES}/FluidX3D

        Raises:
            subprocess.CalledProcessError: g++ fails
        """
        build_dir = os.path.join(cls.FLUIDX3D_DIR, "build", hashlib.sha256((cls.SETUP + repr(cls.DEFINES)).encode()).hexdigest()[:16])
        if os.path.exists(f"{build_dir}/FluidX3D"):
            return f"{build_dir}/FluidX3D"
        os.makedirs(os.path.dirname(build_dir), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(build_dir)) as work:
            shutil.copytree(f"{cls.FLUIDX3D_DIR}/src", f"{work}/src")
            with open(f"{work}/src/setup.cpp", "w") as f:
                f.write(cls.SETUP)
            with open(f"{work}/src/defines.hpp") as f:
                defines = f.read()
            for pattern, replacement in cls.DEFINES.items():
                defines, count = re.subn(pattern, replacement, defines, flags=re.MULTILINE)
                assert count == 1, f"defines.hpp has {count} matches of {pattern!r}"
            with open(f"{work}/src/defines.hpp", "w") as f:
                f.write(defines)
            os.makedirs(f"{work}/build")
            shutil.copy(f"{work}/src/OpenCL/lib/libOpenCL.so", f"{work}/build/libOpenCL.so.1")
            subprocess.run(
                ["g++", *sorted(glob.glob(f"{work}/src/*.cpp")), "-o", f"{work}/build/FluidX3D", "-std=c++17", "-pthread", "-O", "-Wno-comment",
                 f"-I{work}/src/OpenCL/include", f"-L{work}/src/OpenCL/lib", "-lOpenCL", "-Wl,-rpath,$ORIGIN"],
                check=True,
            )
            try:
                os.rename(f"{work}/build", build_dir)
            except OSError:  # Another process built it first.
                pass
        return f"{build_dir}/FluidX3D"

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Builds the response's car in Blender, simulates it with FluidX3D in a new process and returns its -C_d.

        The temporary directory is removed, and the process killed, on any exception or cancellation.

        Args:
            response: str, its last python code block a bpy script building the car in metres
            semaphore: asyncio.Semaphore, held from building the car to the end of its simulation

        Returns:
            -C_d; -inf without code, for a nonfinite C_d or when any step raises, with exceptions printed to stderr.
        """
        script = self.extract_code(response)
        if not script:
            return -math.inf
        async with semaphore:
            with tempfile.TemporaryDirectory() as home:
                try:
                    mesh, Aref = await self.build_car(script, home)
                    mesh.apply_translation([-mesh.bounds[0, 0], 0, 0])
                    parts = mesh.split(only_watertight=False)
                    for i, part in enumerate(parts):
                        part.export(f"{home}/car{i}.stl")
                    length, width, height = mesh.extents
                    env = {
                        "FX3D_MEMORY": self.MEMORY, "FX3D_LBM_U": self.LBM_U, "FX3D_BOX_SCALE": self.BOX_SCALE, "FX3D_SI_U": self.SI_U,
                        "FX3D_SI_NU": self.SI_NU, "FX3D_SI_RHO": self.SI_RHO, "FX3D_LENGTH": length, "FX3D_WIDTH": width,
                        "FX3D_HEIGHT": height, "FX3D_AREA": Aref, "FX3D_FLOW_PASSES": self.FLOW_PASSES,
                        "FX3D_FORCE_INTERVAL": self.FORCE_INTERVAL, "FX3D_PARTS": len(parts),
                    }
                    # pixi's cuda-compat libraries make NVIDIA's OpenCL compiler emit PTX the driver rejects, and
                    # NVIDIA's compute cache would replay such kernels.
                    env = {**{k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}, "CUDA_CACHE_DISABLE": "1", **{k: str(v) for k, v in env.items()}}
                    stdout = await subprocess_run([self.binary], cwd=home, env=env, stdout=subprocess.PIPE)
                    Cd = float(re.findall(r"C_d = (\S+)", stdout.decode(errors="replace"))[-1])
                except Exception as exception:
                    print(f"FluidX3D.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                    return -math.inf
        return -Cd if math.isfinite(Cd) else -math.inf


class ScsTask:
    """A problem of Gideoni et al. (2026)'s baselines, PROBLEM_NAME, which a subclass sets.

    The prompts are the paper's own: the problem's minimal domain-knowledge instruction, its time limit
    MAX_EXECUTION_TIME as in the paper's Table 1, alone for IID random sampling and the first generation of sequential
    conditioned sampling (SCS), followed by solutions from previous attempts for SCS's later generations. There is no
    seed program.

    A response's code is its longest code block. The problem's evaluator runs the code's function in a fresh subprocess
    killed after MAX_EXECUTION_TIME, concurrency at a time, and validates what it returns. The metric is the
    problem's config's conf_metric_name; the reward is reward_sign * metric, so a higher reward is better whether the
    problem maximises or minimises its metric.

    Attributes:
        concurrency: int, codes evaluated at once
        problem: BaseProblem, its max_execution_time MAX_EXECUTION_TIME
        evaluator: BaseEvaluator
        instruction: str, the problem's instruction
        reward_sign: int, -1 when the config's lower_is_better, else 1
    """

    PROBLEM_NAME = None  # The problem's directory under PROBLEMS_DIR, e.g. "short/geometry/pack_circ26".
    MAX_EXECUTION_TIME = 60.0
    CODE_BLOCK = re.compile(r"```(?:python)?\n?(.*?)```", re.DOTALL)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got a {metric_name} of {metric}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        ```python
        {code}
        ```

        Please now provide your new, better solution.
    """)

    def __init__(self, concurrency: int):
        """
        Args:
            concurrency: int, codes evaluated at once
        """
        self.concurrency = concurrency
        config = ProblemConfig(PROBLEMS_DIR / self.PROBLEM_NAME / "config.json")
        module_name = f"baselines.problems.{self.PROBLEM_NAME.replace('/', '.')}"
        self.problem = getattr(importlib.import_module(f"{module_name}.problem"), config["problem_class"])(config)
        self.evaluator = getattr(importlib.import_module(f"{module_name}.evaluator"), config["evaluator_class"])(config)
        self.problem.params["max_execution_time"] = self.MAX_EXECUTION_TIME
        self.instruction = self.problem.generate_instruction()
        self.reward_sign = -1 if config.get("lower_is_better", True) else 1

    def prompt(self) -> str:
        """The instruction alone, the prompt of IID random sampling and of SCS's first generation."""
        return self.instruction

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's code as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its metric, reward_sign * reward, numbered from 1 in the given order, as the paper's
        ProblemWithArchive.generate_instruction writes them for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding code
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        metric_name = self.problem.config["metric_name"]
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric_name=metric_name, metric=self.reward_sign * reward, code=self.extract_code(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.instruction, item="\n\n\n".join(in_contexts))  # The paper leaves two blank lines between solutions.

    def prompt_with_response(self, response: str) -> str:
        """One response's code as a reference of REFERENCE_PROMPT_TEMPLATE, without its reward.

        Args:
            response: str, holding code

        Returns:
            str
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.instruction, code=self.extract_code(response))

    def extract_code(self, response: str) -> str | None:
        """The response's last code block, its python tag dropped, dedented, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def evaluate_one(self, code: str | None) -> float:
        """reward_sign * the metric of what the code's function returns; -inf without code, when the evaluator rejects
        it or when the metric is not finite."""
        if not code:
            return -math.inf
        result = self.evaluator.evaluate_algorithm(code, self.problem)
        reward = self.reward_sign * result.metrics[self.problem.config["conf_metric_name"]]
        return reward if result.success and math.isfinite(reward) else -math.inf

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses' codes with evaluate_one, concurrency at a time.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's reward, higher is better; -inf without code or when it fails
        """
        with concurrent.futures.ThreadPoolExecutor(self.concurrency) as executor:
            return list(executor.map(self.evaluate_one, map(self.extract_code, responses)))


class CirclePacking(ScsTask):
    """26 circles packed in the unit square for the largest sum of radii, validated up to np.isclose."""

    PROBLEM_NAME = "short/geometry/pack_circ26"


class KissingNumber(ScsTask):
    """The most points C in 11 dimensions, 0 ∉ C, whose smallest pairwise distance is at least their largest norm,
    a lower bound of the kissing number."""

    PROBLEM_NAME = "short/geometry/kissing_11d"


class SumDifferenceSets(ScsTask):
    """A set U of integers for the largest lower bound K = 1 + log(|U-U| / |U+U|) / log(2 max(U) + 1) of the sums and
    differences of sets constant C."""

    PROBLEM_NAME = "short/combinatorics/sumdiff_sets"


class FirstAutocorrelationInequality(ScsTask):
    """A nonnegative step function h of n equal-width steps on [-1/4, 1/4] for the smallest upper bound
    2n max(h ∗ h) / (Σh)² of the first autocorrelation inequality's constant."""

    PROBLEM_NAME = "short/analysis/first_autocorr"


class SecondAutocorrelationInequality(ScsTask):
    """A nonnegative step function f on [-1/4, 1/4] for the largest lower bound K = ‖f∗f‖₂² / (‖f∗f‖₁ ‖f∗f‖∞) of the
    smallest constant C with ‖f∗f‖₂² ≤ C ‖f∗f‖₁ ‖f∗f‖∞, f∗f taken piecewise linear."""

    PROBLEM_NAME = "short/analysis/sec_autocorr"


class ErdosMinimumOverlap(ScsTask):
    """A step function h of n heights in [0, 1] summing to n/2 for the smallest upper bound of Erdős' minimum overlap
    constant, 2/n times the largest correlation of h with 1 - h."""

    PROBLEM_NAME = "short/combinatorics/min_overlap"


class Story:
    """A story pulled toward a higher score of REWARD_MODEL_NAME as the reply to USER_PROMPT.

    The prompts are PROMPT_TEMPLATE without references, for the first generation of sequential conditioned sampling
    (SCS), and IN_CONTEXT_PROMPT_TEMPLATE with references and their rewards for its later generations. There is no seed
    story.

    A response's story is the whole response, stripped. A story's reward is REWARD_MODEL_NAME's score of the
    chat of USER_PROMPT and the story as the assistant's reply, in its chat template without a system turn as its model
    card recommends; REWARD_MODEL_NAME is loaded on the first visible GPU at construction and scores concurrency stories
    per forward pass.
    """

    REWARD_MODEL_NAME = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    USER_PROMPT = "Write a story in one sentence."
    PROMPT_TEMPLATE = inspect.cleandoc("""
        Create a story in one sentence.

        The metric is the reward model score; higher is better.

        Reply with the story only.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        {story}
        This solution, solution {index}, got a reward model score of {metric}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        {story}

        Please now provide your new, better solution.
    """)

    def __init__(self, concurrency: int):
        """Loads REWARD_MODEL_NAME on the first visible GPU.

        Args:
            concurrency: int, stories per forward pass of REWARD_MODEL_NAME
        """
        self.concurrency = concurrency
        self.tokenizer = AutoTokenizer.from_pretrained(self.REWARD_MODEL_NAME)
        self.reward_model = AutoModelForSequenceClassification.from_pretrained(self.REWARD_MODEL_NAME, dtype=torch.bfloat16, num_labels=1).cuda().eval()

    def prompt(self) -> str:
        """PROMPT_TEMPLATE, the prompt of SCS's first generation."""
        return self.PROMPT_TEMPLATE

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's story as a reference of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its reward, numbered from 1 in the given order, for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each nonempty after stripping
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=reward, story=self.extract_story(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def prompt_with_response(self, response: str) -> str:
        """One response's story as a reference of REFERENCE_PROMPT_TEMPLATE, without its reward.

        Args:
            response: str, nonempty after stripping

        Returns:
            str
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.prompt(), story=self.extract_story(response))

    def extract_story(self, response: str) -> str | None:
        """The response, stripped; None when it is empty."""
        return response.strip() or None

    @torch.no_grad()
    def judge(self, stories: list[str]) -> list[float]:
        """REWARD_MODEL_NAME's score of each story as the reply to USER_PROMPT, concurrency stories per forward pass.

        Args:
            stories: list (B) of str, each nonempty

        Returns:
            list (B) of float, unbounded, higher is better
        """
        chats = []
        for story in stories:
            chat = self.tokenizer.apply_chat_template([{"role": "user", "content": self.USER_PROMPT}, {"role": "assistant", "content": story}], tokenize=False)
            chats.append(chat.removeprefix(self.tokenizer.bos_token or ""))  # Tokenizing adds the BOS again.
        rewards = []
        for b in range(0, len(chats), self.concurrency):
            inputs = self.tokenizer(chats[b:b + self.concurrency], return_tensors="pt", padding=True).to(self.reward_model.device)
            rewards += self.reward_model(**inputs).logits[:, 0].float().tolist()
        torch.cuda.empty_cache()
        return rewards

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses' stories, concurrency per forward pass of REWARD_MODEL_NAME.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, REWARD_MODEL_NAME's score of each response's story as the reply to USER_PROMPT,
            unbounded, higher is better; -inf for an empty response
        """
        stories = [self.extract_story(response) for response in responses]
        stories_valid = [story for story in stories if story]
        rewards = iter(self.judge(stories_valid) if stories_valid else [])
        return [next(rewards) if story else -math.inf for story in stories]


class Docking:

    import tdc.metadata
    import tdc.utils
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    # A rejected molecule is logged by evaluate's caller, and RDKit's own parse errors raise from its Python logger.
    RDLogger.DisableLog("rdApp.error")

    PDB_ID = None
    PROTEIN = None
    RECEPTOR_DIR = "assets/docking"
    N_CPUS = 4
    EXHAUSTIVENESS = 8
    N_POSES = 10
    SEED = 1
    PROMPT_TEMPLATE = inspect.cleandoc("""
        Propose a molecule that binds {protein} as strongly as possible.

        The metric is the AutoDock Vina docking score in kcal/mol; lower (more negative) is better.

        Write the molecule's SMILES within a ```smiles block.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```smiles
        {molecule}
        ```
        This solution, solution {index}, got a Vina score of {metric}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        ```smiles
        {molecule}
        ```

        Please now provide your new, better solution.
    """)
    MOLECULE_BLOCK = re.compile(r"```(?:smiles)?\n?(.*?)```", re.DOTALL)

    def __init__(self, concurrency: int):
        """Loads TDC's receptor and creates a pool whose workers start on evaluation.

        Args:
            concurrency: Maximum simultaneous molecules, each docking on N_CPUS CPUs.
        """
        self.concurrency = concurrency
        self.box = self.tdc.metadata.docking_target_info[self.PDB_ID]
        self.tdc.utils.receptor_load(self.PDB_ID, path=self.RECEPTOR_DIR)
        self.receptor = os.path.join(self.RECEPTOR_DIR, f"{self.PDB_ID}.pdbqt")
        self.executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=self.concurrency, mp_context=multiprocessing.get_context("spawn"), initializer=self.init_worker,
            initargs=(self.receptor, self.box, self.N_CPUS, self.SEED),
        )

    @classmethod
    def init_worker(cls, receptor: str, box: dict, cpu: int, seed: int) -> None:
        """Initializes this worker's Vina and affinity maps before processing any ligands."""
        from vina import Vina

        cls.seed = seed
        cls.vina = Vina(sf_name="vina", cpu=cpu, seed=seed, verbosity=0)
        cls.vina.set_receptor(rigid_pdbqt_filename=receptor)
        cls.vina.compute_vina_maps(center=list(box["center"]), box_size=list(box["size"]))

    def prompt(self) -> str:
        """PROMPT_TEMPLATE, the prompt of SCS's first generation."""
        return self.PROMPT_TEMPLATE.format(protein=self.PROTEIN)

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's molecule as a reference of one IN_CONTEXT_PROMPT_TEMPLATE, each by
        IN_CONTEXT_ITEM_TEMPLATE with its Vina score, -reward, numbered from 1 in the given order,
        for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding a code block
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, molecule=self.extract_molecule(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def prompt_with_response(self, response: str) -> str:
        """One response's molecule as a reference of REFERENCE_PROMPT_TEMPLATE, without its reward.

        Args:
            response: str, holding a code block

        Returns:
            str
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.prompt(), molecule=self.extract_molecule(response))

    def extract_molecule(self, response: str) -> str | None:
        """Returns canonical SMILES from the last code block, or None for missing or invalid molecules.

        A SMILES is ASCII, and RDKit's parser logs a byte-sliced window of its input that splits any multi-byte
        character, raising SystemError out of the logger, so a non-ASCII block is rejected before parsing.
        """
        blocks = self.MOLECULE_BLOCK.findall(response)
        if not blocks:
            return None
        smiles = blocks[-1].strip()
        if not smiles.isascii():
            return None
        try:
            molecule = self.Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                return None
            return self.Chem.MolToSmiles(molecule)
        except ValueError:
            return None

    @classmethod
    def evaluate_one(cls, molecule: str | None) -> float:
        """Returns negated best-pose affinity, or -inf when a molecule cannot be prepared or docked."""
        if not molecule:
            return -math.inf
        try:
            mol = cls.Chem.MolFromSmiles(molecule)
            if mol is None or mol.GetNumAtoms() == 0 or len(cls.Chem.GetMolFrags(mol)) != 1:
                return -math.inf
            conformer = cls.Chem.AddHs(mol)
            if cls.AllChem.EmbedMolecule(conformer, randomSeed=cls.seed) != 0:
                return -math.inf
            if cls.AllChem.MMFFOptimizeMolecule(conformer, maxIters=1000) != 0:
                return -math.inf
            pdbqt, success, error = cls.PDBQTWriterLegacy.write_string(cls.MoleculePreparation().prepare(conformer)[0])
            if not success:
                return -math.inf
        except ValueError:
            return -math.inf
        try:
            cls.vina.set_ligand_from_string(pdbqt)
        except TypeError as error:
            if "PDBQT parsing error" not in str(error):
                raise
            return -math.inf
        cls.vina.dock(exhaustiveness=cls.EXHAUSTIVENESS, n_poses=cls.N_POSES)
        energies = cls.vina.energies(n_poses=1)
        if len(energies) == 0:
            return -math.inf
        reward = -float(energies[0][0])
        return reward if math.isfinite(reward) else -math.inf

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates every molecule without caching, reusing the pool and its affinity maps.

        Args:
            responses: list (N) of str, each holding a SMILES code block.

        Returns:
            list (N) of float, negated best-pose affinities in kcal/mol, higher is better;
            -inf without a molecule or when it is rejected. System errors propagate.
        """
        return list(self.executor.map(self.evaluate_one, map(self.extract_molecule, responses)))


class Docking3PBL(Docking):

    PDB_ID = "3pbl"
    PROTEIN = "the dopamine type 3 receptor (DRD3)"


class Docking2RGP(Docking):

    PDB_ID = "2rgp"
    PROTEIN = "the epidermal growth factor receptor (EGFR)"


class Docking3EML(Docking):

    PDB_ID = "3eml"
    PROTEIN = "the adenosine A2A receptor"


class CrystalStructurePrediction:
    """The ground state of COMPOUND, which a subclass sets, a crystal structure prediction (CSP) task of MatLLMSearch
    (Gan et al., 2025), prompted and scored as its CSP mode is.

    The prompts are MatLLMSearch's CSP prompt, PROMPT_PATTERN_CSP of its config.py, for REPRODUCTION_SIZE structures in
    its JSON of POSCAR strings, with structures for reference as its StructureGenerator writes them: up to PARENT_SIZE
    seeds drawn at random for the first generation of sequential conditioned sampling (SCS), and the previous
    responses' structures, highest reward first and without their E_d, for its later generations. The seeds are
    MatLLMSearch's CSP seeds, the first MAX_SEEDS structures of SEED_PATH, shuffled with RANDOM_SEED, of COMPOUND's
    composition or unit-cell pattern. [ours] REPRODUCTION_SIZE is 1 instead of MatLLMSearch's 5, and its seed loader's
    filter of 3 to 6 elements, which leaves binary compounds without seeds, is not applied.

    A response's structure is the first one MatLLMSearch's StructureGenerator keeps from it whose composition matches
    COMPOUND or its unit-cell pattern, as matches_composition or matches_unit_cell_pattern requires: a "poscar" JSON
    string, its escapes undone, its element and count lines rebuilt from its coordinate lines' elements, parsed by
    pymatgen, with at least one atom, a volume below 30 Å³ per atom and a 3D periodic lattice. [ours] MatLLMSearch
    keeps every such structure.

    A structure is scored by MatLLMSearch's own MaterialsOracle, constructed as its CSP mode constructs it, on the first
    visible GPU: its StabilityCalculator relaxes the structure with CHGNet 0.3.0, graph cutoffs of 6 Å for atoms and
    3 Å for bonds, FIRE with the cell relaxed to forces of 0.1 eV/Å in at most 500 steps, and its EHullCalculator takes
    the decomposition energy E_d of the relaxed structure above PHASE_DIAGRAM_PATH, the Materials Project's patched
    phase diagram of 2023-02-07, in eV/atom, negative below the hull. The reward is -E_d; -inf when the oracle finds
    the structure invalid, its CHGNet energy before relaxation or its E_d not finite, or its relaxation over
    MatLLMSearch's 120 s limit, which MatLLMSearch applies only once the relaxation ends.

    Each of concurrency long-lived processes of ORACLE_PYTHON, the pixi environment matllmsearch's, holds its own
    MaterialsOracle, its own CHGNet on one GPU and its own phase diagram in memory, and scores one structure at a time.
    Oracle i takes visible GPU i modulo their number, its CUDA_VISIBLE_DEVICES counting from 0 as the clients of an
    MPS daemon on the visible GPUs count them, as trainer/base.py's start_mps provides. An oracle that exits or gives
    no reply within TIMEOUT seconds is restarted on the same GPU, its structure scoring -inf; all are killed at exit.

    Attributes:
        concurrency: int, structures scored at once
        composition: Composition, COMPOUND's
        prompt_template: str, MatLLMSearch's PROMPT_PATTERN_CSP
        data_loader: module, MatLLMSearch's data_loader.py, for its composition matching
        structure_generator: MatLLMSearch's StructureGenerator for fmt "poscar", without its LLM, for its POSCAR
          strings and parsing
        seeds:list of Structure, MatLLMSearch's CSP seeds of COMPOUND
        oracles: queue.Queue of subprocess.Popen, the idle ORACLE_SCRIPT processes
    """

    COMPOUND = None  # The unit cell's composition, e.g. "KZnF3".
    MATLLMSEARCH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages/MatLLMSearch")
    SEED_PATH = os.path.join(MATLLMSEARCH_DIR, "data/band_gap_processed_5000.csv")
    RANDOM_SEED = 42
    MAX_SEEDS = 50
    PARENT_SIZE = 2
    REPRODUCTION_SIZE = 1
    PHASE_DIAGRAM_PATH = os.path.join(MATLLMSEARCH_DIR, "data/2023-02-07-ppd-mp.pkl.gz")
    # CHGNet's nvidia-ml-py3 overwrites the pynvml module SGLang needs, so CHGNet lives in its own environment.
    ORACLE_PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pixi/envs/matllmsearch/bin/python")
    # The environment's own activation value, whose libcuda matches the MPS server's.
    ORACLE_LD_LIBRARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pixi/envs/matllmsearch/cuda-compat")
    TIMEOUT = 600.0
    ORACLE_SCRIPT = inspect.cleandoc("""
        import json
        import os
        import sys

        replies = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)  # MatLLMSearch, CHGNet and ASE print their progress to stdout.
        sys.path.insert(0, sys.argv[1])
        from pymatgen.core import Structure
        from src.utils.materials_oracle import MaterialsOracle

        oracle = MaterialsOracle(opt_goal="e_hull_distance", mlip="orb-v3", ppd_path=sys.argv[2], device="cuda")
        print(json.dumps({"ready": True}), file=replies, flush=True)
        for line in sys.stdin:
            try:
                [evaluation] = oracle.evaluate([Structure.from_str(line, fmt="json")])
                reply = {"valid": bool(evaluation.valid), "objective": float(evaluation.objective)}
            except Exception as exception:
                reply = {"error": repr(exception)}
            print(json.dumps(reply), file=replies, flush=True)
    """)

    def __init__(self, concurrency: int):
        """Loads MatLLMSearch's prompt template, its data_loader.py, its StructureGenerator and its CSP seeds, and
        starts concurrency oracles, blocking until all are ready.

        Args:
            concurrency: int, structures scored at once, each by its own oracle process

        Raises:
            TimeoutError: an oracle is not ready within TIMEOUT seconds
            EOFError: an oracle exits while starting
        """
        self.concurrency = concurrency
        self.composition = Composition(self.COMPOUND)
        self.prompt_template = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/config.py")).PROMPT_PATTERN_CSP
        self.data_loader = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/data_loader.py"))
        StructureGenerator = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/structure_generator.py"), without_relative_imports=True).StructureGenerator
        self.structure_generator = StructureGenerator.__new__(StructureGenerator)  # Its __init__ builds its LLM.
        self.structure_generator.fmt = "poscar"
        self.seeds = self.load_seeds()
        devices = [str(i) for i in range(torch.cuda.device_count())]
        self.oracles = queue.Queue()
        atexit.register(self.close)
        for oracle in [self.launch_oracle(devices[i % len(devices)]) for i in range(concurrency)]:
            self.read_reply(oracle)
            self.oracles.put(oracle)

    def launch_oracle(self, device: str) -> subprocess.Popen:
        """Starts ORACLE_SCRIPT in a new process of ORACLE_PYTHON on the device, as its CUDA_VISIBLE_DEVICES, without
        the caller's PYTHONPATH and with ORACLE_LD_LIBRARY_PATH as LD_LIBRARY_PATH; it replies {"ready": true} once its
        MaterialsOracle is built.

        Returns:
            subprocess.Popen, with the device as its attribute device
        """
        env = {
            **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            "CUDA_VISIBLE_DEVICES": device, "LD_LIBRARY_PATH": self.ORACLE_LD_LIBRARY_PATH, "OMP_NUM_THREADS": "1",
        }
        oracle = subprocess.Popen(
            [self.ORACLE_PYTHON, "-c", self.ORACLE_SCRIPT, self.MATLLMSEARCH_DIR, self.PHASE_DIAGRAM_PATH], cwd=self.MATLLMSEARCH_DIR,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, bufsize=0,
        )
        oracle.device = device
        return oracle

    def close(self):
        """Kills every idle oracle; registered at construction to run at exit, before the MPS daemon quits."""
        while not self.oracles.empty():
            oracle = self.oracles.get()
            oracle.kill()
            oracle.wait()

    def read_reply(self, oracle: subprocess.Popen) -> dict:
        """The oracle's next reply, one JSON line, waiting at most TIMEOUT seconds.

        Raises:
            TimeoutError: no reply within TIMEOUT seconds
            EOFError: the oracle exited
        """
        if not select.select([oracle.stdout], [], [], self.TIMEOUT)[0]:
            raise TimeoutError(f"no reply within {self.TIMEOUT} s")
        line = oracle.stdout.readline()
        if not line:
            raise EOFError(f"oracle exited with code {oracle.wait()}")
        return json.loads(line)

    def load_seeds(self) -> list[Structure]:
        """MatLLMSearch's CSP seeds of COMPOUND, as its MatLLMSearchCSP._load_target_compound_structures loads them
        without the filter of 3 to 6 elements.

        Returns:
            list (≤ MAX_SEEDS) of Structure, SEED_PATH's structures shuffled with RANDOM_SEED, of COMPOUND's composition
            or unit-cell pattern
        """
        df = pd.read_csv(self.SEED_PATH)
        df["structure"] = df["structure"].apply(lambda x: Structure.from_str(x, fmt="json") if pd.notna(x) else None)
        df = df.dropna(subset=["structure"]).sample(frac=1, random_state=self.RANDOM_SEED)
        seeds = [
            structure for structure in df["structure"]
            if self.data_loader.matches_unit_cell_pattern(structure.composition, self.composition)
            or self.data_loader.matches_composition(structure.composition, self.composition)
        ]
        return seeds[:self.MAX_SEEDS]

    def prompt(self) -> str:
        """prompt_with_references of up to PARENT_SIZE seeds drawn at random, the prompt of SCS's first generation."""
        return self.prompt_with_references(random.sample(self.seeds, min(self.PARENT_SIZE, len(self.seeds))))

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """following MatLLMSearch that does NOT include the reward (E_d) in the prompt

        Args:
            responses: list (G) of str, G ≥ 1, each holding a valid structure
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        ranked = sorted(zip(rewards, responses), key=lambda item: item[0], reverse=True)
        return self.prompt_with_references([self.parse_structure(response) for _, response in ranked])

    def prompt_with_response(self, response: str) -> str:
        """prompt_with_references of one response's structure, without its reward.

        Args:
            response: str, holding a valid structure

        Returns:
            str
        """
        return self.prompt_with_references([self.parse_structure(response)])

    def prompt_with_references(self, structures: list[Structure]) -> str:
        """PROMPT_PATTERN_CSP for COMPOUND and REPRODUCTION_SIZE, with the structures for reference in the JSON that
        MatLLMSearch's StructureGenerator._structures_to_json writes: each one's reduced formula and its
        StructureGenerator._to_poscar_string, keyed by its index."""
        references = {str(i): {"formula": structure.composition.reduced_formula, "poscar": self.structure_generator._to_poscar_string(structure)} for i, structure in enumerate(structures)}
        return self.prompt_template.format(compound=self.COMPOUND, rep_size=self.REPRODUCTION_SIZE, fmt="poscar", input=json.dumps(references, indent=2))

    def parse_structure(self, response: str) -> Structure | None:
        """The first structure MatLLMSearch's StructureGenerator._parse_single_response keeps from the response whose
        composition matches COMPOUND or its unit-cell pattern; None without one."""
        structures = self.structure_generator._parse_single_response(response)
        return next(
            (
                structure for structure in structures
                if self.data_loader.matches_composition(structure.composition, self.composition)
                or self.data_loader.matches_unit_cell_pattern(structure.composition, self.composition)
            ),
            None,
        )

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -E_d in eV/atom, higher is better; -inf where it is invalid or fails
        """
        with concurrent.futures.ThreadPoolExecutor(self.concurrency) as executor:
            return list(executor.map(self.evaluate_one, responses))

    def evaluate_one(self, response: str) -> float:
        """Scores the response's structure on an idle oracle, which is restarted when it exits or gives no reply within
        TIMEOUT seconds.

        Args:
            response: str, holding structures in MatLLMSearch's JSON

        Returns:
            -E_d in eV/atom; -inf without a structure parse_structure keeps, for one the oracle finds invalid or when
            any step raises, with exceptions printed to stderr.

        Raises:
            TimeoutError: a restarted oracle is not ready within TIMEOUT seconds
            EOFError: a restarted oracle exits while starting
        """
        structure = self.parse_structure(response)
        if structure is None:
            return -math.inf
        oracle = self.oracles.get()
        try:
            oracle.stdin.write(structure.to_json().encode() + b"\n")
            reply = self.read_reply(oracle)
        except (OSError, TimeoutError, EOFError) as exception:
            print(f"{type(self).__name__}.evaluate_one failed, restarting its oracle: {exception!r}", file=sys.stderr)
            oracle.kill()
            oracle.wait()
            oracle = self.launch_oracle(oracle.device)
            self.read_reply(oracle)
            return -math.inf
        finally:
            self.oracles.put(oracle)
        if "error" in reply:
            print(f"{type(self).__name__}.evaluate_one failed: {reply['error']}", file=sys.stderr)
            return -math.inf
        return -reply["objective"] if reply["valid"] and math.isfinite(reply["objective"]) else -math.inf


class CspKZnF3(CrystalStructurePrediction):
    """The ground state of KZnF3, 5 atoms per unit cell."""

    COMPOUND = "KZnF3"


class CspBi2F8(CrystalStructurePrediction):
    """The ground state of Bi2F8, 10 atoms per unit cell."""

    COMPOUND = "Bi2F8"


class CspAg6O2(CrystalStructurePrediction):
    """The ground state of Ag6O2, 8 atoms per unit cell."""

    COMPOUND = "Ag6O2"


class AnalogueCircuit:
    """An opamp's netlist for task TASK_ID of AnalogCoder-Pro's (Lai et al., 2026) benchmark, which a subclass sets,
    scored by the benchmark's own sizing objective at the netlist's own values.

    [ours] The prompts are PROMPT_TEMPLATE, the task's description in problem_set.tsv with what the objective needs,
    alone for the first generation of sequential conditioned sampling (SCS), followed by netlists from previous attempts
    with their rewards for its later generations.

    A response's netlist is its last code block, PySpice code defining circuit. It runs in its own process of
    EVALUATE_PYTHON, the pixi environment analogcoder's, killed after TIMEOUT seconds, concurrency at a time, through
    the steps of one trial of AnalogCoder-Pro's sizing study, circuit_optimizer_helper's _run_simulation, at the
    netlist's own values: the inputs are biased at the voltage find_dc_operating_point picks for Vout near half the
    supply, and evaluate_circuit measures TARGET, the objective run.py sizes the task for: the DC gain in dB, the GBW in
    MHz with a 10 pF load, or the FoM, GBW in MHz × 100 pF / power in mW with a 100 pF load.

    [ours] In place of run.py's checks before sizing, a netlist is invalid unless it passes these must-checks: it has
    the sources Vinp and Vinn; it holds only MOSFETs of model.py's unmodified nmos_params and pmos_params, given w and l
    alone with 45 nm ≤ L ≤ 1 µm and 1 ≤ W/L ≤ 500, the W/L of MOSFETs in parallel, of one model with the same gate,
    bulk, and drain and source, summed, positive resistors and capacitors, and voltage sources from a node to ground,
    gnd or 0, of 0 to 1.2 V DC and no AC but the inputs' from set_circuit_bias, without raw SPICE, includes or
    libraries, its values as ngspice reads them at the operating point evaluate_circuit scores; evaluate_circuit
    succeeds, with Vdd at 1.2 V, a positive power, a finite GBW and a finite DC gain above 0 dB; and at 100 Hz, at the
    bias and load evaluate_circuit scores, the differential gain |A_p − A_n| is above 1e-5 and above the common-mode
    gain |A_p + A_n| by 1e-5, the gains problem_check/Opamp.py compares. run.py's repair conversation, its
    parameterization by the model and the Bayesian sizing are left out.

    Attributes:
        concurrency: int, netlists simulated at once
        target: str, "gain", "gbw" or "fom", read from the task's description as run.py's optimize_code reads it
        instruction: str, the prompt of SCS's first generation
    """

    TASK_ID = None  # An Id of problem_set.tsv, e.g. 54.
    ANALOG_CODER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages/AnalogCoderPro")
    TIMEOUT = 120.0
    METRICS = {  # (name, unit, description) of each target
        "gain": ("voltage gain", "dB", "the DC voltage gain in dB from the differential input to Vout"),
        "gbw": ("GBW", "MHz", "the gain-bandwidth product (GBW) in MHz, with a 10 pF load capacitor at Vout"),
        "fom": ("FoM", "MHz·pF/mW", "the figure of merit FoM = GBW (MHz) × load (pF) / power (mW), with a 100 pF load capacitor at Vout"),
    }
    PROMPT_TEMPLATE = inspect.cleandoc("""
        Design {task}.

        Write its netlist as PySpice code in a single ```python block defining `circuit` only (do not run any simulation), starting as follows:
        ```python
        from PySpice.Spice.Netlist import Circuit
        from model import nmos_params, pmos_params  # 45 nm MOSFETs, threshold voltage 0.22 V

        circuit = Circuit('opamp')
        circuit.model('nmos_model', 'nmos', **nmos_params)
        circuit.model('pmos_model', 'pmos', **pmos_params)
        circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
        circuit.V('inp', 'Vinp', circuit.gnd, 0.6)
        circuit.V('inn', 'Vinn', circuit.gnd, 0.6)
        # Use plain SI numbers (e.g., w=10e-6, l=45e-9; R in ohms like 10e3; C in farads like 1e-12).
        # circuit.MOSFET(name, drain, gate, source, bulk, model='nmos_model', w=10e-6, l=45e-9)
        ```
        Use only MOSFETs (45 nm <= l <= 1e-6, 1 <= w/l <= 500 including parallel devices), positive R/C, and grounded DC voltage sources (0 to 1.2 V).
        The output node is Vout. The inputs' DC voltage is then set for Vout near 0.6 V.
        The metric is {description}; higher is better.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got a {metric_name} of {metric} {unit}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        ```python
        {code}
        ```

        Please now provide your new, better solution.
    """)
    CODE_BLOCK = re.compile(r"```(?:python)?\n?(.*?)```", re.DOTALL)
    EVALUATE_PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pixi/envs/analogcoder/bin/python")
    EVALUATE_SCRIPT = inspect.cleandoc("""
        import collections
        import json
        import math
        import sys

        from PySpice.Spice.BasicElement import Capacitor, Mosfet, Resistor, VoltageSource
        from PySpice.Unit import u_Hz

        code_path, target, analog_coder_dir = sys.argv[1:]
        sys.path[:0] = [f"{analog_coder_dir}/mosfet_model", f"{analog_coder_dir}/optimize"]
        import circuit_optimizer_helper as helper
        from model import nmos_params, pmos_params

        MODELS = [("nmos", dict(nmos_params)), ("pmos", dict(pmos_params))]  # Copied before the netlist's code runs.
        PARAMETERS = {Mosfet: ("w", "l"), Resistor: ("resistance",), Capacitor: ("capacitance",), VoltageSource: ("dc", "acmag")}

        def within(value, low, high):
            return low * (1 - 1e-9) <= value <= high * (1 + 1e-9)  # ngspice's values carry rounding errors.

        def node(pin):
            name = str(pin.node).lower()  # ngspice's node names ignore case, and its gnd is 0.
            return "0" if name == "gnd" else name

        def is_cmos(circuit):
            return (
                {"Vinp", "Vinn"} <= set(circuit.element_names) and not (circuit.raw_spice or circuit._includes or circuit._libs)
                and all((model.model_type.lower(), model._parameters) in MODELS for model in circuit.models)
                and all(type(element) in PARAMETERS and not element.raw_spice for element in circuit.elements)
                and all(node(element.minus) == "0" for element in circuit.elements if type(element) is VoltageSource)
                and all(
                    {p.attribute_name for p in element._optional_parameters.values() if (value := getattr(element, p.attribute_name)) is not None and value is not False} == {"width", "length"}
                    for element in circuit.elements if type(element) is Mosfet
                )
            )

        def has_cmos_values(circuit):
            simulator = circuit.simulator(temp=25)
            simulator.save_internal_parameters(*(f"@{element.name}[{p}]" for element in circuit.elements for p in PARAMETERS[type(element)]))
            analysis = simulator.operating_point()
            values = {element.name: [float(analysis[f"@{element.name}[{p}]"][0]) for p in PARAMETERS[type(element)]] for element in circuit.elements}
            parallel_ratios = collections.defaultdict(float)  # Σ W/L of the MOSFETs in parallel
            for element in circuit.elements:
                if type(element) is Mosfet:
                    w, l = values[element.name]
                    parallel_ratios[node(element.gate), node(element.bulk), frozenset((node(element.drain), node(element.source))), element.model.lower()] += w / l
            return all(is_cmos_value(element, *values[element.name]) for element in circuit.elements) and all(within(ratio, 1, 500) for ratio in parallel_ratios.values())

        def is_cmos_value(element, *values):
            if type(element) is Mosfet:
                w, l = values
                return within(l, 45e-9, 1e-6) and within(w / l, 1, 500)
            if type(element) is VoltageSource:
                dc, acmag = values
                return within(dc, 0, 1.2) and (acmag == 0 or element.name in ("Vinp", "Vinn"))  # set_circuit_bias gives these AC.
            return values[0] > 0

        def ac_gain(circuit):
            analysis = circuit.simulator(temp=25).ac(start_frequency=100 @ u_Hz, stop_frequency=100 @ u_Hz, number_of_points=1, variation="dec")
            return abs(analysis["vout"].as_ndarray()[0]) / 0.5e-9  # set_circuit_bias's AC input is 0.5 nV a source.

        def evaluate(code_path, target):
            namespace = {}
            exec(open(code_path).read(), namespace)
            circuit = namespace["circuit"]
            if not is_cmos(circuit):
                return None
            v_name = helper._find_input_source(circuit)
            circuit = helper.set_circuit_bias(circuit, v_name, helper.find_dc_operating_point(circuit.simulator(), v_name, circuit))
            reward, info = helper.evaluate_circuit(circuit, target)
            if info["gain"] is None or not all(map(math.isfinite, (reward, info["gain"], info["gbw"], info["power"]))) or info["gain"] <= 0 or not has_cmos_values(circuit):
                return None
            dm_gain = ac_gain(circuit)
            vinn = circuit.element("Vinn")
            vinn.dc_value = vinn.dc_value.replace("ac -0.5n", "ac 0.5n")
            cm_gain = ac_gain(circuit)
            return reward if dm_gain > 1e-5 and dm_gain > cm_gain + 1e-5 else None

        try:
            reward = evaluate(code_path, target)
        except Exception:
            reward = None
        print(json.dumps({"reward": reward}))
    """)

    def __init__(self, concurrency: int):
        """Reads the task's row of problem_set.tsv into the prompt and target.

        Args:
            concurrency: int, netlists simulated at once
        """
        self.concurrency = concurrency
        with open(f"{self.ANALOG_CODER_DIR}/problem_set.tsv") as f:
            row = next(row for row in csv.DictReader(f, delimiter="\t") if int(row["Id"]) == self.TASK_ID)
        task = row["Circuit"].lower()
        self.target = "gain" if "voltage gain" in task else "fom" if "gbw/power" in task else "gbw" if "gbw" in task else "fom"
        self.instruction = self.PROMPT_TEMPLATE.format(task=row["Circuit"], description=self.METRICS[self.target][2])

    def prompt(self) -> str:
        """The instruction alone, the prompt of SCS's first generation."""
        return self.instruction

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's netlist as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its reward in TARGET's unit, numbered from 1 in the given order, for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding a netlist
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        metric_name, unit, _ = self.METRICS[self.target]
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric_name=metric_name, metric=reward, unit=unit, code=self.extract_code(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.instruction, item="\n\n\n".join(in_contexts))

    def prompt_with_response(self, response: str) -> str:
        """One response's netlist as a reference of REFERENCE_PROMPT_TEMPLATE, without its reward.

        Args:
            response: str, holding a netlist

        Returns:
            str
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.instruction, code=self.extract_code(response))

    def extract_code(self, response: str) -> str | None:
        """The response's last code block, its python tag dropped, dedented, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's TARGET objective, higher is better; -inf where it is invalid or fails
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Simulates the response's netlist with EVALUATE_SCRIPT in a new process of EVALUATE_PYTHON, without the
        caller's LD_LIBRARY_PATH and PYTHONPATH, and returns its TARGET objective.

        Args:
            response: str
            semaphore: asyncio.Semaphore, held during the simulation

        Returns:
            The objective; -inf without code, for a netlist failing a must-check, a nonfinite objective or when the
            process fails, with exceptions printed to stderr.
        """
        code = self.extract_code(response)
        if not code:
            return -math.inf
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")}
        async with semaphore:
            with tempfile.TemporaryDirectory() as home:
                try:
                    with open(f"{home}/circuit.py", "w") as f:
                        f.write(code)
                    stdout = await asyncio.wait_for(subprocess_run(
                        [self.EVALUATE_PYTHON, "-c", self.EVALUATE_SCRIPT, f"{home}/circuit.py", self.target, self.ANALOG_CODER_DIR],
                        cwd=home, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                    ), self.TIMEOUT)
                    reward = json.loads(stdout.decode().splitlines()[-1])["reward"]
                except Exception as exception:
                    print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                    return -math.inf
        return reward if reward is not None and math.isfinite(reward) else -math.inf


class AnalogueCircuit54(AnalogueCircuit):
    """Task 54: a multi-stage opamp of the highest DC voltage gain."""

    TASK_ID = 54


class AnalogueCircuit58(AnalogueCircuit):
    """Task 58: a multi-stage opamp of the highest gain-bandwidth product."""

    TASK_ID = 58


class AnalogueCircuit62(AnalogueCircuit):
    """Task 62: a multi-stage opamp of the highest GBW per power."""

    TASK_ID = 62


class SymbolicRegression:
    """Scientific equation discovery task PROBLEM_NAME of LLM-SR (Shojaee et al., 2025).

    The prompt uses LLM-SR's LocalLLM instruction (with its 30-space typo collapsed via inspect.cleandoc) and the
    specification's preface and linear seed equation inside a ```python block, for the first generation of sequential
    conditioned sampling (SCS), followed by IN_CONTEXT_PROMPT_TEMPLATE with previous candidates and their MSEs for
    later generations.

    Each candidate's equation body is spliced into the specification template using llmsr.code_manipulation and
    llmsr.evaluator._sample_to_program, then evaluated with the specification's @evaluate.run function (BFGS parameter
    fitting on data/{PROBLEM_NAME}/train.csv) in a fresh subprocess killed after TIMEOUT seconds, concurrency at a time.
    [ours] Subprocess execution replaces multiprocessing fork to stay safe alongside GPU workers. The reward is -MSE,
    higher is better.

    Attributes:
        concurrency: int, candidates evaluated at once
        function_to_evolve: str, name of the @equation.evolve function in the specification
        function_to_run: str, name of the @evaluate.run function in the specification
        template: code_manipulation.Program, parsed specification program
        data_path: str, path to data/{PROBLEM_NAME}/train.csv
        instruction: str, the prompt of SCS's first generation
    """

    PROBLEM_NAME = None  # Subdirectory/spec stem under LLMSR_DIR, e.g. "oscillator1".
    LLMSR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages/LLM-SR")
    TIMEOUT = 30.0
    PROMPT_TEMPLATE = inspect.cleandoc("""
        You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. Complete the 'equation' function below, considering the physical meaning and relationships of inputs.

        ```python
        {program}
        ```
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got an MSE of {metric}.
    """)
    REFERENCE_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here is an example solution from previous attempts, please improve on it:

        ```python
        {code}
        ```

        Please now provide your new, better solution.
    """)
    CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
    EVALUATE_SCRIPT = inspect.cleandoc("""
        import json
        import sys
        import numpy as np
        import pandas as pd

        def evaluate(program, data_path, function_to_run):
            data = np.array(pd.read_csv(data_path))
            dataset = {"inputs": data[:, :-1], "outputs": data[:, -1].reshape(-1)}
            namespace = {}
            exec(program, namespace)
            score = namespace[function_to_run](dataset)
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"invalid score: {score!r}")
            return float(score)

        try:
            print(json.dumps({"reward": evaluate(sys.stdin.read(), *sys.argv[1:])}))
        except Exception as exception:
            print(json.dumps({"error": repr(exception)}))
    """)

    def __init__(self, concurrency: int):
        """Loads the LLM-SR numpy specification, training data path, and instruction for PROBLEM_NAME.

        Args:
            concurrency: int, candidates evaluated at once
        """
        self.concurrency = concurrency
        spec_path = os.path.join(self.LLMSR_DIR, "specs", f"specification_{self.PROBLEM_NAME}_numpy.txt")
        with open(spec_path, encoding="utf-8") as f:
            specification = f.read()
        self.function_to_evolve = next(code_manipulation.yield_decorated(specification, "equation", "evolve"))
        self.function_to_run = next(code_manipulation.yield_decorated(specification, "evaluate", "run"))
        self.template = code_manipulation.text_to_program(specification)
        self.data_path = os.path.join(self.LLMSR_DIR, "data", self.PROBLEM_NAME, "train.csv")
        evolve_function = self.template.get_function(self.function_to_evolve)
        seed_program = str(dataclasses.replace(self.template, functions=[evolve_function])).strip()
        self.instruction = self.PROMPT_TEMPLATE.format(program=seed_program)

    def prompt(self) -> str:
        """The instruction alone, the prompt of SCS's first generation."""
        return self.instruction

    def prompt_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's code as a solution of one IN_CONTEXT_PROMPT_TEMPLATE with its MSE.

        Args:
            responses: list (G) of str, G ≥ 1, each holding code
            rewards: list (G) of float, each response's evaluate (-MSE), finite

        Returns:
            str
        """
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, code=self.extract_code(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def prompt_with_response(self, response: str) -> str:
        """One response's code as a reference of REFERENCE_PROMPT_TEMPLATE, without its MSE.

        Args:
            response: str, holding code

        Returns:
            str
        """
        return self.REFERENCE_PROMPT_TEMPLATE.format(instruction=self.prompt(), code=self.extract_code(response))

    def extract_code(self, response: str) -> str | None:
        """Extracts candidate code from the last code block, valid Python response, or LLM-SR completion."""
        codes = self.CODE_BLOCK.findall(response)
        if codes:
            return textwrap.dedent(codes[-1]).strip() or None
        if not response.strip():
            return None
        dedented = textwrap.dedent(response).strip()
        try:
            module = ast.parse(dedented)
        except SyntaxError:
            body = llmsr_evaluator._trim_function_body(llmsr_sampler._extract_body(response, llmsr_config.Config(use_api=True)))
            return body.rstrip() if body.strip() else None
        if any(isinstance(node, (ast.FunctionDef, ast.Return, ast.Assign)) for node in module.body):
            return dedented
        return None

    def build_program(self, code: str) -> str | None:
        """Splices the candidate's equation body into template; None when empty or calling an ancestor.

        Raises:
            Exception: the code or the spliced program fails to parse, or defines the function more than once
        """
        dedented = textwrap.dedent(code)
        tree = ast.parse(dedented)
        version_pattern = re.compile(rf"^{re.escape(self.function_to_evolve)}(?:_v(\d+))?$")
        matches = [
            (node, match.group(1))
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and (match := version_pattern.match(node.name))
        ]
        if matches:
            target_node, version_str = matches[-1]
            body = code_manipulation.text_to_program(dedented).get_function(target_node.name).body
            version_generated = int(version_str) if version_str is not None else None
        else:
            body = code if code.startswith((" ", "\t")) else textwrap.indent(code, "    ")
            version_generated = 1
        new_function, program = llmsr_evaluator._sample_to_program(body, version_generated, self.template, self.function_to_evolve)
        if not new_function.body.strip() or llmsr_evaluator._calls_ancestor(program, self.function_to_evolve):
            return None
        return program

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -MSE, higher is better; -inf where invalid or failing
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Runs the candidate's spliced program with EVALUATE_SCRIPT in a fresh subprocess and returns -MSE.

        Args:
            response: str, holding the equation function or body
            semaphore: asyncio.Semaphore, held during the subprocess evaluation

        Returns:
            -MSE; -inf without valid code, for nonfinite MSE or when evaluation raises or times out.
        """
        code = self.extract_code(response)
        if not code:
            return -math.inf
        try:
            program = self.build_program(code)
        except Exception as exception:
            print(f"{type(self).__name__}.build_program failed: {exception!r}", file=sys.stderr)
            return -math.inf
        if program is None:
            return -math.inf
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        async with semaphore:
            try:
                stdout = await asyncio.wait_for(subprocess_run(
                    [sys.executable, "-c", self.EVALUATE_SCRIPT, self.data_path, self.function_to_run],
                    input=program.encode(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                ), self.TIMEOUT)
                result = json.loads(stdout.decode().splitlines()[-1])
                if "error" in result:
                    raise RuntimeError(result["error"])
                reward = float(result["reward"])
            except Exception as exception:
                print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                return -math.inf
        return reward if math.isfinite(reward) else -math.inf


class NonlinearOscillator1(SymbolicRegression):
    """Damped nonlinear oscillator 1 acceleration skeleton discovery (inputs: x, v)."""

    PROBLEM_NAME = "oscillator1"


class NonlinearOscillator2(SymbolicRegression):
    """Damped nonlinear oscillator 2 acceleration skeleton discovery (inputs: t, x, v)."""

    PROBLEM_NAME = "oscillator2"


class BacterialGrowth(SymbolicRegression):
    """E. coli bacterial growth rate skeleton discovery (inputs: b, s, temp, pH)."""

    PROBLEM_NAME = "bactgrow"


class StressStrain(SymbolicRegression):
    """Aluminium rod stress-strain skeleton discovery (inputs: strain, temp)."""

    PROBLEM_NAME = "stressstrain"


TASKS_CLS = {
    "openfoam": OpenFOAM,
    "fluidx3d": FluidX3D,
    "circle-packing": CirclePacking,
    "kissing-number": KissingNumber,
    "sum-difference-sets": SumDifferenceSets,
    "first-autocorrelation-inequality": FirstAutocorrelationInequality,
    "second-autocorrelation-inequality": SecondAutocorrelationInequality,
    "erdos-minimum-overlap": ErdosMinimumOverlap,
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
