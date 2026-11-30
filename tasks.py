import ast
import asyncio
import concurrent.futures
import csv
import glob
import gzip
import hashlib
import importlib
import inspect
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import numpy as np
import shapely
import torch
import trimesh
from baselines.problems.problem_utils import PROBLEMS_DIR, ProblemConfig
from pymatgen.core import Composition, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry
from secret_tasks import Docking2RGP, Docking3EML, Docking3PBL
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

    def prompts_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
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

    def extract_code(self, response: str) -> str | None:
        """Returns the last code block stripped of its python tag, or None without code."""
        codes = self.CODE_BLOCK.findall(response)
        return (codes[-1].strip() or None) if codes else None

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

    A response's code is its last code block. The problem's evaluator runs the code's function in a fresh subprocess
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

    def prompts_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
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

    def extract_code(self, response: str) -> str | None:
        """The response's last code block, its python tag dropped, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return codes[-1].strip() if codes else None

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

    def prompts_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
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


class CrystalStructurePrediction:
    """The ground state of COMPOUND, which a subclass sets, a crystal structure prediction (CSP) task of MatLLMSearch
    (Gan et al., 2025), scored as its CSP mode scores a structure.

    The prompts are MatLLMSearch's CSP prompt without references, for the first generation of sequential conditioned
    sampling (SCS), and IN_CONTEXT_PROMPT_TEMPLATE with references and their rewards for its later generations. There
    is no seed structure. [ours] A response proposes one structure, in POSCAR within a code block instead of
    MatLLMSearch's JSON of several, and the prompt names the metric.

    A response's structure is its last code block parsed by pymatgen as POSCAR. It is valid when MatLLMSearch's
    StructureGenerator keeps it, with at least one atom, a volume below 30 Å³ per atom and a 3D periodic lattice, and
    when its composition is exactly COMPOUND, as MatLLMSearch's matches_composition requires. [ours] MatLLMSearch also
    keeps structures of other elements in COMPOUND's unit-cell pattern; this task does not.

    A valid structure is relaxed as MatLLMSearch's StabilityCalculator relaxes it: CHGNet 0.3.0 with graph cutoffs of
    6 Å for atoms and 3 Å for bonds, FIRE with the cell relaxed to forces of 0.1 eV/Å in at most 500 steps. Its
    decomposition energy E_d is the CHGNet energy of the relaxed structure above PHASE_DIAGRAM_PATH, the Materials
    Project's patched phase diagram of 2023-02-07, in eV/atom, negative below the hull. The reward is -E_d. [ours] Each
    relaxation runs on CPU in its own process of RELAX_PYTHON, the pixi environment matllmsearch's, killed after
    RELAX_TIMEOUT seconds, concurrency at a time.
    """

    COMPOUND = None  # The unit cell's composition, e.g. "KZnF3".
    PROMPT_TEMPLATE = inspect.cleandoc("""
        You are an expert computational materials scientist specializing in crystal structure prediction. Your task is to predict the ground state crystal structure of {compound}.

        Propose a physically realistic polymorph that might represent the ground state (lowest energy) structure for {compound}. Consider different space groups, coordination environments, and bonding motifs that would minimize the total energy.

        Key considerations for the structure:
        1. Ensure proper atomic coordination based on chemical principles
        2. Maintain reasonable bond lengths and angles
        3. Avoid isolated atoms, overlapping atoms, or unrealistic coordination environments
        4. Consider common structure types observed in similar compounds
        5. Apply knowledge of electronegativity and ionic radius to predict reasonable structures

        The structure is relaxed with CHGNet before scoring. The metric is the decomposition energy E_d, the energy above the Materials Project convex hull in eV/atom; lower is better.

        Write the structure in POSCAR format, its unit cell holding exactly {compound}, within a ``` block.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}
        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Please now provide your new, better solution.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```
        {poscar}
        ```
        This solution, solution {index}, got a decomposition energy E_d of {metric} eV/atom.
    """)
    CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
    PHASE_DIAGRAM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages/MatLLMSearch/data/2023-02-07-ppd-mp.pkl.gz")
    # CHGNet's nvidia-ml-py3 overwrites the pynvml module SGLang needs, so CHGNet lives in its own environment.
    RELAX_PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pixi/envs/matllmsearch/bin/python")
    RELAX_TIMEOUT = 600.0
    RELAX_SCRIPT = inspect.cleandoc("""
        import json
        import sys

        def relax(structure_json):
            import torch
            from chgnet.graph import CrystalGraphConverter
            from chgnet.model import CHGNet, StructOptimizer
            from pymatgen.core import Structure
            torch.set_num_threads(1)
            chgnet = CHGNet.load(use_device="cpu", verbose=False)
            chgnet.graph_converter = CrystalGraphConverter(atom_graph_cutoff=6, bond_graph_cutoff=3, algorithm="fast", on_isolated_atoms="warn")
            structure = StructOptimizer(model=chgnet, use_device="cpu").relax(Structure.from_str(structure_json, fmt="json"), verbose=False)["final_structure"]
            return {"structure": structure.as_dict(), "energy": float(chgnet.predict_structure(structure)["e"]) * structure.num_sites}

        try:
            from monty.json import MontyEncoder
            print(json.dumps(relax(sys.stdin.read()), cls=MontyEncoder))
        except Exception as exception:
            print(json.dumps({"error": repr(exception)}))
    """)

    def __init__(self, concurrency: int):
        """Loads PHASE_DIAGRAM_PATH.

        Args:
            concurrency: int, structures relaxed at once, each in its own process
        """
        self.concurrency = concurrency
        self.composition = Composition(self.COMPOUND)
        with gzip.open(self.PHASE_DIAGRAM_PATH, "rb") as f:
            self.phase_diagram = pickle.load(f)

    def prompt(self) -> str:
        """PROMPT_TEMPLATE for COMPOUND, the prompt of SCS's first generation."""
        return self.PROMPT_TEMPLATE.format(compound=self.COMPOUND)

    def prompts_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's structure as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its E_d, numbered from 1 in the given order, for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding a valid structure
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, poscar=self.extract_poscar(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def extract_poscar(self, response: str) -> str | None:
        """The response's last code block without its opening line's tag, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return (codes[-1].strip() or None) if codes else None

    def parse_structure(self, response: str) -> Structure | None:
        """The response's structure when it is valid, else None."""
        poscar = self.extract_poscar(response)
        if not poscar:
            return None
        try:
            structure = Structure.from_str(poscar, fmt="poscar")
            valid = structure.num_sites > 0 and 0 < structure.volume < 30 * structure.num_sites and structure.is_3d_periodic
        except Exception:
            return None
        return structure if valid and structure.composition == self.composition else None

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -E_d in eV/atom, higher is better; -inf where it is invalid or fails
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Relaxes the response's structure with RELAX_SCRIPT in a new process of RELAX_PYTHON, without the caller's
        LD_LIBRARY_PATH and PYTHONPATH, and returns its -E_d.

        Args:
            response: str, its last code block a POSCAR
            semaphore: asyncio.Semaphore, held during the relaxation

        Returns:
            -E_d in eV/atom; -inf for an invalid structure, a nonfinite E_d or when any step raises, with exceptions
            printed to stderr.
        """
        structure = self.parse_structure(response)
        if structure is None:
            return -math.inf
        env = {**{k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")}, "OMP_NUM_THREADS": "1"}
        async with semaphore:
            try:
                stdout = await asyncio.wait_for(subprocess_run(
                    [self.RELAX_PYTHON, "-c", self.RELAX_SCRIPT], input=structure.to_json().encode(), stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                ), self.RELAX_TIMEOUT)
                relaxed = json.loads(stdout.decode().splitlines()[-1])
                if "error" in relaxed:
                    raise RuntimeError(relaxed["error"])
                entry = ComputedStructureEntry(Structure.from_dict(relaxed["structure"]), relaxed["energy"])
                Ed = float(self.phase_diagram.get_e_above_hull(entry, allow_negative=True))
            except Exception as exception:
                print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                return -math.inf
        return -Ed if math.isfinite(Ed) else -math.inf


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
    """A sized opamp for task TASK_ID of AnalogCoder-Pro's (Lai et al., 2026) benchmark, which a subclass sets, scored
    by the benchmark's sizing objective.

    The prompts are AnalogCoder-Pro's own for its optimization tasks, prompt_template_optimize.md filled with the
    task's row of problem_set.tsv, alone for the first generation of sequential conditioned sampling (SCS), followed by
    solutions from previous attempts for its later generations. [ours] The prompt also names the sources the objective
    reads and the metric, and there is no system prompt.

    A response's circuit is its last code block as AnalogCoder-Pro's run.py extracts it: blank lines dropped, PySpice's
    imports added when missing, cut after the line calling circuit.simulator(). It runs in its own process of
    EVALUATE_PYTHON, the pixi environment analogcoder's, with mosfet_model/model.py importable, killed after TIMEOUT
    seconds, concurrency at a time. It is valid when it has Vinp
    and Vinn sources and passes problem_check/Opamp.py, run.py's function check, both inputs biased at the voltage
    circuit_optimizer_helper.find_dc_operating_point picks: every MOSFET conducts at least 10 µA and the differential
    gain exceeds the common-mode gain. The reward is then circuit_optimizer_helper.evaluate_circuit's objective for
    TARGET, the one run.py would size the circuit for, at the response's own sizing and that bias: the DC gain in dB,
    the GBW in MHz with a 10 pF load, or the FoM, GBW in MHz × 100 pF / power in mW with a 100 pF load, GBW and FoM
    multiplied by 1e-9 when the DC gain is below 1. [ours] There is no Bayesian sizing, and run.py's operating-region
    warnings are not checked.

    Attributes:
        concurrency: int, circuits simulated at once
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
    REQUIREMENTS_TEMPLATE = inspect.cleandoc("""
        Name the supply source Vdd and the input sources Vinp and Vinn, e.g. circuit.V('dd', 'Vdd', circuit.gnd, 1.2) and circuit.V('inp', 'Vinp', circuit.gnd, 0.6).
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
    CODE_BLOCK = re.compile(r"```.*?\n(.*?)```", re.DOTALL)
    EVALUATE_PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pixi/envs/analogcoder/bin/python")
    EVALUATE_SCRIPT = inspect.cleandoc("""
        import json
        import sys

        def evaluate(code_path, target, analog_coder_dir):
            sys.path[:0] = [f"{analog_coder_dir}/mosfet_model", f"{analog_coder_dir}/optimize"]
            import circuit_optimizer_helper as helper

            def build_circuit():
                namespace = {}
                exec(open(code_path).read(), namespace)
                return namespace["circuit"]

            circuit = build_circuit()
            v_name = helper._find_input_source(circuit)
            assert v_name is not None and "Vinn" in circuit.element_names, "no Vinp and Vinn sources"
            vin = helper.find_dc_operating_point(circuit.simulator(), v_name, circuit)

            circuit = build_circuit()
            for element in circuit.elements:  # run.py's check_function applies a common-mode 1 nV AC input.
                if element.name.startswith("V") and any(str(pin.node).lower() in ("vinp", "vinn") for pin in element.pins):
                    element.dc_value = f"dc {vin} ac 1n"
            namespace = {"circuit": circuit, "simulator": circuit.simulator()}
            exec("from PySpice.Unit import *", namespace)
            try:
                exec(open(f"{analog_coder_dir}/problem_check/Opamp.py").read(), namespace)
            except SystemExit as exit:
                assert exit.code == 0, "function check failed"

            reward, info = helper.evaluate_circuit(helper.set_circuit_bias(build_circuit(), v_name, vin), target)
            assert info and info["gain"] is not None, "evaluation failed"
            return reward

        try:
            print(json.dumps({"reward": evaluate(*sys.argv[1:])}))
        except Exception as exception:
            print(json.dumps({"error": repr(exception)}))
    """)

    def __init__(self, concurrency: int):
        """Reads the task's row of problem_set.tsv into the prompt and target.

        Args:
            concurrency: int, circuits simulated at once
        """
        self.concurrency = concurrency
        with open(f"{self.ANALOG_CODER_DIR}/problem_set.tsv") as f:
            row = next(row for row in csv.DictReader(f, delimiter="\t") if int(row["Id"]) == self.TASK_ID)
        task = row["Circuit"].lower()
        self.target = "gain" if "voltage gain" in task else "fom" if "gbw/power" in task else "gbw" if "gbw" in task else "fom"
        with open(f"{self.ANALOG_CODER_DIR}/prompt_template_optimize.md") as f:
            instruction = f.read().replace("[TASK]", row["Circuit"]).replace("[INPUT]", row["Input"].strip()).replace("[OUTPUT]", row["Output"].strip())
        question, answer, after = instruction.rpartition("## Answer")
        requirements = self.REQUIREMENTS_TEMPLATE.format(description=self.METRICS[self.target][2])
        self.instruction = f"{question.rstrip()}\n\n{requirements}\n\n\n{answer}{after}"

    def prompt(self) -> str:
        """The instruction alone, the prompt of SCS's first generation."""
        return self.instruction

    def prompts_with_rewards(self, responses: list[str], rewards: list[float]) -> str:
        """Every response's code as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its reward in TARGET's unit, numbered from 1 in the given order, for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding code
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        metric_name, unit, _ = self.METRICS[self.target]
        in_contexts = []
        for i, (reward, response) in enumerate(zip(rewards, responses), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric_name=metric_name, metric=reward, unit=unit, code=self.extract_code(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.instruction, item="\n\n\n".join(in_contexts))

    def extract_code(self, response: str) -> str | None:
        """The response's circuit code as run.py's extract_code takes it, from its last code block or from the whole
        response when that is Python defining something; None otherwise."""
        codes = self.CODE_BLOCK.findall(response)
        if codes:
            code = codes[-1]
        else:
            try:
                module = ast.parse(response.strip())
            except SyntaxError:
                return None
            if not any(isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef, ast.ClassDef)) for node in module.body):
                return None
            code = response.strip()
        code = "\n".join(line for line in code.split("\n") if line.strip())
        for line in ["from PySpice.Spice.Netlist import Circuit", "from PySpice.Unit import *"]:
            if line not in code:
                code = f"{line}\n{code}"
        lines = code.split("\n")
        end = next((i + 1 for i, line in enumerate(lines) if "circuit.simulator()" in line), len(lines))
        return "\n".join(lines[:end])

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
        """Simulates the response's circuit with EVALUATE_SCRIPT in a new process of EVALUATE_PYTHON, without the
        caller's LD_LIBRARY_PATH and PYTHONPATH, and returns its TARGET objective.

        Args:
            response: str
            semaphore: asyncio.Semaphore, held during the simulation

        Returns:
            The objective; -inf without code, for an invalid circuit, a nonfinite objective or when any step raises,
            with exceptions printed to stderr.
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
                    result = json.loads(stdout.decode().splitlines()[-1])
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    reward = float(result["reward"])
                except Exception as exception:
                    print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                    return -math.inf
        return reward if math.isfinite(reward) else -math.inf


class AnalogueCircuit54(AnalogueCircuit):
    """Task 54: a multi-stage opamp of the highest DC voltage gain."""

    TASK_ID = 54


class AnalogueCircuit58(AnalogueCircuit):
    """Task 58: a multi-stage opamp of the highest gain-bandwidth product."""

    TASK_ID = 58


class AnalogueCircuit62(AnalogueCircuit):
    """Task 62: a multi-stage opamp of the highest GBW per power."""

    TASK_ID = 62


TASKS_CLS = {
    "openfoam": OpenFOAM,
    "fluidx3d": FluidX3D,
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
