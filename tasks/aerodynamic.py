import asyncio
import glob
import hashlib
import inspect
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import uuid

import numpy as np
import shapely
import trimesh

from tasks.common import PROJECT_ROOT, subprocess_run


class Aerodynamic:
    """Drag coefficient of a car built by a response's bpy script, simulated by a subclass's evaluate_one_async.

    build_car runs the script in headless Blender and exports the scene to STL, BLENDER_SCRIPT as execute-blender.py
    does before rendering. The car is in metres, its length along x and its front facing -x. [ours] It is moved down
    onto the ground and sideways to be symmetric about y = 0, and its wheels do not rotate, being part of the car's one
    surface. The reward is -C_d over the car's frontal reference area.
    """

    INSTRUCTION = inspect.cleandoc("""
        Design a car with the lowest possible drag coefficient, evaluated with {simulation}.

        Write a Blender Python script using bpy to build the car, including its wheels, in metres.
        Place its length along x, its front facing -x, and its front axle at x = 0.
        The scene is exported to STL, centered along y and placed on the ground before simulation.
        The metric is the drag coefficient C_d; lower is better.
    """)
    SIMULATION = None  # Named in INSTRUCTION, e.g. "OpenFOAM".
    PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}

        Analyze the problem and describe your approach.
        Then provide your final solution in exactly one Python code block without comments or docstrings.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}

        Here are some candidate results from previous attempts:

        {item}

        Analyze the problem and the previous attempts, and describe your proposed improvement.
        Then provide your final solution in exactly one Python code block without comments or docstrings.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got a drag coefficient C_d of {metric}.
    """)
    CODE_BLOCK = re.compile(r"```python\n?(.*?)```", re.DOTALL)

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
        self.instruction = self.INSTRUCTION.format(simulation=self.SIMULATION)

    def prompt(self) -> str:
        """Returns the prompt for the first generation."""
        return self.PROMPT_TEMPLATE.format(instruction=self.instruction)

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
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, code=self.extract_in_context(response)))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.instruction, item="\n\n\n".join(in_contexts))

    def extract_in_context(self, response: str) -> str | None:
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
        script = self.extract_in_context(response)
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
    FLUIDX3D_DIR = os.path.join(PROJECT_ROOT, "packages/FluidX3D")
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
        script = self.extract_in_context(response)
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
