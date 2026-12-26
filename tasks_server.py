"""Evaluate LLM responses for multiple runs, each evaluation on its own CPU core.

    python tasks_server.py --port 30000

/evaluate returns the rewards of a task's responses, /queue_size the number of evaluations running and waiting, and
/stop stops the server once its evaluations finish, /ready answering 503 meanwhile.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"  # Read when NumPy and torch are imported, here and in the evaluations' processes.

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import shlex
import subprocess
import tempfile
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
import torch
import uvicorn

import tasks

GPU_TASKS = (tasks.FluidX3D, tasks.Story, tasks.CrystalStructurePrediction)


def setup_mps():
    """Starts a private MPS daemon on the visible GPUs and makes this process and its children its clients, so
    they share each GPU, as exclusive-process compute mode requires.

    The daemon is started with the caller's CUDA_VISIBLE_DEVICES and serves only those GPUs, which its clients
    number from 0, so CUDA_VISIBLE_DEVICES is then renumbered 0, ..., n - 1 for its n GPUs, or left unset. CUDA
    must not be initialized yet, as it reads CUDA_VISIBLE_DEVICES once per process. The daemon quits within seconds of
    this process's exit, however it exits. Without a GPU, nothing is started.
    """
    if torch.cuda.device_count() == 0:
        return
    assert ctypes.CDLL("libcuda.so.1").cuDeviceGetCount(ctypes.byref(ctypes.c_int())) == 3, "CUDA is already initialized"  # 3 is CUDA_ERROR_NOT_INITIALIZED, returned until cuInit.
    pipe_directory = tempfile.mkdtemp(prefix="mps-pipe-", dir="/tmp")  # A socket path must fit in 108 characters.
    log_directory = tempfile.mkdtemp(prefix="mps-log-", dir="/tmp")
    os.environ.update(CUDA_MPS_PIPE_DIRECTORY=pipe_directory, CUDA_MPS_LOG_DIRECTORY=log_directory)
    subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True)
    # A watchdog, as atexit misses SIGKILL. setsid -f keeps a Ctrl+C from reaching it.
    stop_mps = f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 3; done; echo 'quit -t 10' | nvidia-cuda-mps-control; rm -rf {shlex.quote(pipe_directory)} {shlex.quote(log_directory)}"
    subprocess.run(["setsid", "-f", "bash", "-c", stop_mps], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(torch.cuda.device_count()))


class TasksServer:
    """An HTTP server evaluating responses on num_cores threads, each pinned to its own CPU core.

    The processes a thread starts inherit its core, so each evaluation uses one core. Evaluations beyond num_cores wait
    in the order they arrived. A task is constructed at its first request and kept.

    Attributes:
        queue_size: int, evaluations running and waiting
        is_stopping: bool, whether /stop was requested
    """

    def __init__(self, host: str, port: int, num_cores: int, gpu_concurrency: int):
        """
        Args:
            host: str
            port: int
            num_cores: int, CPU cores to evaluate on, the last of those this process may use
            gpu_concurrency: int, evaluations at once of each of GPU_TASKS, on each GPU it uses
        """
        self.num_cores = num_cores
        self.gpu_concurrency = gpu_concurrency
        cores = sorted(os.sched_getaffinity(0))[-num_cores:]
        self.pool = ThreadPoolExecutor(num_cores, initializer=lambda: os.sched_setaffinity(0, {cores.pop()}))
        self.task_names = [name for name, cls in tasks.TASKS_CLS.items() if torch.cuda.device_count() or not issubclass(cls, GPU_TASKS)]
        self.all_tasks: dict[str, asyncio.Task] = {}
        self.queue_size = 0
        self.is_stopping = False

        app = FastAPI()
        app.post("/evaluate")(self.evaluate)
        app.get("/queue_size")(self.get_queue_size)
        app.get("/ready")(self.ready)
        app.get("/model_info")(self.model_info)
        app.post("/stop")(self.stop)
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, access_log=False))

    async def evaluate(self, task_name: Annotated[str, Body()], responses: Annotated[list[str], Body()]) -> list[float | None]:
        """Returns each response's reward, higher is better; None for -inf, which JSON cannot hold."""
        await self.ready()
        self.queue_size += len(responses)
        rewards = await asyncio.gather(*(self.evaluate_one(task_name, response) for response in responses))
        return [reward if math.isfinite(reward) else None for reward in rewards]

    async def evaluate_one(self, task_name: str, response: str) -> float:
        """Returns the response's reward, waiting for a free core."""
        try:
            task, semaphore = await self.get_task(task_name)
            async with semaphore:
                [reward] = await asyncio.get_running_loop().run_in_executor(self.pool, task.evaluate, [response])
            return reward
        finally:
            self.queue_size -= 1
            self.exit_if_done()

    def get_task(self, task_name: str) -> asyncio.Task:
        """The load_task of task_name, started at its first use and again after a failure."""
        loading = self.all_tasks.get(task_name)
        if loading is None or (loading.done() and loading.exception()):
            loading = self.all_tasks[task_name] = asyncio.create_task(self.load_task(task_name))
        return loading

    async def load_task(self, task_name: str) -> tuple[object, asyncio.Semaphore]:
        """Constructs a task without blocking the server.

        Returns:
            The task and the semaphore of its evaluations at once.
        """
        cls = tasks.TASKS_CLS[task_name.split("[")[0]]
        if issubclass(cls, tasks.CrystalStructurePrediction):   # each gpu run [gpu_concurrency] number of evaluations in parallel
            concurrency = self.gpu_concurrency * torch.cuda.device_count()
        elif issubclass(cls, GPU_TASKS):
            concurrency = self.gpu_concurrency
        else:
            concurrency = self.num_cores
        task = await asyncio.to_thread(tasks.get_reward_fn, task_name, concurrency=concurrency)
        return task, asyncio.Semaphore(concurrency)

    async def get_queue_size(self) -> dict:
        """Returns the number of evaluations running and waiting, and the names of the tasks this server evaluates."""
        return {"queue_size": self.queue_size, "task_names": self.task_names}

    async def ready(self) -> None:
        """Answers 503 once /stop was requested."""
        if self.is_stopping:
            raise HTTPException(503, "The server is stopping")

    async def model_info(self) -> dict:
        """Tells the SGLang clients, which find this server under the same Tailscale tag, that it serves no model."""
        return {"served_model_name": None}

    async def stop(self) -> None:
        """Makes /ready and /evaluate answer 503, then stops the server once its evaluations finish."""
        self.is_stopping = True
        self.exit_if_done()

    def exit_if_done(self):
        """Stops the server if /stop was requested and no evaluation is left; uvicorn still sends the last responses."""
        if self.is_stopping and self.queue_size == 0:
            self.server.should_exit = True

    def run(self):
        """Serves until stopped."""
        self.server.run()


def main():
    num_cores = len(os.sched_getaffinity(0))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--reserved-cores", type=int, default=min(max(math.ceil(0.1 * num_cores), 4), 8), help="CPU cores left free of evaluations (default: 10%%, at least 4 and at most 8)")
    parser.add_argument("--gpu-concurrency", type=int, default=8, help="Evaluations at once of each GPU task, on each GPU it uses (default: 8)")
    args = parser.parse_args()

    setup_mps()
    TasksServer(args.host, args.port, num_cores - args.reserved_cores, args.gpu_concurrency).run()


if __name__ == "__main__":
    main()
