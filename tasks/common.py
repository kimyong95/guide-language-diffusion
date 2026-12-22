import ast
import asyncio
import importlib.util
import os
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
