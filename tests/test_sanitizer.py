import argparse
import importlib
import inspect
import os
import subprocess
import sys

import deep_gemm


# Single test template
script_dir = os.path.dirname(os.path.abspath(__file__))
test_template = """
import random
import sys
import torch

# Necessary for `generators.py`
sys.path.append('{script_dir}')

torch.manual_seed(0)
random.seed(0)

from {module_name} import {func_name}
{func_name}()
"""

# Distributed harnesses spawn `torch.multiprocessing` workers or require rank/argparse
# parameters, so the zero-argument template above cannot invoke their entries. Both the
# fork's legacy harness and the upstream 2.9.4 harness are listed: the 2.9.4 integration
# renamed the exclusion instead of keeping both, which made `--funcs all` call the legacy
# entry point with no arguments. Keep them in one list so a rename cannot drop a module.
DISTRIBUTED_TEST_FILES = [
    'test_mega_moe.py', 'test_mega_moe_inference.py',
    'test_mega_moe_training.py', 'test_mega_moe_nvfp4.py',
]
EXCLUDE_FILES = ['test_sanitizer.py', 'generators.py', 'test_locality_domain.py'] + DISTRIBUTED_TEST_FILES


def test_distributed_worker_harnesses_are_excluded() -> None:
    # Regression: every distributed test module must stay out of the zero-argument scan, and
    # each exclusion must still name a real harness (spawn-based or rank/argparse-based).
    for filename in DISTRIBUTED_TEST_FILES:
        assert filename in EXCLUDE_FILES
        path = os.path.join(script_dir, filename)
        assert os.path.isfile(path), f'{filename} is missing; drop the stale exclusion'
        with open(path) as f:
            source = f.read()
        assert 'torch.multiprocessing.spawn' in source, f'{filename} no longer spawns workers'
        assert 'def test(' in source or 'def test_' in source, f'{filename} has no test entry point'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--funcs', type=str, default='all')
    parser.add_argument('--tools', type=str, default='memcheck,synccheck')
    args = parser.parse_args()

    if args.funcs != 'all':
        funcs = []
        for name in [x.strip() for x in args.funcs.split(',')]:
            module_name, func_name = name.split('.')
            funcs.append((module_name, func_name))
    else:
        # Get all test functions except those related to cuBLAS and distributed harnesses
        files = [f for f in os.listdir(script_dir) if f.endswith('.py')]
        exclude_files = EXCLUDE_FILES
        funcs = [
            (module_name, name)
            for module_name in [os.path.splitext(f)[0] for f in files if f not in exclude_files]
            for name, obj in inspect.getmembers(importlib.import_module(module_name))
            if inspect.isfunction(obj) and name.startswith('test') and 'test_filter' not in name
        ]
    tools = [x.strip() for x in args.tools.split(',')]

    env = os.environ.copy()
    env['CUDA_LAUNCH_BLOCKING'] = '1'
    env['DG_JIT_CHECK_NO_SPILLS'] = '1'
    env['DG_USE_NVIDIA_TOOLS'] = '1'
    env['DG_USE_TEMP_CUBLASLT_WORKSPACE'] = '1'  # Avoid holding CUDA tensor that crashes during shutdown
    env['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
    env['TORCH_SHOW_CPP_STACKTRACES'] = '1'

    print(f'Library path: {deep_gemm.__path__}')
    for module_name, func_name in funcs:
        for tool in tools:
            cmd = [
                '/usr/local/cuda/bin/compute-sanitizer',
                f'--tool={tool}',
                '--target-processes=application-only',
                '--destroy-on-device-error=context',
                '--force-blocking-launches',
                '--check-api-memory-access=no',
                '--kernel-name-exclude', 'kns=nvjet',
                'python',
                '-c',
                test_template.format(module_name=module_name, func_name=func_name, script_dir=script_dir)
            ]
            print(f'\n{"=" * 60}')
            print(f'Running {module_name}.{func_name} with compute-sanitizer {tool}')
            result = subprocess.run(cmd, env=env)
            if result.returncode != 0:
                sys.exit(result.returncode)
