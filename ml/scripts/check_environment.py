"""Print the Python, library, GPU and data-folder setup of this machine.

Run from the repository root:

    python -m ml.scripts.check_environment
    python -m ml.scripts.check_environment --json
"""

import argparse
import json

from ml.environment import collect_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    arguments = parser.parse_args()

    environment = collect_environment()
    if arguments.json:
        print(json.dumps(environment, indent=2))
        return

    print(f"Python        : {environment['python']} on {environment['platform']}")
    print(f"CPU cores     : {environment['cpu_count']}")
    print(f"Google Colab  : {'yes' if environment['colab'] else 'no'}")
    print("Packages      :")
    for name, version in environment["packages"].items():
        print(f"  {name:<14}{version or 'NOT INSTALLED'}")

    torch = environment["torch"]
    if not torch["installed"]:
        print("PyTorch       : not installed (needed from Phase 3; see ml/README.md)")
    elif torch["cuda_available"]:
        print(
            f"Device        : cuda - {torch['gpu_name']} ({torch['gpu_memory_gb']} GB), "
            f"CUDA {torch['built_with_cuda']}, cuDNN {torch['cudnn_version']}"
        )
    else:
        print("Device        : cpu (PyTorch found no usable CUDA GPU)")

    print(f"Datasets dir  : {environment['datasets_dir']}")
    print(f"Artifacts dir : {environment['artifacts_dir']}")


if __name__ == "__main__":
    main()
