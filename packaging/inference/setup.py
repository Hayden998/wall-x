"""Build the inference wheel without compiling Wall-X CUDA extensions.

Run from the repository root: python packaging/inference/setup.py bdist_wheel
"""

import os
from pathlib import Path

from setuptools import Distribution, find_packages, setup

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
include_cuda = os.environ.get("WALLX_INCLUDE_CUDA_BINARIES") == "1"
if include_cuda:
    binaries = list((ROOT / "wall_x/model/core/ops").glob("_cuda_ext*_bin*.so"))
    if len(binaries) != 2:
        raise RuntimeError(
            "Build the two optional Wall-X CUDA extensions before bundling them"
        )


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return include_cuda


setup(
    name="wallx-infer",
    version="0.1.0",
    description="Validated Wall-X Cerebellum dual-head inference runtime",
    python_requires=">=3.10",
    packages=find_packages(
        include=("wallx_infer", "wallx_infer.*", "wall_x", "wall_x.*"),
        exclude=("wall_x.trainer", "wall_x.trainer.*"),
    ),
    package_data={
        "": ["*.json", "*.yml", "*.yaml", "*.jinja", "data/*.json"],
        "wall_x.model.core.ops": ["_cuda_ext*_bin*.so"] if include_cuda else [],
    },
    include_package_data=False,
    distclass=BinaryDistribution,
    install_requires=[
        "torch==2.10.0",
        "torchvision==0.25.0",
        "transformers==5.2.0",
        "numpy>=1.26,<2",
        "scipy==1.15.3",
        "safetensors>=0.8,<0.9",
        "Pillow>=10,<12",
        "opencv-python-headless>=4.11,<4.12",
        "PyYAML>=6",
        "qwen-vl-utils==0.0.11",
        "einops>=0.7,<0.9",
        "torchdiffeq==0.2.5",
        "websockets>=13,<16",
        "msgpack>=1,<2",
        "msgpack-numpy>=0.4.8,<0.5",
        "pydantic>=2.5,<3",
        "numpydantic>=1.8,<2",
        "tqdm>=4.67,<5",
        "flash-linear-attention==0.5.2",
    ],
    extras_require={"cuda": ["causal-conv1d==1.6.2.post1", "flash-attn==2.8.3"]},
    entry_points={
        "console_scripts": [
            "wallx-infer=wallx_infer.__main__:main",
            "wallx-export-bundle=wall_x.inference.cerebellum.bundle:main",
        ]
    },
)
