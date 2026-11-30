"""CITADEL-DoH packaging metadata.

Installs the ``src`` tree as the importable package ``citadel_doh`` while
preserving the on-disk layout used throughout the paper's experiments.
"""

from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent
LONG_DESC = (ROOT / "README.md").read_text(encoding="utf-8")
REQS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="citadel-doh",
    version="1.0.0",
    author="Basharat Ali, Guihai Chen",
    author_email="basharatali@smail.nju.edu.cn",
    description="Quantum-Enhanced Autonomous DNS over HTTPS Security (CITADEL-DoH)",
    long_description=LONG_DESC,
    long_description_content_type="text/markdown",
    url="https://github.com/<your-org>/CITADEL-DoH",
    license="MIT",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=REQS,
    extras_require={
        "dev": [
            "black>=21.0",
            "flake8>=3.9",
            "isort>=5.9",
            "mypy>=0.910",
        ],
        "gpu": ["torch>=1.10.0"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Telecommunications Industry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Internet :: Name Service (DNS)",
        "Topic :: Security :: Cryptography",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={
        "console_scripts": [
            "citadel-benchmark=experiments.run_benchmark:main",
            "citadel-ablation=experiments.ablation_study:main",
        ]
    },
    include_package_data=True,
    zip_safe=False,
)
