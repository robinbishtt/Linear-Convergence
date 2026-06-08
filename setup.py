from setuptools import setup, find_packages

setup(
    name="rcp-chirplet",
    version="1.0.0",
    description="Riemannian Chirplet Pursuit (RCP): A JAX Implementation",
    author="Research Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "jax>=0.4.30",
        "jaxlib>=0.4.30",
        "flax>=0.8.0",
        "optax>=0.2.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pyyaml>=6.0.1",
        "tqdm>=4.66.0",
        "pandas>=2.2.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0", "pytest-cov>=4.0.0"],
    },
)
