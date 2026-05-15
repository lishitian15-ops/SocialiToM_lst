from setuptools import setup, find_packages

setup(
    name="social-tom",
    version="0.1.0",
    description="Social Theory-of-Mind story generation with deterministic belief tracking",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "openai>=1.0.0",
        "pydantic>=2.0.0",
        "datasets>=2.0.0",
    ],
)
