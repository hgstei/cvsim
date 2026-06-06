from setuptools import setup, find_packages

setup(
    name="cvsim",
    version="0.1.0",
    description="Fast 1-D finite-difference cyclic voltammetry simulator",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Hans-Georg Steinrück",
    author_email="hansgeorgsteinrueck@gmail.com",
    url="https://github.com/hgstei/cvsim",
    license="MIT",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "lmfit",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)
