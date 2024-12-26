from setuptools import setup, find_packages
import pathlib

here = pathlib.Path(__file__).parent.resolve()
long_description = (here / "README.md").read_text(encoding="utf-8")

# Get the version from randes/_version.py
version_file = (here / "randes" / "_version.py").read_text(encoding="utf-8")
for line in version_file.splitlines():
    if line.startswith("__version__"):
        version = line.split("=")[1].strip().strip("'\"")
        break
else:
    raise RuntimeError("Could not find __version__ in randes/_version.py")

setup(
    name="randes",
    version=version,
    description="A package for compressing and retrieving model state dictionaries using random delta superposition.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Zhou-Hangyu/randes",
    author="Hangyu Zhou",
    author_email="zhybrid1021@gmail.com",
    license="Apache License 2.0",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3 :: Only",
    ],
    keywords="model compression, deep learning, pytorch, random transformations",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.4.0",
        "numpy>=1.26.4",
    ],
    extras_require={
        "dev": ["check-manifest"],
        "test": ["pytest"],
    },
    project_urls={
        "Bug Reports": "https://github.com/Zhou-Hangyu/randes/issues",
        "Source": "https://github.com/Zhou-Hangyu/randes",
    },
)
