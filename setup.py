"""
Setup script for LaneLM++
"""

from setuptools import setup, find_packages
import os

# Read README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="lanelmpp",
    version="1.0.0",
    author="Lane Detection Research Team",
    author_email="your.email@example.com",
    description="LaneLM++: Enhanced Promptable Lane Detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/lanelmpp",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "pytest-cov>=2.12.0",
            "black>=21.7b0",
            "flake8>=3.9.0",
            "isort>=5.9.0",
        ],
        "docs": [
            "sphinx>=4.2.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
        "vit": [
            "timm>=0.6.0",
        ],
        "all": [
            "pytest>=6.2.0",
            "pytest-cov>=2.12.0",
            "black>=21.7b0",
            "flake8>=3.9.0",
            "isort>=5.9.0",
            "sphinx>=4.2.0",
            "sphinx-rtd-theme>=1.0.0",
            "timm>=0.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "lanelmpp-train=lanelmpp.scripts.train:main",
            "lanelmpp-eval=lanelmpp.scripts.evaluate:main",
            "lanelmpp-demo=lanelmpp.scripts.demo:main",
        ],
    },
    include_package_data=True,
    package_data={
        "lanelmpp": [
            "configs/*.yaml",
            "configs/*.json",
            "data/**/*",
        ],
    },
    zip_safe=False,
)