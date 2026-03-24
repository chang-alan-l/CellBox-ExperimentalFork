import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

# import ``__version__`` from code base
exec(open('cellbox/version.py').read())

setuptools.setup(
    name="cellbox",
    version=__version__,
    author="Bo Yuan, Judy Shen, Augustin Luna",
    author_email="boyuan@g.harvard.edu, c_shen@g.harvard.edu, augustin_luna@hms.harvard.edu",
    description="A machine learning framework with a mathematical core of differential equations to train network models on perturbation-response data",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/dfci/CellBox",
    packages=['cellbox'],
    python_requires='>=3.9',
    install_requires=[
        'jax>=0.4.20',
        'jaxlib>=0.4.20',
        'diffrax>=0.5.0',
        'optax>=0.2.0',
        'numpy>=1.24.0',
        'pandas>=1.5.0',
        'scipy>=1.10.0',
    ],
    tests_require=['pytest', 'pandas', 'numpy', 'scipy'],
    setup_requires=['pytest-runner', "pytest"],
    zip_safe=True,
    keywords='Scientific machine learning, sciML, perturbation biology, interpretability, JAX, diffrax',
    classifiers=[
        "Development Status :: 4 - Beta",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
