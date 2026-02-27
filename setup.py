from setuptools import setup, find_packages

setup(
    name='adlmutilities',
    version='2026.02',
    author='André Da Luz Moreira',
    author_email='andre.luzmoreira@gmail.come',
    description="This project contains a collection of utilities and tools developed by André Da Luz Moreira for various applications The utilities are designed to be modular and reusable, providing efficient solutions for common tasks. With that said, this is far from being a polished and clean library, and it is likely that installing it will add quite a lot of unnecessary dependencies to your environment. You are free to customise it and make it into a less cluttered package.",
    long_description=open('README.md').read(),
    url='https://github.com/deconildo/MyPythonUtilities.git',
    license='Affero-GPL-3.0-or-later',
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "numpy",
        "scipy",
        "pandas",
        "numpy-stl",
        "SimpleITK",
        "pydicom",
        "pyvista",
        "scikit-learn",
        "sympy",
        "screeninfo",
        "tqdm",
        "matplotlib",
        "Pillow",
        "pymeshlab"
    ],
)
