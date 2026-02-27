# My Python Utilities

## Introduction

This project contains a collection of utilities and tools developed by me, André Da Luz Moreira, for various applications.
The utilities are designed to be modular and reusable, providing solutions for several tasks I have encountered throughout the years.

With that said, this is far from being a polished and clean library, and it is likely that installing it will add quite a lot of unnecessary dependencies to your environment.
You are free to customise it and make it into a less cluttered package, or even suggest improvements and ways to make it less of a mess.

Due to the nature of my work, I have come to use these both in a regular Python environment, and within Blender for geometry processing. For this reason, there are instructions on how to install these within the Python environment packaged with Blender. This was tested with a few versions of Blender (between 4.3 and 5.0), but might completely break on others.


## Project status

In development. Forever.

## Dependencies and installation

The only method of installation **at the moment** is with a very basic `setup.py` script.
You may install in an environment using `pip` with:

```sh
pip install <path-to-repo-folder>
```

Here's a copy and past series of commands:

```sh
# Clone
git clone https://github.com/deconildo/MyPythonUtilities.git ADLM_Utilities
# Install
cd ADLM_Utilities
pip install .
```

The currently included list of dependencies is very basic, with no version specification.

A more detailed installation with a proper `pyproject.toml` and building files as `C` code using `cython` exists, but has not yet been merged here.

It will come soon.

## Installation in Blender

The easiest way to add this repository to Blender is by utilising its bundled Python executable for installation.
The example below uses Blender `4.3.2`, which has been the platform I used the most.
This method has been tested in Linux installations of Blender, and another method, to be added later, was used for Mac installations.

**Replace `<path-to-repo-folder>` below to the location where this repository was cloned.**

- Download and decompress Blender install:

  - Specify the desired version ($\geq 4.3$ and $\lt5.1$)
  ```sh
  # Choose a Blender version
  blender_version="4.3.2"
  ```

  - Process this input
  ```sh
  # Main version, file name and full url
  main_version=$(echo "$blender_version" | cut -d. -f1-2) # 4.3
  file_name="blender-${version}-linux-x64.tar.xz"
  url_path="https://download.blender.org/release/Blender${main_version}/${file_name}"
  ```

  - Get the file
  ```sh
  # Download
  wget -q "${url_path}$" -O blender-${version}.tar.xz
  ```
  and expand
  ```sh
  # Expand
  tar -xf blender-${version}.tar.xz
  ```

- Install in Blender:

```sh
# Upgrade pip and install adlmutilities
blender-4.3.2/4.3/python/bin/python3.11 -m pip install --upgrade pip
blender-4.3.2/4.3/python/bin/python3.11 -m pip install <path-to-repo-folder>
```


## Repository structure
<details>
  <summary>EXPAND FOR FOLDER STRUCTURE</summary>

```
root
├── examples/
│   ├── Make3Cview.ipynb*
│   ├── SortAndMakeMhd.ipynb*
│   └── SortDicomData.ipynb*
├── src/
│   └── adlmutilities/
│       ├── blenderUtils.py
│       ├── CfdDataReader.py
│       ├── DicomCfdInterpolator.py
│       ├── DicomDataObject.py
│       ├── dicomUtils.py
│       ├── exceptions.py
│       ├── fileWriters.py
│       ├── fourierUtilities.py
│       ├── imageSegmentation.py
│       ├── __init__.py
│       ├── jsonUtils.py
│       ├── linAlg.py
│       ├── misc.py
│       ├── MultiframeDicomReader.py
│       ├── paraviewUtils.py
│       ├── plottingTools.py
│       ├── smoothn.py*
│       ├── stats.py
│       └── stlTools.py
├── .gitignore
├── LICENSE
├── README.md
└── setup.py
```

</details>

## Third party inclusion

The file `src/adlmutilities/smoothn.py` has been copied AS IS from the OpenPIV Python repository (except for
an initial statement I added, similar to this one):

  https://github.com/OpenPIV/openpiv-python

I would like to thank D. Garcia, Prof. Lewis and the OpenPIV authors for their
contributions to open source software (with tools I have used extensively
in the past years).

The following is a copy of the copyright notes pertaining to `smoothn` in
the OpenPIV repository:

*Copyright statement: smoothn.py is a Python version of smoothn.m originally
created by D. Garcia [https://de.mathworks.com/matlabcentral/fileexchange/25634-smoothn],
written by Prof. Lewis and available on Github
[https://github.com/profLewis/geogg122/blob/master/Chapter5_Interpolation/python/smoothn.py].
We include a version of it in the openpiv folder for convenience and
preservation. We are thankful to the original authors for releasing their
work as an open source. OpenPIV license does not relate to this code.
Please communicate with the authors regarding their license.*


## License

Everything found here, except where explicitly stated otherwise, is free
software: you can redistribute it and/or modify it under the terms of the
GNU Affero General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.
See the file LICENSE in this directory or
[http://www.gnu.org/licenses/](http://www.gnu.org/licenses), for a
description of the GNU Affero General Public License terms under which you
may redistribute files.

## Author:

André Da Luz Moreira

andre.luzmoreira@gmail.com

## Acknowledgments:

In the years I worked at Linköping University, I have received support from many of my colleagues, and lots of what is included here is a result of conversations and feedback from these people.
I would like to especially thank Federica Viola for the many times I could count on her during my years at LiU, so I could make some sense of an endless stream of DICOM files.
I would also like to thank Kajsa Tunedal for the help she gave me in setting up a bunch of minimisation schemes (most of which are not even in this package, sadly).

Copyright 2026, André Da Luz Moreira
