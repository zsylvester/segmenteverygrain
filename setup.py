import setuptools

long_description = """\
'segmenteverygrain' is a Python package that aims to detect grains (or grain-like objects) in images. 
The goal is to develop an ML model that does a reasonably good job at detecting most of the grains in a photo, 
so that it will be useful for determining grain size and grain shape, a common task in geomorphology and sedimentary geology.
"""

setuptools.setup(
    name="segmenteverygrain",
    version="0.7.0",
    author="Zoltan Sylvester",
    author_email="zoltan.sylvester@beg.utexas.edu",
    description="a SAM-based model for segmenting grains in images of grains",
    keywords = 'sedimentology, geomorphology, grain size, segment anything model',
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/zsylvester/segmenteverygrain",
    python_requires='>=3.10',
    packages=['segmenteverygrain'],
    install_requires=['numpy','matplotlib',
        'scipy','pillow','scikit-image','tqdm','opencv-python',
        'networkx','rasterio','shapely','torch','torchvision','sam2',
        'scikit-learn','rtree','pandas','geopandas'],
    extras_require={'app': ['PySide6']},
    entry_points={'gui_scripts': ['segmenteverygrain-app = segmenteverygrain.app:main']},
    license_files=[],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        'Intended Audience :: Science/Research',
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
)
