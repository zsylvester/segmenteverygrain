.. image:: _static/images/app_icon.png
   :alt: Segment Every Grain app icon
   :width: 200px
   :align: left

segmenteverygrain
=================
`GitHub Repository <https://github.com/zsylvester/segmenteverygrain>`_

``segmenteverygrain`` is a Python package that aims to detect grains (or grain-like objects) in images. 
The goal is to develop a machine learning model that does a reasonably good job at detecting most of the grains in a photo, so that it is 
useful for determining grain size and grain shape, a common task in geomorphology and sedimentary geology. ``segmenteverygrain`` 
relies on `SAM 2.1 <https://github.com/facebookresearch/sam2>`_ (Segment Anything Model 2.1), developed by Meta, 
for getting high-quality outlines of the grains. However, SAM requires prompts for every object detected and, when used in 
'everything' mode, it tends to be slow and results in many overlapping masks and non-grain (background) objects. 
To deal with these issues, 'segmenteverygrain' relies on a Unet-style, patch-based convolutional neural network to create a 
first-pass segmentation which is then used to generate prompts for the SAM-based segmentation. Some of the grains will be missed 
with this approach, but the segmentations that are created tend to be of high quality.

``segmenteverygrain`` also includes a set of functions that make it possible to clean up the segmentation results: delete and
merge objects by clicking on them, and adding grains that were not segmented automatically. The QC-d masks can be saved and
added to a dataset of grain images. These images then can be used to improve the Unet model.

The package includes an ``interactions`` module with the ``GrainPlot`` class for interactive editing of grain segmentations,
and a ``grain_utils`` module for extracting individual grain images, feature extraction using pre-trained CNNs, and clustering
grains for classification tasks.

iPhone, iPad and Mac apps
-------------------------

For those who do not use Python, the same workflow is available as a free native app, *Segment Every Grain*,
for `iPhone and iPad <https://apps.apple.com/us/app/segment-every-grain/id6843790072>`_ (App Store) and for
`Mac <https://apps.apple.com/us/app/segment-every-grain/id6843790072?platform=mac>`_ (Mac App Store).
The apps find the grains in a photo with the same U-Net model and with SAM 2.1, let the result be corrected by hand, and report
the grain size distribution and the shape and orientation of the grains. Both models run on the device, so the apps can be used
in the field without a network connection. Grain outlines are saved in the GeoJSON format of this package, so that a segmentation
started in an app can be continued in Python, and the other way around. The
`user guide <https://zsylvester.github.io/segment-every-grain/>`_ explains how to use the apps.

Contents
--------
.. toctree::
   :maxdepth: 2

   installation
   getting_started
   api_reference
