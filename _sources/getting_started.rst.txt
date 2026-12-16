Getting started
---------------

.. toctree::
   :caption: Getting started

The best way to use the `segmenteverygrain` package is to run the `Segment_every_grain.ipynb <https://github.com/zsylvester/segmenteverygrain/blob/main/notebooks/Segment_every_grain.ipynb>`_ notebook.

The notebook goes through the steps of loading the models, running the segmentation, interactively updating the result, and saving the grain data and the mask. The text below summarizes the steps that you need to take to run the segmentation.

Loading the models
~~~~~~~~~~~~~~~~~~

The U-Net model is a PyTorch model saved in the 'seg_model_smooth_labels.pt' file. Load it with ``load_unet``, which places it on the GPU (CUDA or Apple-Silicon MPS) when one is available and on the CPU otherwise:

.. code-block:: python

   import segmenteverygrain as seg
   model = seg.load_unet("seg_model_smooth_labels.pt")

.. note::

   The U-Net model outputs raw logits (pre-softmax). Softmax is applied
   automatically at inference time in ``predict_image_tile``.

.. note::

   **Converting a Keras model.** Earlier versions of ``segmenteverygrain`` used a
   Keras U-Net saved as a ``.keras`` file. If you have a custom or fine-tuned Keras
   model, convert it once (this requires ``keras`` and ``tensorflow`` to be installed)
   and use the resulting ``.pt`` file from then on:

   .. code-block:: python

      seg.convert_keras_model("my_model.keras", "my_model.pt")
      model = seg.load_unet("my_model.pt")

   Keras models from any previous version can be converted, including those trained
   with v0.3.0 or earlier that have the softmax built into the model (the converter
   verifies the outputs accordingly). Passing a Keras model directly to the
   segmentation functions still works for now but is deprecated.

The SAM 2.1 model can be downloaded from this `link <https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt>`_. You can also download it programmatically:

.. code-block:: python

   import os
   import urllib.request

   if not os.path.exists("./models/sam2.1_hiera_large.pt"):
       url = "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt"
       urllib.request.urlretrieve(url, "./models/sam2.1_hiera_large.pt")

Running the segmentation
~~~~~~~~~~~~~~~~~~~~~~~~

The recommended way of running the segmentation is the ``predict_large_image``
function, which is what the ``Segment_every_grain.ipynb`` notebook uses by
default. Despite its name, it works well on images of any size: it splits the
image into overlapping patches (a single patch for small images), runs the
U-Net prediction and the SAM segmentation on each patch, and blends the
results. It is described in the :ref:`Large image processing` section below.

The functions in this section and the next two expose the individual steps of
the pipeline — running them one by one is useful for understanding the
workflow and for QC-ing the intermediate U-Net output, especially when working
with a new image type.

To run the U-Net segmentation on an image and label the grains in the U-Net output:

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt

   # Load your image (as an RGB numpy array)
   fname = "path/to/your/image.jpg"
   image = np.array(seg.load_img(fname))
   
   # Run U-Net prediction
   image_pred = seg.predict_image(image, model, I=256)
   labels, coords = seg.label_grains(image, image_pred, dbs_max_dist=20.0)
    
The input image should not be much larger than ~2000x3000 pixels, in part to avoid long running times; it is supposed to be a numpy array with 3 channels (RGB).
Grains should be well defined in the image and not too small (e.g., only a few pixels in size).

Quality control of U-Net prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The U-Net prediction should be QC-d before running the SAM segmentation:

.. code-block:: python

   plt.figure(figsize=(15,10))
   plt.imshow(image_pred)
   plt.scatter(np.array(coords)[:,0], np.array(coords)[:,1], c='k')
   plt.xticks([])
   plt.yticks([])

The black dots in the figure represent the SAM prompts that will be used for grain segmentation. If the U-Net segmentation is of low quality, the model can be taught the image from a few corrected areas (see :ref:`Learning from finished areas of an image`), or finetuned on new training data using the steps outlined :ref:`below<Finetuning the U-Net model>`.

SAM segmentation
~~~~~~~~~~~~~~~~

Here is an example showing how to run the SAM segmentation on an image, using the outputs from the U-Net model:

.. code-block:: python

   import torch
   from sam2.build_sam import build_sam2
   # Auto-detect device: CUDA for NVIDIA, MPS for Apple Silicon, CPU as fallback
   device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
   sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt", device=device) # load the SAM 2.1 model
   all_grains, labels, mask_all, grain_data, fig, ax = seg.sam_segmentation(sam, image, image_pred, coords, labels, min_area=400.0, plot_image=True, remove_edge_grains=False, remove_large_objects=False)

The ``all_grains`` list contains shapely polygons of the grains detected in the image. ``labels`` is an image that contains the labels of the grains. 
``grain_data`` is a pandas dataframe with a number of grain parameters.

Interactive editing of results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After the initial segmentation, you can interactively edit the results using the ``GrainPlot`` class from the ``interactions`` module. This provides a modern, interactive interface for deleting, merging, and adding grains.

First, convert the polygons to ``Grain`` objects and set up the SAM predictor:

.. code-block:: python

   import segmenteverygrain.interactions as si
   from sam2.sam2_image_predictor import SAM2ImagePredictor
   from tqdm import tqdm

   # Convert polygons to Grain objects
   grains = si.polygons_to_grains(all_grains, image=image)
   for g in tqdm(grains, desc='Measuring detected grains'):
       g.measure()

   # Set up SAM 2.1 predictor for adding new grains
   predictor = SAM2ImagePredictor(sam)

Then create the interactive plot:

.. code-block:: python

   plot = si.GrainPlot(
       grains,
       image=image,
       predictor=predictor,
       blit=True,                      # Use blitting for faster rendering
       color_palette='tab20b',         # Matplotlib colormap for grain colors
       figsize=(12, 8),                # Figure size in inches
       scale_m=500*1e-6,               # Length of scale bar in meters (for unit conversion)
       px_per_m=1.0,                   # Pixels per meter (will be updated if scale bar is drawn)
       color_by=None,                  # Grain property to color the grains by (see below)
       prompt_window=2000,             # Side of the image window given to SAM around a prompt (pixels)
   )
   plot.activate()

When a new grain is created, SAM is given a square window of the image around the prompts, ``prompt_window`` pixels on a side, rather than the whole image.
SAM scales its input to 1024 x 1024 pixels, so on a large image (or a long and narrow one, such as a core scan) the outlines obtained from the whole image are coarse.
The window is kept as long as the prompts stay well inside it, so that only the first click in a new part of the image has to wait for the SAM image encoder.
An image that fits in one window is used whole. It is not necessary to call ``predictor.set_image(image)`` before creating the plot; if it has been called on an image that fits in one window, that embedding is used.
The windowing is done by the ``ClickPrompter`` class, which can also be used on its own:

.. code-block:: python

   prompter = si.ClickPrompter(predictor, image, window_size=2000)
   x, y = prompter.predict(points=[(2500, 1200)], point_labels=[True])  # outline in image coordinates

By default each grain has a color of its own, sampled at random from ``color_palette``. With ``color_by``, the grains are colored by one of the columns of the grain summary instead:

.. code-block:: python

   plot = si.GrainPlot(grains, image=image, predictor=predictor, color_by='major_axis_length')
   plot.activate()

   plot.set_color_by('roundness')            # change the coloring of an open plot
   plot.set_color_by('major_axis_bearing')   # direction of the major axis
   plot.set_color_by(None)                   # back to one color per grain

Sizes (``area``, ``major_axis_length``, ``minor_axis_length``, ``perimeter``) are placed on a logarithmic scale and other properties (e.g., ``sphericity``, ``solidity``, ``roundness``, ``axis_ratio``) on a linear one.
The two ends of the colors are the 2nd and 98th percentiles of the grains, so that a few unusually small or large grains do not use up the colors; grains beyond these values take the end colors.
Directions (``major_axis_bearing``, ``orientation``) are colored with a cyclic colormap, and only for grains whose major axis is at least 1.2 times the minor axis.
Grains for which the property is not available (e.g., the roundness of grains less than 100 pixels across) are gray. A legend is drawn in the lower left corner of the plot.
The default colormaps are 'viridis' and, for directions, 'hsv'; any other matplotlib colormap can be given as ``color_palette``.

Interactive controls (also shown in the figure title bar):

**Mouse controls:**

* **Left-click on existing grain**: Select/unselect the grain
* **Left-click in grain-free area**: Place foreground prompt for instant grain creation (auto-create)
* **Alt + Left-click**: Place foreground prompt for multi-prompt grain creation (hold Alt, click multiple times, release Alt to create)
* **Alt + Right-click**: Place background prompt for multi-prompt creation
* **Shift + Left-drag**: Draw a scale bar line (red line) for unit conversion
* **Middle-click** or **Shift + Left-click on grain**: Show grain measurement info

**Keyboard controls:**

* **d** or **Delete**: Delete selected (highlighted) grains
* **m**: Merge selected grains (must be touching)
* **z**: Undo (delete the most recently created grain)
* **Ctrl** (hold): Temporarily hide all grain masks
* **Esc**: Remove all prompts and unselect all grains
* **c**: Create grain from existing prompts (alternative to auto-create)
* **h** (hold): Show the coverage mask (unsegmented areas in red)
* **a**: Mark the part of the image in view as a finished area (see :ref:`Learning from finished areas of an image`)
* **Shift + a**: Remove the last finished area

After editing, retrieve the updated grains and deactivate the interactive features:

.. code-block:: python

   grains = plot.get_grains()  # Get the edited list of grains
   plot.deactivate()           # Turn off interactive features

   # Optionally draw the major and minor axes on each grain
   plot.draw_axes()

Scale bar and unit conversion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To convert measurements from pixels to real-world units, you can either:

1. **Specify the scale when creating the plot** using the ``px_per_m`` parameter (pixels per meter).

2. **Draw a scale bar interactively**: Hold ``Shift`` and drag the mouse to draw a line on a known reference object. The ``scale_m`` parameter specifies the real-world length of this reference object in meters.

After drawing a scale bar, the pixel-to-meter conversion is automatically updated:

.. code-block:: python

   # Retrieve the scale after drawing a scale bar
   px_per_m = plot.px_per_m

Grain size analysis
~~~~~~~~~~~~~~~~~~~

Generate a summary dataframe and histogram of grain measurements:

.. code-block:: python

   # Get summary dataframe with all grain measurements
   summary = si.get_summary(grains, px_per_m=plot.px_per_m)

   # Create histogram of major and minor axis lengths
   hist = seg.plot_histogram_of_axis_lengths(
       summary['major_axis_length'] * 1000,  # Convert to mm
       summary['minor_axis_length'] * 1000,
       binsize=0.25
   )

Grain shape and orientation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

In addition to the area, the perimeter, and the axes of the best-fit ellipse,
the summary dataframe contains the following columns, which are the same as
those written by the SegmentEveryGrain macOS and iOS apps:

* ``major_axis_bearing``: direction of the major axis in degrees, from 0 to
  180, clockwise from the top of the image. (The ``orientation`` column is the
  same angle as defined by scikit-image: in radians, counterclockwise from the
  vertical axis of the image.)
* ``axis_ratio``: minor axis length over major axis length.
* ``sphericity``: inscribed circle sphericity of Riley (1941), the square root
  of the diameter of the largest inscribed circle over the diameter of the
  smallest circumscribed circle.
* ``solidity``: area of the grain over the area of its convex hull.
* ``roundness``: roundness of Wadell (1932), the mean radius of the circles
  fitted to the corners of the outline over the radius of the largest
  inscribed circle, computed following Zheng and Hryciw (2015) and corrected
  to the scale of the chart of Krumbein (1941). It is only computed for grains
  that are at least 100 pixels across (``NaN`` otherwise): the corners of
  smaller grains are only a few pixels in size.

The last three are measured on the grain outlines when the summary is created,
which takes a few milliseconds per grain; use ``si.get_summary(grains,
px_per_m, shape=False)`` to leave them out. A single outline can be measured
with ``seg.measure_shape``, which also returns the inscribed circle and the
circles fitted to the corners.

The major axes of the grains are axial data (an axis has no head or tail), so
their mean direction is computed from the doubled angles. The function
``orientation_statistics`` returns the mean direction, the alignment (mean
resultant length, between 0 and 1), and the *p*-value of the Rayleigh test of
uniformity; grains with a ratio of major to minor axis lower than
``min_elongation`` are left out, as they are too equant to have a direction:

.. code-block:: python

   stats = seg.orientation_statistics(
       summary['orientation'],
       summary['major_axis_length'],
       summary['minor_axis_length'],
       weights=None,        # or summary['area'] for area weighting
       min_elongation=1.2
   )
   print(stats.mean_direction, stats.alignment, stats.p_value)

   # Rose diagram of the major axes (0 degrees is the top of the image)
   ax = seg.plot_rose_diagram(stats)

In the rose diagram the area of each wedge is proportional to the share of the
grains in that range of directions, and the mean direction is drawn if the
Rayleigh test indicates a preferred direction (*p* < 0.05).

Area-weighted grain size distributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Counting grains in an image produces a *number-weighted* distribution: every
grain contributes equally, no matter how small. Field and laboratory methods
such as sieving, point counting, and Wolman pebble counts instead sample
grains roughly in proportion to their size, so their distributions are
coarser than a per-grain count of the same sediment. To make image-based
results comparable with these methods, the grain size distribution can be
weighted by grain area.

As of v0.5.0, area weighting uses explicit weights: each grain's area is used
directly as its weight when building histograms, cumulative distributions,
and percentiles. Earlier versions approximated this by replicating each grain
size in proportion to its area; because the replication count was truncated
to an integer, grains smaller than half the mean area were dropped entirely,
which biased the statistics coarse. The old
``get_area_weighted_distribution`` function is therefore deprecated (it still
works, but emits a ``DeprecationWarning``), and area-weighted results
computed with v0.5.0 or later will differ somewhat from earlier ones — the
fine tail of the distribution is now fully represented.

To plot an area-weighted histogram, pass the grain areas to
``plot_histogram_of_axis_lengths``:

.. code-block:: python

   # Area-weighted histogram (axis lengths in mm, areas in mm^2)
   fig, ax = seg.plot_histogram_of_axis_lengths(
       summary['major_axis_length'] * 1000,  # m to mm
       summary['minor_axis_length'] * 1000,
       area=summary['area'] * 1e6,           # m^2 to mm^2
       binsize=0.25,
   )

When ``area`` is provided, the y axis is labeled 'area-weighted count'. The
weights are normalized so that they sum to the number of grains; this keeps
the bar heights on a count-like scale and makes them independent of the units
the areas are given in. Omit ``area`` for an ordinary count-based histogram.

The ``get_histogram`` and ``save_histogram`` functions of the
``interactions`` module are area-weighted by default (as long as the summary
dataframe has an 'area' column); pass ``area_weighted=False`` for a
count-based histogram.

For statistics computed directly from the data, without binning, two
functions accept an optional ``weights`` argument:

- ``weighted_ecdf(values, weights=None)`` returns the sorted values together
  with the cumulative and exceedance fractions of the total weight, i.e. a
  weighted empirical cumulative distribution function.
- ``weighted_percentile(values, percentiles, weights=None)`` computes
  weighted percentiles, such as the D50 or D84 of an area-weighted
  distribution. It uses the midpoint convention, so with equal weights the
  results are very close to ``numpy.percentile``.

.. code-block:: python

   major_mm = summary['major_axis_length'] * 1000  # m to mm
   areas = summary['area'] * 1e6                   # m^2 to mm^2

   # Area-weighted cumulative distribution
   sizes, cdf, exceedance = seg.weighted_ecdf(major_mm, weights=areas)
   plt.figure()
   plt.plot(sizes, cdf)
   plt.xscale('log')
   plt.xlabel('major axis length (mm)')
   plt.ylabel('cumulative fraction (area-weighted)')

   # Area-weighted percentiles
   d16, d50, d84 = seg.weighted_percentile(major_mm, [16, 50, 84], weights=areas)

With ``weights=None``, both functions fall back to ordinary count-based
statistics, so the same code can be used for weighted and unweighted
analyses.

Saving results
~~~~~~~~~~~~~~

The ``interactions`` module provides convenient functions for saving all results:

.. code-block:: python

   out_fn = "./examples/output/my_image"  # Base filename (without extension)

   # Save grain shapes as GeoJSON
   si.save_grains(out_fn + '_grains.geojson', grains)

   # Save the plot with grain overlays
   plot.savefig(out_fn + '_grains.jpg')

   # Save grain measurements as CSV
   summary = si.save_summary(out_fn + '_summary.csv', grains, px_per_m=plot.px_per_m)

   # Save histogram as image (area-weighted by default;
   # pass area_weighted=False for a count-based histogram)
   si.save_histogram(out_fn + '_summary.jpg', summary=summary)

   # Save binary mask for training (0-1 values)
   si.save_mask(out_fn + '_mask.png', grains, image, scale=False)

   # Save human-readable mask (0-255 values)
   si.save_mask(out_fn + '_mask2.jpg', grains, image, scale=True)

Site collections for maps
~~~~~~~~~~~~~~~~~~~~~~~~~

Photos taken at different places (along a river, for example) can be gathered
in a *site collection*: a folder that holds the location of each photo and a
summary of its grains, for showing on a map. ``add_site`` adds a segmented
photo to the collection:

.. code-block:: python

   count, replaced = seg.add_site(
       'my_sites',                 # folder of the collection (created if needed)
       grains,                     # Grain objects or shapely polygons
       fname,                      # the image file
       px_per_m=plot.px_per_m,     # scale of the photo; leave out if it has none
   )

The location (latitude, longitude and, when available, altitude) and the time
the photo was taken are read from the EXIF metadata of the image file, which
phones and many cameras record; ``seg.read_photo_location(fname)`` returns
them on their own, or ``None`` if the file records no position. If the photo
has no position, or the image is an array rather than a file, pass
``location=(latitude, longitude)`` in degrees (and ``name`` for an array).
The name of the site is the name of the image file without its extension;
adding a photo with the name of a site that is already in the collection
replaces that site.

The folder holds three things:

* ``sites.geojson``: one point per photo (WGS 84), which opens in QGIS and
  other GIS software. Its properties include the number of grains, the 16th,
  50th and 84th percentiles of the minor and major axis lengths, by number of
  grains (``d16_minor``, ``d50_minor``, ...) and weighted by grain area
  (``d50_minor_weighted``, ...), and the mean direction, alignment and
  Rayleigh test of the major axes (``mean_direction``, ``alignment``,
  ``rayleigh_p``; see :ref:`Grain shape and orientation`). Sizes are in
  millimeters when ``px_per_m`` is given and in pixels otherwise, as the
  ``unit`` property says.
* ``thumbnails/``: a picture of each photo with its grains, at most 800 pixels
  on a side.
* ``sites.kmz``: the same points for Google Earth, with the pictures and the
  grain sizes in the description of each placemark. It is written again from
  ``sites.geojson`` after every change.

``seg.read_sites('my_sites')`` returns the collection as a pandas dataframe
with one row per site, and ``seg.remove_site('my_sites', name)`` removes a
site.

The files have the layout of the site collections of the SegmentEveryGrain
iOS and macOS apps, so that photos can be added to the same folder from the
apps and from Python. One difference is that the apps take the first grain
size at which the cumulative curve reaches a percentile, whereas the package
interpolates (:func:`segmenteverygrain.weighted_percentile`), so the
percentiles of the same grains can differ slightly. Note also that the
package loads images without applying the EXIF orientation, so the picture of
a photo that the camera stored rotated is rotated as well.

Large image processing
~~~~~~~~~~~~~~~~~~~~~~

The ``predict_large_image`` function is the recommended default for running
the segmentation, whatever the image size: it splits the image into
overlapping patches (small images are processed as a single patch), runs the
U-Net prediction and the SAM segmentation on each patch, and blends the
results:

.. code-block:: python

   from PIL import Image
   import segmenteverygrain.interactions as si

   Image.MAX_IMAGE_PIXELS = None  # needed for very large images

   fname = "./examples/my_large_image.jpg"
   image = si.load_image(fname)

   all_grains, image_pred, all_coords = seg.predict_large_image(
       fname, unet, sam,
       use_sam=True,          # use SAM for grain boundary detection
       min_area=400.0,
       patch_size=2000,
       overlap=600,           # the larger the grains, the larger this overlap needs to be
                              # (~ the size of the largest grains)
       dbs_max_dist=100.0,    # reduce this if there are not enough prompts and
                              # some grains are not detected
       remove_edge_grains=False  # keep grains on outer edges of the full image
   )

You can also run the segmentation using the U-Net only, without SAM refinement. This is
significantly faster and avoids the need to load the SAM model:

.. code-block:: python

   all_grains, image_pred, all_coords = seg.predict_large_image(
       fname, unet,
       patch_size=2000,
       overlap=200,
       use_sam=False,
       dilation=3,        # expand grain labels to recover boundary pixels
       min_area=400.0,
   )

When ``use_sam=False``, grain labeling is performed once on the full blended U-Net
prediction (rather than per patch), so grains that straddle patch boundaries are handled
correctly. The ``dilation`` parameter expands each grain label by the specified number of
pixels, compensating for the boundary channel that the U-Net predicts between grains.

Interrupting and resuming long runs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Segmenting a very large image can take hours, and before v0.5.0 a crash, an
interrupted kernel, or a machine going to sleep meant starting over. As of
v0.5.0, passing a ``checkpoint_dir`` to ``predict_large_image`` makes the run
resumable:

.. code-block:: python

   all_grains, image_pred, all_coords = seg.predict_large_image(
       fname, unet, sam,
       min_area=400.0,
       patch_size=2000,
       overlap=600,
       remove_edge_grains=False,
       checkpoint_dir="./my_large_image_checkpoints",
       verbose=False,
   )

With ``checkpoint_dir`` set, the grains of each patch are written to GeoJSON
(in global image coordinates) as soon as the patch is processed, the blended
U-Net prediction is stored on disk as a ``numpy.memmap`` instead of a large
in-memory array (which also lowers the RAM footprint), and a manifest keeps
track of the completed patches. If the run is interrupted for any reason,
re-running the same call with the same ``checkpoint_dir`` — and the same
parameters — skips the finished patches and continues where it stopped.

A few things to keep in mind:

- The returned ``image_pred`` is a ``numpy.memmap`` backed by a file in the
  checkpoint directory; copy it with ``np.array(image_pred)`` if you need it
  to outlive the directory.
- Once the run has finished and the results are saved, the checkpoint
  directory can be deleted.
- For images of about 100 megapixels or more, ``predict_large_image`` emits a
  warning if ``checkpoint_dir`` is not set, as a reminder that an
  interruption would otherwise lose all progress.

The ``verbose=False`` setting used above is also new in v0.5.0: it replaces
the per-patch progress bars with a single concise line per patch. This is
recommended for large images, where the volume of progress-bar output can
make notebook frontends sluggish or appear to hang.

Just like before, the ``all_grains`` list contains shapely polygons of the grains detected in the image. The image containing the grain labels can be generated like this:

.. code-block:: python

   labels = seg.rasterize_grains(all_grains, image)

To interactively edit the results, convert to Grain objects and use GrainPlot:

.. code-block:: python

   grains = si.polygons_to_grains(all_grains, image=image)

   plot = si.GrainPlot(
       grains,
       image=image,
       predictor=predictor,
       color_palette='tab20b',
   )
   plot.activate()

See the `Segment_every_grain.ipynb <https://github.com/zsylvester/segmenteverygrain/blob/main/notebooks/Segment_every_grain.ipynb>`_ notebook for a complete example
of how the models can be loaded and used for segmenting an image and QC-ing the result. The notebook goes through all the steps described above in an interactive format.


Grain extraction and clustering
-------------------------------

The ``grain_utils`` module provides functions for extracting individual grain images and clustering them for classification tasks.

Extracting individual grains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extract standardized, square images of individual grains suitable for machine learning:

.. code-block:: python

   from segmenteverygrain import extract_all_grains, extract_grain_image

   # Extract all grains as standardized 224x224 images
   grain_images, grain_masks, grain_preds = extract_all_grains(
       all_grains, image, image_pred, target_size=224
   )

   # Or extract a single grain
   grain_img, grain_mask, grain_pred, orig_size = extract_grain_image(
       all_grains[0], image, image_pred, target_size=224, pad=10
   )

Feature extraction
~~~~~~~~~~~~~~~~~~

Extract deep learning features using pre-trained CNNs for clustering or classification. The networks are the ImageNet-trained ``torchvision`` models (VGG16, ResNet50 or InceptionV3); their weights are downloaded automatically on first use, and the extraction runs on the GPU when one is available:

.. code-block:: python

   from segmenteverygrain import extract_vgg16_features, extract_color_features

   # Extract VGG16 features (4096-dimensional)
   features, model = extract_vgg16_features(grain_images, model_name='VGG16')

   # Reuse the loaded network for more grains later
   more_features, _ = extract_vgg16_features(more_grain_images, model=model)

   # Or extract color-based features
   color_features = extract_color_features(grain_images, color_space='hsv')

Clustering grains
~~~~~~~~~~~~~~~~~

Cluster grains based on their features:

.. code-block:: python

   from segmenteverygrain import cluster_grains, create_clustered_grain_montage

   # Cluster using K-means with PCA dimensionality reduction
   labels, reduced_features, pca, clusterer = cluster_grains(
       features, n_clusters=10, n_components=25
   )

   # Create a visual montage of clustered grains
   montage, cluster_info = create_clustered_grain_montage(
       labels, grain_images, grid_cols=20, draw_boundaries=True
   )

Interactive grain selection and labeling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the ``ClusterMontageSelector`` for quality control (removing bad grains or clusters):

.. code-block:: python

   from segmenteverygrain import ClusterMontageSelector

   selector = ClusterMontageSelector(labels, grain_images, all_grains)
   selector.activate()  # Interactive mode

   # After selection, get filtered results
   filtered_grains = selector.get_filtered_grains()

Use the ``ClusterMontageLabeler`` for labeling grains with custom categories:

.. code-block:: python

   from segmenteverygrain import ClusterMontageLabeler

   labeler = ClusterMontageLabeler(
       labels, grain_images, all_grains,
       label_names=['quartz', 'feldspar', 'lithic', 'other']
   )
   labeler.activate()  # Interactive mode

   # Export labels
   labeler.export_labels('grain_labels.csv')
   labeler.save_labeled_images('labeled_grains/')

Visualizing classified grains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Plot grains colored by their classification:

.. code-block:: python

   from segmenteverygrain import plot_classified_grains

   fig, ax = plot_classified_grains(
       image, all_grains, classifications,
       class_colors={'quartz': 'blue', 'feldspar': 'red', 'other': 'green'}
   )

Hardware requirements
~~~~~~~~~~~~~~~~~~~~~

For training a new U-Net model or fine tuning the existing one, GPU access is necessary. The easiest way of getting access to a powerful GPU is Google Colab. In inference mode, a moderately powerful computer with at least 16 GB of memory should be enough. That said, larger CPU speeds and more memory will significantly reduce inference time.


Learning from finished areas of an image
----------------------------------------

When the U-Net model does poorly on an image (many grains are missed, or
neighboring grains are merged), the quickest remedy is to teach the model
that image from a small part of it. Correct the segmentation in one or more
rectangles of the image, so that every grain in them is outlined (with the
:ref:`interactive editing tools<Interactive editing of results>`, for
example); these are the *finished areas*. Because every grain in a finished
area is outlined, whatever is not a grain there is known to be background.
Nothing is assumed about the rest of the image: its pixels are marked as
unknown and take no part in the training. ``fine_tune_on_areas`` then trains
a copy of the model on patches cut from the finished areas:

.. code-block:: python

   # finished areas as (xmin, ymin, xmax, ymax), in pixels
   areas = [(200, 300, 900, 1000), (3000, 1500, 3700, 2200)]
   tuned_model, summary = seg.fine_tune_on_areas(model, image, plot.grains, areas)
   print(summary['start_loss'], summary['end_loss'])

The grains can be given as ``Grain`` objects, as shapely polygons (such as
``all_grains``), or as a label mask of the whole image (0 for background, 1
for grains, 2 for grain boundaries). Grains outside the areas are ignored.

The areas can also be marked in a ``GrainPlot``: zoom in on a part of the
image, correct the grains there, and press ``a``. The part of the image in
view becomes a finished area, drawn as a dashed white rectangle;
``Shift + a`` removes the last one. The areas are kept in
``plot.finished_areas``, and the plot passes them on together with its
grains:

.. code-block:: python

   tuned_model, summary = plot.learn_from_finished_areas(model)

``plot.mark_finished_area((xmin, ymin, xmax, ymax))`` marks an area from its
coordinates, and ``plot.clear_finished_areas()`` removes them all. Areas less
than 48 pixels across are refused.

The training takes 150 steps by default (about ten seconds on an Apple
M-series GPU). Only the decoder of the U-Net is changed, and batch
normalization keeps the statistics it has; with so little to learn from, this
is what keeps the model from forgetting what it knew. The model that was
passed in is left as it is. The image is then segmented again with the new
model:

.. code-block:: python

   image_pred = seg.predict_image(image, tuned_model, I=256)

A few points to keep in mind:

* Two or more areas in different parts of the image are more reliable than
  one, and the areas should include typical background as well as grains.
* Every grain in a finished area must be outlined: a grain left out is taught
  to the model as background.
* The result is a model for this image and for images like it, not a better
  general model: on other kinds of images it can do worse than the model it
  started from. Save it under a name of its own
  (``seg.save_unet(tuned_model, 'my_image_model.pt')``).

As an example, with two 600 x 600 pixel areas in the left half of the
5472 x 3648 pixel image of Mair et al. in the ``examples`` folder, the mean
intersection over union of the U-Net prediction in the right half of the
image, which the training did not see, went from 0.56 to 0.66 (from 0.44 to
0.56 for the grain boundaries).

Patches with unknown pixels can be used in the general training workflow as
well: ``weighted_crossentropy`` leaves out every pixel whose label is not a
class of the model (by convention 255, ``training.UNKNOWN_LABEL``), and
``finished_area_patches`` cuts such patches from an image, its mask and a set
of areas.


Finetuning the U-Net model
--------------------------

The workflow in this section trains the model on fully interpreted images and
is the way to improve it for a whole class of images; for a single image, see
:ref:`Learning from finished areas of an image` above.


The last section of the `Segment_every_grain.ipynb <https://github.com/zsylvester/segmenteverygrain/blob/main/notebooks/Segment_every_grain.ipynb>`_ notebook shows how to finetune the U-Net model. The first step is to create patches (usually 256x256 pixels in size) from the images and the corresponding masks that you want to use for training.

.. code-block:: python

   image_dir, mask_dir = seg.patchify_training_data(input_dir, patch_dir)

The ``input_dir`` should contain the images and masks that you want to use for training. These files should have 'image' and 'mask' in their filenames, for example, 'sample1_image.png' and 'sample1_mask.png'. An `example image <https://github.com/zsylvester/segmenteverygrain/blob/main/torrey_pines_beach_image.jpeg>`_ and the corresponding `mask <https://github.com/zsylvester/segmenteverygrain/blob/main/torrey_pines_beach_mask.png>`_ are available in the repository.

The mask is an 8-bit image and should contain only three numbers: 0, 1, and 2. 0 is the background, 1 is the grain, and 2 is the grain boundary. Usually the mask is generated using the ``segmenteverygrain`` workflow, that is, by running the U-Net segmentation first, the SAM segmentation second, and then cleaning up the result. That said, when the U-Net ouputs are of low quality, it might be a good idea to generate the masks directly with SAM. Once you have a good mask, you can save it using ``cv2.imwrite`` (see also the example notebook):

.. code-block:: python

   cv2.imwrite('sample1_mask.png', mask)

The ``patch_dir`` is the directory where the patches will be saved. A folder named 'Patches' will be created in this directory, and the patches will be saved in subfolders named 'images' and 'labels'.

Next, training, validation, and test data loaders are created from the patches (60% / 25% / 15% split):

.. code-block:: python

   train_dataset, val_dataset, test_dataset = seg.create_train_val_test_data(image_dir, mask_dir, augmentation=True)

The training loader applies random flips, rotations, crop-and-zoom, and color
augmentations to each patch. Patches are loaded in background processes;
pass ``num_workers=0`` to load them in the main process instead.

Now we are ready to load the existing model weights and to train the model:

.. code-block:: python

   model = seg.create_and_train_model(train_dataset, val_dataset, test_dataset, model_file='seg_model_smooth_labels.pt', epochs=100)

Training runs on the GPU (CUDA or Apple-Silicon MPS) when one is available.
A ``.keras`` model file can be passed as ``model_file`` as well; it is
converted on the fly, which requires Keras and TensorFlow to be installed.

You can also evaluate the model separately on any dataset to get per-class IoU scores:

.. code-block:: python

   results = seg.evaluate_model(model, test_dataset)

This prints test loss, accuracy, mean IoU, and per-class IoU (background, grain, boundary),
and returns them as a dictionary.

If you are happy with the finetuned model, you will want to save it:

.. code-block:: python

   seg.save_unet(model, 'seg_model_finetuned.pt')

If you want to use this new model to make predictions, load it with ``load_unet``:

.. code-block:: python

   model = seg.load_unet("seg_model_finetuned.pt")


Training the U-Net model from scratch
-------------------------------------

If you want to train a U-Net model from scratch, you can use the `Train_Unet_model.ipynb <https://github.com/zsylvester/segmenteverygrain/blob/main/notebooks/Train_Unet_model.ipynb>`_ notebook, which mostly consists of the code snippets below.

.. code-block:: python

   import segmenteverygrain as seg
   model = seg.Unet() # create model

If you place the training images and masks in the 'images' directory (the filenames are supposed to terminate with '_image.png' and '_mask.png'), you can create the training dataset like this:

.. code-block:: python

   input_dir = "../images/"
   patch_dir = "../patches/"
   image_dir, mask_dir = seg.patchify_training_data(input_dir, patch_dir)
   image_dir = '../patches/Patches/images'
   mask_dir = '../patches/Patches/labels'
   train_dataset, val_dataset, test_dataset = seg.create_train_val_test_data(image_dir, mask_dir, augmentation=True)

Then you can train and test the model:

.. code-block:: python

   model = seg.create_and_train_model(train_dataset, val_dataset, test_dataset, epochs=200)

To continue training an existing model (for example with a lower learning rate), use ``train_model`` directly; it returns the per-epoch loss and accuracy history:

.. code-block:: python

   history = seg.train_model(model, train_dataset, val_dataset, epochs=50, learning_rate=1e-4)
   seg.plot_training_history(history)

The model can be saved with ``save_unet``:

.. code-block:: python

   seg.save_unet(model, 'seg_model.pt')

The U-Net model in the GitHub repository was trained using 66 images and the corresponding masks of a variety of grains, split into 61,013 patches of 256x256 pixels. 48 of these image-mask pairs are available at this Zenodo repository: https://zenodo.org/records/15786086. The model was trained for 200 epochs with a batch size of 32, using the Adam optimizer and a weighted cross-entropy loss function with label smoothing (0.1). The model is available in the repository as 'seg_model_smooth_labels.pt' (converted from the original Keras model).