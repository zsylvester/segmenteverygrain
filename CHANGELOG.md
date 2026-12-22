# Changelog

All notable changes to `segmenteverygrain` are documented here.

## [Unreleased]

### Added

- **Desktop app.** The new `app` module is a window around the package for
  those who do not use Python, on Windows in particular, where the
  SegmentEveryGrain apps are not available: it segments an image, lets the
  grains be corrected with `GrainPlot`, sets the scale, exports the
  measurements, the outlines and an annotated image, and teaches the U-Net
  from finished areas. Install it with `pip install segmenteverygrain[app]`
  and start it with `segmenteverygrain-app`. The models are downloaded the
  first time.

## [0.7.0]

### Added

- **Grain shape measures.** The new `grain_shape` module measures the shape
  of a grain from its outline (`measure_shape`): solidity, the inscribed
  circle sphericity of Riley (1941), and the roundness of Wadell (1932),
  computed along the lines of Zheng and Hryciw (2015) and corrected to the
  scale of Krumbein's (1941) chart (`chart_roundness`). Roundness is only
  given for grains at least 100 pixels across. The roundness algorithm is
  that of the SegmentEveryGrain macOS and iOS apps; the convex hull and the
  circumscribed and inscribed circles come from shapely. The inscribed
  circle of the apps is found by a coarser search that can stop short of the
  largest circle, so the sphericity and the roundness can differ slightly
  from those of the apps for the same outline (by more than 0.01 in about 1
  to 2% of the grains of the example images).

- **Orientation statistics.** `orientation_statistics` computes the mean
  direction, the alignment (mean resultant length) and the Rayleigh test of
  the major axes of the grains, treated as axial data, with optional weights
  (e.g., grain areas); `plot_rose_diagram` plots them. `major_axis_bearing`
  converts the `orientation` of a grain to degrees clockwise from the top of
  the image.

- **New columns in the grain summary.** `Grain.measure` adds
  `major_axis_bearing` and `axis_ratio`, and `get_summary` / `save_summary`
  add `sphericity`, `solidity` and `roundness` (the new `Grain.measure_shape`
  method; pass `shape=False` to skip them). The columns have the same names
  and order as in the tables exported by the apps.

- **Image size in grain files.** `save_polygons` takes an optional
  `image_size` and stores it in the GeoJSON file, as the apps do;
  `save_grains` records the size of the image of the grains. When
  `read_polygons` is given the `image_size` of the image at hand, or
  `load_grains` an image, outlines saved on a copy of the image of another
  size (with the same proportions) are scaled to fit.

- **Coloring grains by a property in `GrainPlot`.** The `color_by` parameter
  of `GrainPlot` now takes any column of the grain summary, including the
  shape measures (`sphericity`, `solidity`, `roundness`) and the direction of
  the major axis (`major_axis_bearing`, `orientation`). Sizes are colored on
  a logarithmic scale and other properties on a linear one, between the 2nd
  and 98th percentiles of the grains, so that a few stray grains do not use
  up the colors; directions are colored on a cyclic scale, for grains whose
  major axis is at least 1.2 times the minor axis. Grains without a value
  are gray, and a legend is drawn in the lower left corner of the image.
  The new `GrainPlot.set_color_by` method changes the coloring of a plot
  that is already open, and grains created or merged in the plot take their
  color from the same scale. The scale itself is available as the
  `GrainColorScale` class.

- **Learning from finished areas of an image.** `fine_tune_on_areas` teaches
  a trained U-Net one image from a few rectangles of it in which every grain
  has been outlined ("finished areas"), as the SegmentEveryGrain apps do.
  Inside the areas whatever is not a grain is background; the rest of the
  image is unknown and takes no part in the training. A copy of the model is
  trained for 150 steps (about ten seconds on an Apple M-series GPU) on
  augmented patches cut from the areas (`finished_area_patches`); only the
  decoder is changed and batch normalization keeps its statistics, which
  limits how much the model forgets. The result is a model for that image
  and others like it, and can do worse than the starting model on other
  kinds of images. In `GrainPlot`, the `A` key marks the part of the image
  in view as a finished area (`Shift+A` removes the last one), and
  `GrainPlot.learn_from_finished_areas(model)` trains on the marked areas
  and the grains of the plot (see also `mark_finished_area`,
  `remove_finished_area`, `clear_finished_areas` and `finished_areas`).

- **Site collections.** The new `sites` module gathers segmented photos in
  a folder for showing on a map, in the layout of the site collections of
  the SegmentEveryGrain apps. `add_site` adds a photo: a point in
  `sites.geojson` (WGS 84) with the number of grains, the D16, D50 and D84
  of the minor and major axes (by number of grains and weighted by area),
  and the mean direction, alignment and Rayleigh test of the major axes; a
  picture of the photo with its grains in `thumbnails/`; and `sites.kmz`
  for Google Earth, written again from the GeoJSON file after every change.
  The location and the time of the photo are read from its EXIF metadata
  (`read_photo_location`) or given by hand. `read_sites` returns the
  collection as a dataframe and `remove_site` removes a site. Sizes are in
  millimeters when a scale is given and in pixels otherwise. Percentiles
  are interpolated (`weighted_percentile`) and can differ slightly from
  those of the apps, which do not interpolate.

- **Unknown pixels in training masks.** `weighted_crossentropy` leaves out
  pixels whose label is not a class of the model (by convention 255,
  `training.UNKNOWN_LABEL`) and averages over the remaining ones, so that
  partly interpreted images can be used for training. The accuracy reported
  by `train_model` and the scores of `evaluate_model` leave them out too.
  The loss of fully labeled masks is unchanged.

### Changed

- **Prompts on large images use a window of the image.** When a grain is
  created in `GrainPlot`, SAM is now given a 2000 x 2000 pixel window around
  the prompts (the new `ClickPrompter` class and the `prompt_window`
  parameter) instead of the whole image. SAM scales its input to 1024 x 1024
  pixels, so the outlines of grains clicked on a large or elongated image
  used to be coarse. The window is kept while the prompts stay well inside
  it; only the first click in a new part of the image waits for the image
  encoder (about 0.3 s on an Apple M-series GPU). Images that fit in one
  window are used whole, as before, and the embedding of an image already
  set with `predictor.set_image(image)` is reused; calling `set_image`
  before creating the plot is no longer needed. Pass `prompt_window=None`
  for the previous behavior.

- **Default colormap with `color_by`.** `color_palette` now defaults to
  `None`: 'tab20' for random colors, as before, but 'viridis' when grains
  are colored by a property ('hsv' for directions), instead of the
  qualitative 'tab20'. Grains created in the plot take a random color from
  the palette instead of matplotlib's default color cycle.

- **Faster SAM post-processing.** `one_point_prompt` computes the connected
  components and the contour of each mask within the mask's bounding box
  instead of over the whole image, and `collect_polygon_from_mask` counts the
  U-Net labels under a mask in a single pass. On the 2000 x 1500 pixel Barton
  Creek example, `predict_large_image` takes about 45% less time (26 s to
  14.5 s on an Apple M-series GPU); grains away from the image edges are
  unchanged.

- **SAM prompts are processed in batches.** `sam_segmentation` (and
  therefore `predict_large_image`) now sends 16 point prompts at a time
  through the SAM mask decoder, using the new `batch_point_prompts` function,
  instead of one call per prompt with `one_point_prompt`. The best mask of
  each prompt is selected on the model's device, so that only one mask per
  prompt is copied to memory. The grains are identical to those of the
  one-at-a-time version; together with the faster post-processing, the Barton
  Creek example takes about 9 s instead of 26 s, and the 1280 x 960 pixel
  Torrey Pines example about 5 s. `one_point_prompt` is unchanged and still
  used for interactive prompts.

### Fixed

- **Specks instead of grains from interactive prompts.**
  `predict_from_prompts` keeps the longest outline of the mask returned by
  SAM instead of the first one, which could be a speck of a few pixels next
  to the grain.

- **Redundant last patch in `predict_large_image`.** When the width or the
  height of an image was exactly `patch_size` plus a multiple of
  `patch_size - overlap` (e.g., an image 2000 pixels wide with the default
  settings), an extra patch was processed that lay entirely within the
  previous one. The patch is no longer created, which saves time; the grains
  of such images can change slightly where the extra patch used to be blended
  in. Other image sizes are not affected.

- **`measure_ellipse` docstring.** The `orientation` is measured
  counterclockwise from the vertical axis of the image, as in scikit-image,
  not from the x-axis as the docstring said. The values are unchanged.

- **Outlines of grains that touch the image edge.** In `one_point_prompt`,
  the test for edge contact checked a single corner pixel for the right edge,
  so the contour of a grain touching only the right edge was left open. In
  addition, the outline of every edge-touching grain was shifted by one pixel
  along each axis on which it did not touch the top or the left edge. The
  contour is now closed along all four edges and is not shifted. Only
  edge-touching grains are affected: their outlines move by one pixel, and
  the areas of right-edge grains increase slightly. Results obtained with
  `remove_edge_grains=True` are unchanged.

## [0.6.0]

The deep-learning backend moved from TensorFlow/Keras to PyTorch. The U-Net,
its training code, and the CNN feature extractors used for grain clustering
are now implemented with `torch` and `torchvision`; SAM 2.1 already used
PyTorch. Installation no longer requires TensorFlow or Keras, and a single
framework serves all models. Segmentation results are unchanged: the shipped
PyTorch U-Net reproduces the Keras model's predictions to within 1e-5.

### Changed

- **The U-Net model file is now a PyTorch checkpoint.** The shipped model is
  `models/seg_model_smooth_labels.pt` (9 MB, replacing the 26 MB `.keras`
  file) and is loaded with `seg.load_unet(path)` instead of
  `keras.saving.load_model(path)`. The notebooks have been updated
  accordingly. `seg.Unet()` returns the PyTorch `UNet` module.
- **Custom or fine-tuned Keras models must be converted once**, in an
  environment where Keras and TensorFlow are still installed:
  `seg.convert_keras_model("my_model.keras", "my_model.pt")`. The converter
  checks that the two models agree before writing the file. Models from any
  previous version convert, including v0.3.0-era models with the softmax
  built in. Passing a Keras model object to the segmentation functions still
  works for now but emits a `FutureWarning`; this fallback will be removed in
  a later release.
- **Training API** (`create_train_val_test_data`, `create_and_train_model`,
  `evaluate_model`, `patchify_training_data`, `weighted_crossentropy`) now
  lives in the `training` submodule (re-exported at the package level) and is
  built on PyTorch:
  - `create_train_val_test_data` returns PyTorch `DataLoader`s (with
    `batch_size` and `num_workers` arguments) instead of `tf.data` datasets;
    the train/validation/test split is unchanged.
  - `create_and_train_model` accepts `learning_rate` and `device` arguments
    and a `.pt` (or, with Keras installed, `.keras`) starting model.
  - `weighted_crossentropy` takes logits of shape `(N, 3, H, W)` and targets
    as class indices `(N, H, W)` or one-hot `(N, 3, H, W)`; the class weights
    and label smoothing are unchanged.
  - `patchify_training_data` is implemented with numpy and returns the
    image and label directories.
  - `evaluate_model` returns a dictionary with `loss`, `accuracy`,
    `mean_iou`, and `per_class_iou`.
  - Trained models are saved with `seg.save_unet(model, "model.pt")`.
- **`grain_utils.extract_vgg16_features` uses torchvision's ImageNet models**
  (VGG16, ResNet50, InceptionV3) with the same preprocessing as before.
  Features are not numerically identical to the Keras ones because the
  pretrained weights differ, so previously computed feature vectors and
  clusterings are not directly comparable to new ones. The `layer_name`
  argument keeps the Keras names (`fc1`, `fc2`, `flatten`, `avg_pool`, ...).
  The weights are downloaded by torchvision on first use.
- `predict_image` returns `float32` probabilities and accepts a `batch_size`
  argument; tiles are batched through the model instead of being predicted
  one by one.
- `interactions.load_image` and `seg.load_img` use Pillow instead of
  `keras.utils.load_img`; `interactions.save_mask` writes the same 8-bit
  grayscale PNG as before.
- Environment files are split by hardware instead of operating system:
  `environment.yml` (Apple Silicon via MPS, or CPU) and `environment_cuda.yml`
  (NVIDIA GPUs via the conda-forge `pytorch-gpu` package). PyTorch is
  installed from conda-forge so that it shares the environment's OpenMP
  runtime with numpy/scipy. `environment_macos.yml` is removed.
- CI tests on Python 3.10 and 3.12 with CPU-only PyTorch wheels.

### Added

- `UNet` module, `load_unet`, `save_unet`, `predict_batch`, `get_device`
  (CUDA, MPS or CPU auto-detection), and `convert_keras_model` in the new
  `unet` submodule.
- `train_model`, `plot_training_history`, `GrainPatchDataset`, and
  `augment_pair` in the new `training` submodule.
- `sam_segmentation` raises an informative `ValueError` when called with an
  empty prompt list, and `predict_large_image` emits a warning when no grains
  are detected in the image. Previously a failed U-Net prediction (e.g., a
  model that did not load correctly) could surface as a cryptic downstream
  error such as "attempt to get argmax of an empty sequence" (issue #10).

### Removed

- `tensorflow` and `keras` dependencies. `torchvision` is a new dependency.
- `load_and_preprocess` (its work is done by `GrainPatchDataset`).

### Fixed

- `GrainPlot` and `plot_image_w_colorful_grains` work with matplotlib 3.11,
  where `matplotlib.cm.get_cmap` was removed.
- Region properties are requested under their current scikit-image names
  (`axis_major_length`, `intensity_mean`, ...), which silences the
  deprecation warnings of scikit-image 0.26. Grain summary columns keep
  their existing names (`major_axis_length`, `mean_intensity-0`, ...).
- On macOS, importing the package no longer risks the duplicate OpenMP
  runtime abort (`OMP: Error #15`) caused by loading TensorFlow and PyTorch
  in the same process.

## [0.5.0]

### Changed

- **Area-weighted grain size distributions are now computed with explicit
  weights instead of by replication.** `get_area_weighted_distribution` built
  the weighted distribution by repeating each grain size
  `int(area / (0.5 * mean_area))` times. Because `int()` truncates, every grain
  smaller than half the mean area was dropped entirely; across the example
  datasets this discarded 39–55% of grains and left the distribution built from
  roughly 75% of the total grain area, truncating the fine tail and biasing
  statistics coarse.

  Anyone passing `area` to `plot_histogram_of_axis_lengths` will see different
  numbers after upgrading. The mode and the coarse half of the distribution are
  essentially unchanged; D50 shifts by 0.12–0.24 phi (5–15% in mm) and the fine
  tail by up to 0.7 phi as the previously dropped grains reappear. Folk & Ward
  mean phi moves by +0.16 to +0.28. Histogram bar heights are now about half
  their previous values, because replication produced roughly twice as many
  copies as there were grains.

- **`interactions.get_histogram` and `interactions.save_histogram` are now
  area-weighted by default**, matching what `notebooks/Segment_every_grain.ipynb`
  already did. Pass `area_weighted=False` for the previous count-based
  behavior. The setting is ignored if the summary has no `area` column.

- `plot_histogram_of_axis_lengths` now labels the y axis `area-weighted count`
  when weighted and `count` otherwise. Weights are normalized to sum to the
  number of grains, so the y axis stays on a count-like scale and is
  independent of the units the areas are given in.

### Added

- `weighted_ecdf(values, weights=None)` — weighted empirical cumulative
  distribution function, returning sorted values, the CDF, and the exceedance
  curve. With equal weights it reproduces exactly the curve the previous code
  plotted; with integer weights it matches the replicated ECDF to within 1e-12.
- `weighted_percentile(values, percentiles, weights=None)` — weighted
  percentiles for area-weighted statistics such as D50 and D84.
- `area_weighted` parameter on `interactions.get_histogram` and
  `interactions.save_histogram`.
- Resumable checkpointing and a quiet mode for `predict_large_image`, so long
  runs over large images can be interrupted and continued.
- Tests covering the weighting functions, including the equivalences above and
  regression tests for the two fixes below.

### Fixed

- **NaN handling misaligned the area weights.** `plot_histogram_of_axis_lengths`
  stripped NaNs from the major and minor axis arrays using separate masks while
  leaving `area` unfiltered, so `zip` inside the weighting silently paired grain
  sizes with the wrong areas. A single shared mask now covers all three arrays,
  and a mismatched `area` length raises `ValueError` instead of being silently
  truncated.
- The exceedance curve was computed as `ecdf[::-1]`, which is only correct for
  uniform weights.
- Polygon overlap detection and merging are substantially faster on large
  images.
- setuptools `license-file` metadata no longer breaks PyPI uploads.
- CI no longer segfaults during pytest collection (triton removed).

### Deprecated

- `get_area_weighted_distribution` still works but emits a `DeprecationWarning`.
  Use `weighted_ecdf` and `weighted_percentile`, or pass the areas directly as
  `weights` to Matplotlib's `hist`.

## [0.4.0]

- Fixed a double softmax bug; the U-Net model now outputs raw logits
  (pre-softmax) and softmax is applied where needed.
- Added label smoothing, a U-Net-only mode, and model evaluation utilities,
  along with a U-Net retrained with label smoothing.
- SAM prompts are filtered using the binary grain mask rather than probability
  thresholds, and a coverage overlay (`H` key) was added to the interactive
  interface.
- Added a `min_grain_area` filter to `label_grains` to skip noisy small regions.
- Updated the SAM 2.1 checkpoint URL and the example image.

## [0.3.0]

- Migrated from SAM 1 to SAM 2.1, with cross-platform GPU support (CUDA, Apple
  MPS, CPU).
- Notebooks updated for the new interactive editing interface and moved to
  `notebooks/`.
- CI fixes: quoted Python `"3.10"` to prevent YAML float parsing, and a disk
  space cleanup step before installing dependencies.
- Added citation information to the README.

## [0.2.5]

- Removed hardcoded blitting when drawing patches.

## [0.2.4]

- New interactive editing interface added as the `interactions` submodule,
  with `GrainPlot` replacing the previous editing workflow.
- `predict_from_prompts` moved into `interactions.py`; improved edge grain
  handling.
- Added `extract_color_features`.
- Notebooks moved to `notebooks/` and updated to the new `GrainPlot` API;
  interactive editing became part of the main workflow, relying on
  `predict_large_image`.

## Earlier releases

Releases before 0.2.4 predate this changelog; see the commit history and the
release tags for details.
