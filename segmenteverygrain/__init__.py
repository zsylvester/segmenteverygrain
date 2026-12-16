"""
segmenteverygrain: A Python package for automated grain segmentation using SAM and U-Net.

This package provides tools for:
- Semantic segmentation of grains using U-Net
- Instance segmentation using the Segment Anything Model (SAM)
- Interactive editing of grain segmentations
- Extraction of individual grain images for analysis
"""

# Core segmentation functionality
from .segmenteverygrain import *

# PyTorch U-Net (model, loading/saving, Keras conversion)
from .unet import (
    UNet,
    load_unet,
    save_unet,
    convert_keras_model,
    predict_batch,
    get_device,
)

# U-Net training (loss, datasets, training loop, evaluation)
from .training import (
    weighted_crossentropy,
    augment_pair,
    GrainPatchDataset,
    patchify_training_data,
    create_train_val_test_data,
    train_model,
    plot_training_history,
    create_and_train_model,
    evaluate_model,
    finished_area_patches,
    fine_tune_on_areas,
)

# Interactive editing tools
from .interactions import (
    GrainPlot,
    Grain,
    ClickPrompter,
    GrainColorScale,
    load_image,
    polygons_to_grains,
    save_grains,
    save_summary,
    save_histogram,
    save_mask,
    get_summary,
)

# Grain shape and orientation
from .grain_shape import (
    GrainShape,
    OrientationStatistics,
    measure_shape,
    chart_roundness,
    major_axis_bearing,
    orientation_statistics,
    plot_rose_diagram,
)

# Site collections (photos with their location and grain sizes, for maps)
from .sites import (
    read_photo_location,
    site_thumbnail,
    add_site,
    read_sites,
    remove_site,
)

# Grain extraction utilities
from .grain_utils import (
    extract_grain_image,
    extract_all_grains,
    make_square,
    extract_vgg16_features,
    cluster_grains,
    create_grain_panel_cluster,
    create_grain_panel,
    create_clustered_grain_montage,
    ClusterMontageSelector,
    ClusterMontageLabeler,
    plot_classified_grains,
    extract_color_features,
)

__version__ = "0.6.0"
