"""
GeoTIFF Image Processing Module

This module provides a comprehensive pipeline for preprocessing and post-processing GeoTIFF images and their
prediction masks in a change detection workflow. It includes two main classes: `OptimizedPreprocess` for splitting
large GeoTIFFs into tiled patches with multi-scale support, and `Postprocess` for cleaning and merging prediction
masks into a final GeoTIFF and shapefile. The pipeline supports parallel processing for efficiency, preserves
geospatial metadata, and applies morphological and area-based filtering to refine masks.

Key Components:
- ImageProcessor: Base class for shared configuration (output directories, tile size, scale factors).
- OptimizedPreprocess: Splits input GeoTIFFs (T1, T2) into tiles with overlap, resamples to a target pixel size,
  and generates a test list for the dataset.
- Postprocess: Cleans individual prediction masks, converts them to GeoTIFFs, merges them by scale, and produces
  a final merged GeoTIFF and shapefile.
- Helper Functions: Support tiling, mask cleaning, and parallel processing with robust error handling.

The preprocessing phase ensures compatibility with machine learning models (e.g., CFNet) by generating PNG and
GeoTIFF tiles, while the post-processing phase refines binary masks and preserves geospatial metadata for downstream
geospatial analysis. The module uses parallel processing (ProcessPoolExecutor, ThreadPoolExecutor) to handle large
datasets efficiently and includes robust error checking.

Dependencies:
- Rasterio for GeoTIFF handling and geospatial metadata.
- OpenCV and PIL for image processing.
- Geopandas and Shapely for shapefile generation.
- GDAL (via subprocess) for pixel resampling and VRT creation.
- TQDM for progress bars, and concurrent.futures for parallel execution.

Usage:
Run as a standalone script with predefined paths for input GeoTIFFs, output directories, and inference results.
Example:
    python image_processor_tif.py
The script assumes two input GeoTIFFs (T1, T2) and an inference directory with PNG masks.

Note:
- Expects exactly two GeoTIFFs in the input directory for preprocessing.
- Uses multi-scale processing (default scales: [5, 4, 3]) for robust change detection.
- Temporary directories are created and cleaned up during post-processing.
- Warnings are suppressed for cleaner output, but errors are logged for debugging.
"""

import os
import shutil
import warnings
import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.windows import Window
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import subprocess
from functools import partial
import multiprocessing as mp
from typing import Tuple, List, Dict, Any
import gc
from affine import Affine
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape
from pathlib import Path
import math
import glob

import re
import json
from datetime import datetime
from pyproj import Transformer

from tools.main_config import Config


# Suppress warnings from PIL.TiffImagePlugin to reduce console clutter during GeoTIFF processing
warnings.filterwarnings("ignore", category=UserWarning, module="PIL.TiffImagePlugin")


# --- Parent Class for Shared Attributes ---
class ImageProcessor:
    """
    Base class for shared configuration and directory paths in a GeoTIFF processing workflow.

    This class centralizes common attributes like output directories, tile size, and scale factors
    to ensure consistency across preprocessing and post-processing tasks. It sets up the directory
    structure for test data (A, B, label) and lists used in change detection pipelines.

    Attributes:
        output_dir (str): Absolute path to the root output directory.
        tile_size (int): Size of square tiles for splitting images (default: 256).
        scale_factors (list): List of scale factors for multi-scale processing (default: [5, 4, 3]).
        test_dir (str): Directory for test dataset (contains A, B, label subdirectories).
        list_dir (str): Directory for storing test file lists.
        folder_a_dir (str): Directory for reference images (A).
        folder_b_dir (str): Directory for test images (B).
        label_dir (str): Directory for ground truth or placeholder labels.

    Args:
        output_dir (str): Root directory for output files.
        tile_size (int, optional): Size of tiles (default: 256).
        scale_factors (list, optional): Scale factors for multi-scale tiling (default: [5, 4, 3]).
    """
    def __init__(self, tif_1_original_dir: str, tif_2_original_dir: str, output_dir: str, tile_size: int = 256, scale_factors: list = [5, 4, 3]):
        # Store absolute path to output directory for consistency
        self.tif_1_original_dir = os.path.abspath(tif_1_original_dir)
        self.tif_2_original_dir = os.path.abspath(tif_2_original_dir)
        self.output_dir = os.path.abspath(output_dir)
        # Define tile size for image splitting
        self.tile_size = tile_size
        # Store scale factors for multi-scale processing
        self.scale_factors = scale_factors
        # Define directories for test dataset and file lists
        self.test_dir = os.path.join(self.output_dir, "test")
        self.list_dir = os.path.join(self.output_dir, "list")
        self.folder_a_dir = os.path.join(self.test_dir, "A")
        self.folder_b_dir = os.path.join(self.test_dir, "B")
        self.label_dir = os.path.join(self.test_dir, "label")


# --- HELPER FUNCTIONS FOR PARALLEL PROCESSING ---

def _get_tiling_positions_for_dimension(image_dim: int, scaled_tile_dim: int, step: int) -> List[int]:
    """
    Calculate starting positions for tiles along a single dimension, ensuring edge alignment.

    This function generates a list of starting positions for tiles, ensuring the final tile aligns
    with the image edge to avoid gaps. It is used to create a grid of tiles for each dimension
    (width or height) in the tiling process.

    Args:
        image_dim (int): Size of the image dimension (width or height).
        scaled_tile_dim (int): Size of the scaled tile in the dimension.
        step (int): Step size between tile positions, determining overlap.

    Returns:
        List[int]: List of starting positions for tiles along the dimension.

    Note:
        - If the tile size exceeds the image dimension, returns [0].
        - The final position is adjusted to align with the image edge.
    """
    # Handle case where tile size is larger than or equal to image dimension
    if scaled_tile_dim >= image_dim:
        return [0]

    # Generate positions with specified step size
    positions = list(range(0, image_dim - scaled_tile_dim + 1, step))
    final_pos = image_dim - scaled_tile_dim

    # Ensure the final tile aligns with the image edge
    if positions[-1] != final_pos:
        positions.append(final_pos)

    return positions


def create_tile_positions_batch(img_width: int, img_height: int, tile_size: int,
                                scale_factors: list, chunk_size: int = 200) -> List[List[Tuple]]:
    """
    Generate batches of tile positions for multi-scale tiling with full coverage.

    This function creates a grid of tile positions (column, row, scale) for each scale factor,
    ensuring complete coverage of the image. Positions are grouped into chunks for parallel
    processing to optimize memory and computation efficiency.

    Args:
        img_width (int): Width of the input image.
        img_height (int): Height of the input image.
        tile_size (int): Base size of tiles before scaling.
        scale_factors (list): List of scale factors for multi-scale tiling.
        chunk_size (int, optional): Number of positions per batch (default: 200).

    Returns:
        List[List[Tuple]]: List of batches, each containing tuples of (col, row, scale).

    Note:
        - Skips scales where the scaled tile size exceeds image dimensions.
        - Uses a step size of 25% of the scaled tile size for overlap.
    """
    # Initialize list to store all tile positions
    all_positions = []

    # Generate tile positions for each scale factor
    for scale in scale_factors:
        scaled_size = int(tile_size * scale)
        scaled_step_size = max(1, int(scaled_size * 0.25))
        # Skip scales where tile size exceeds image dimensions
        if scaled_size > img_width or scaled_size > img_height:
            continue
        
        # Convert positions to list to avoid memoryview issues
        row_positions = list(_get_tiling_positions_for_dimension(img_height, scaled_size, scaled_step_size))
        col_positions = list(_get_tiling_positions_for_dimension(img_width, scaled_size, scaled_step_size))
        
        # Create grid of positions for the current scale
        for col in col_positions:
            for row in row_positions:
                all_positions.append((col, row, scale))
            
        # Release references
        del row_positions, col_positions

    
    # Split positions into chunks for parallel processing
    return [all_positions[i:i + chunk_size] for i in range(0, len(all_positions), chunk_size)]


def process_tile_chunk(args: Tuple) -> List[str]:
    """
    Process a batch of tile positions, saving tiles as GeoTIFFs with correct geospatial metadata.

    This worker function is used in parallel processing to extract tiles from a GeoTIFF, resample
    them to a fixed size, and save them as GeoTIFFs. It also creates placeholder label files if
    needed. The function handles memory management and error logging for robustness.

    Args:
        args (Tuple): Tuple containing:
            - image_path (str): Path to input GeoTIFF.
            - target_folder (str): Directory to save output tiles.
            - label_dir (str): Directory for placeholder label files.
            - tile_size (int): Base tile size.
            - tile_positions (List[Tuple]): List of (col, row, scale) positions.
            - image_index (str): Identifier for the image.
            - profile_dict (dict): Rasterio profile for output GeoTIFFs.

    Returns:
        List[str]: List of filenames for created tiles.

    Note:
        - Uses bilinear resampling to maintain image quality.
        - Adjusts transform to account for scaling.
        - Creates black placeholder labels if not present.
    """
    import rasterio
    import numpy as np
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    import os
    import gc
    from affine import Affine

    # Unpack arguments
    (image_path, target_folder, label_dir, tile_size, tile_positions, image_index, profile_dict) = args
    created_filenames = []
    
    try:
        # Open input GeoTIFF
        with rasterio.open(image_path) as src:
            for col, row, scale in tile_positions:
                # Calculate scaled tile size
                scaled_size = int(tile_size * scale)
                window = Window(col, row, scaled_size, scaled_size)
                
                # Get transform for the current window
                original_transform = src.window_transform(window)
                # Read and resample tile to fixed output size
                data = src.read(out_shape=(src.count, tile_size, tile_size), resampling=Resampling.bilinear, window=window)
                
                # Adjust transform to account for scaling
                new_transform = Affine(
                    original_transform.a * scale, original_transform.b, original_transform.c,
                    original_transform.d, original_transform.e * scale, original_transform.f
                )
                
                # Generate unique filename for the tile
                common_filename_base = f"test_{image_index}_{col}_{row}_{int(scale*100)}"
                created_filenames.append(common_filename_base)
                
                # Save tile as GeoTIFF with updated profile
                tif_path = os.path.join(target_folder, f"{common_filename_base}.tif")
                profile = profile_dict.copy()
                profile.update({
                    'height': tile_size, 'width': tile_size, 'transform': new_transform, 'count': src.count,
                    'dtype': data.dtype, 'tiled': True, 'blockxsize': 256, 'blockysize': 256
                })
                
                with rasterio.open(tif_path, 'w', **profile) as dst:
                    dst.write(data)
                
                # Create placeholder black label file if it doesn't exist
                label_path = os.path.join(label_dir, f"{common_filename_base}.tif")
                if not os.path.exists(label_path):
                    black_data = np.zeros((src.count, tile_size, tile_size), dtype=profile['dtype'])
                    with rasterio.open(label_path, 'w', **profile) as dst_label:
                        dst_label.write(black_data)
        # Free memory after processing
        gc.collect()
                
    except Exception as e:
        print(f"Error in worker process: {e}")
        return []
    
    return created_filenames


def clean_mask_file(in_path, out_path, min_area=100, simplify=False, kernel_size=(5,5)):
    """
    Clean a single mask file by applying morphological operations and area filtering.

    This function processes a grayscale mask image, binarizes it, applies morphological operations
    to remove noise, filters out small connected components, and optionally simplifies contours.
    The cleaned mask is saved to the output path.

    Args:
        in_path (str): Path to the input mask image (PNG or grayscale).
        out_path (str): Path to save the cleaned mask.
        min_area (int, optional): Minimum area for connected components (default: 100 pixels).
        simplify (bool, optional): Whether to simplify contours (default: False).
        kernel_size (tuple, optional): Size of the morphological kernel (default: (5,5)).

    Returns:
        bool: True if cleaning and saving succeeded, False if the input mask could not be read.

    Note:
        - Uses an elliptical kernel for morphological operations to smooth edges.
        - Applies both opening and closing to remove noise and fill gaps.
        - Contour simplification uses Douglas-Peucker algorithm for reduced complexity.
    """
    # Create elliptical kernel for morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)

    # Read input mask as grayscale
    mask = cv2.imread(in_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return False

    # Binarize the mask to ensure binary values (0 or 255)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Apply morphological opening to remove small noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Apply morphological closing to fill small gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Identify and filter connected components by area
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered_mask = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == label] = 255

    # Optionally simplify contours to reduce complexity
    if simplify and np.any(filtered_mask):
        contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        simplified = np.zeros_like(filtered_mask)
        for cnt in contours:
            # Use Douglas-Peucker algorithm with dynamic epsilon for simplification
            epsilon = 0.05 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            cv2.drawContours(simplified, [approx], -1, 255, -1)
        filtered_mask = simplified

    # Save the cleaned mask
    cv2.imwrite(out_path, filtered_mask)
    return True


def clean_geotiff_mask(in_path, out_path, min_area=100, simplify=False, kernel_size=(5,5)):
    """
    Clean a GeoTIFF mask while preserving geospatial metadata.

    This function reads a GeoTIFF mask, applies binarization, morphological operations, and area
    filtering, and optionally simplifies contours. The cleaned mask is saved as a GeoTIFF with the
    original metadata preserved.

    Args:
        in_path (str): Path to the input GeoTIFF mask.
        out_path (str): Path to save the cleaned GeoTIFF mask.
        min_area (int, optional): Minimum area for connected components (default: 100 pixels).
        simplify (bool, optional): Whether to simplify contours (default: False).
        kernel_size (tuple, optional): Size of the morphological kernel (default: (5,5)).

    Note:
        - Preserves geospatial metadata (CRS, transform) from the input GeoTIFF.
        - Uses LZW compression for efficient storage of the output GeoTIFF.
        - Assumes the input mask is single-band (grayscale).
    """
    # Read GeoTIFF mask and metadata
    with rasterio.open(in_path) as src:
        mask = src.read(1)  # Read first band
        meta = src.meta.copy()

    # Binarize the mask to ensure binary values
    mask = (mask > 127).astype(np.uint8) * 255

    # Apply morphological operations with an elliptical kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Filter connected components by area
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered_mask = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == label] = 255

    # Optionally simplify contours
    if simplify and np.any(filtered_mask):
        contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        simplified = np.zeros_like(filtered_mask)
        for cnt in contours:
            epsilon = 0.05 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            cv2.drawContours(simplified, [approx], -1, 255, -1)
        filtered_mask = simplified

    # Save cleaned mask as GeoTIFF with updated metadata
    meta.update(dtype=rasterio.uint8, count=1, compress='lzw')
    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(filtered_mask, 1)


def _process_mask_worker(args):
    """
    Worker function for parallel cleaning of individual mask files.

    This function processes a single PNG mask by applying binarization, morphological operations,
    area filtering, and optional contour simplification. It is designed for use in parallel processing
    to handle large numbers of masks efficiently.

    Args:
        args (tuple): Tuple containing:
            - fname (str): Filename of the input mask.
            - inference_dir (str): Directory containing input masks.
            - cleaned_png_dir (str): Directory to save cleaned masks.
            - min_area (int): Minimum area for connected components.
            - simplify (bool): Whether to simplify contours.

    Note:
        - Skips processing if the input mask cannot be read.
        - Uses a fixed elliptical kernel (5x5) for morphological operations.
    """
    fname, inference_dir, cleaned_png_dir, min_area, simplify = args
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_path = os.path.join(inference_dir, fname)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: 
        return

    # Binarize and apply morphological operations
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Filter by connected component area
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered_mask = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            filtered_mask[labels == label] = 255

    # Simplify contours if needed
    if simplify and np.any(filtered_mask):
        contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        simplified = np.zeros_like(filtered_mask)
        for cnt in contours:
            epsilon = 0.05 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            cv2.drawContours(simplified, [approx], -1, 255, -1)
        filtered_mask = simplified

    # Save cleaned mask
    out_path = os.path.join(cleaned_png_dir, fname)
    cv2.imwrite(out_path, filtered_mask)


def process_mask_worker(args):
    """
    Wrapper function for parallel mask cleaning, calling clean_mask_file.

    This function prepares arguments for `clean_mask_file` and is used in parallel processing
    to clean individual PNG masks. It ensures consistent handling of arguments and return values.

    Args:
        args (tuple): Tuple containing:
            - fname (str): Filename of the input mask.
            - inference_dir (str): Directory containing input masks.
            - cleaned_png_dir (str): Directory to save cleaned masks.
            - min_area (int): Minimum area for connected components.
            - simplify (bool): Whether to simplify contours.

    Returns:
        bool: Result of clean_mask_file (True if successful, False if mask could not be read).
    """
    fname, inference_dir, cleaned_png_dir, min_area, simplify = args
    in_path = os.path.join(inference_dir, fname)
    out_path = os.path.join(cleaned_png_dir, fname)
    return clean_mask_file(in_path, out_path, min_area=min_area, simplify=simplify, kernel_size=(5,5))


def clean_merged_tif(merged_tif_path, cleaned_tif_path):
    """
    Clean a merged GeoTIFF mask with stricter parameters for final output.

    This function applies morphological operations and area filtering to a merged GeoTIFF mask,
    using a larger kernel and higher minimum area to focus on significant changes. It preserves
    geospatial metadata and saves the cleaned mask as a GeoTIFF.

    Args:
        merged_tif_path (str): Path to the input merged GeoTIFF mask.
        cleaned_tif_path (str): Path to save the cleaned GeoTIFF mask.

    Note:
        - Uses a larger kernel (9x9) and higher min_area (200) for stricter cleaning.
        - Simplification is disabled to preserve details in the final mask.
    """
    # Example: bigger kernel, higher min_area, and no simplification
    clean_geotiff_mask(
        in_path=merged_tif_path,
        out_path=cleaned_tif_path,
        min_area=200,          # bigger objects only
        simplify=False,         # maybe keep details
        kernel_size=(9,9)       # larger smoothing
    )


# --- Optimized Preprocessing Class with Full Coverage ---
class OptimizedPreprocess(ImageProcessor):
    """
    Preprocess GeoTIFF images by resampling and tiling for change detection.

    This class extends ImageProcessor to handle preprocessing of two GeoTIFF images (T1, T2),
    resampling them to a target pixel size, splitting them into tiles with multi-scale overlap,
    and generating a test list for the dataset. It uses parallel processing for efficiency and
    ensures geospatial metadata is preserved.

    Attributes:
        input_dir (str): Directory containing input GeoTIFFs.
        image_path_t1 (str): Path to the first input GeoTIFF (T1).
        image_path_t2 (str): Path to the second input GeoTIFF (T2).
        unique_filenames (set): Set of unique tile filenames generated.
        max_workers (int): Maximum number of parallel workers.
        chunk_size (int): Number of tile positions per batch.

    Args:
        input_dir (str): Directory containing input GeoTIFFs.
        output_dir (str): Directory for output tiles and dataset structure.
        max_workers (int, optional): Maximum parallel workers (default: CPU count - 1, capped at 8).
        chunk_size (int, optional): Number of tiles per batch (default: 200).
        scale_factors (List[float], optional): Scale factors for tiling (default: inherited from parent).
        **kwargs: Additional arguments passed to ImageProcessor.
    """
    def __init__(self, tif_1_original_dir: str, tif_2_original_dir: str, input_dir: str, output_dir: str, 
                 max_workers: int = None, chunk_size: int = 200, scale_factors: List[float] = None, **kwargs):
        # Initialize parent class with output directory and other parameters
        super().__init__(tif_1_original_dir, tif_2_original_dir, output_dir, **kwargs)
        # Store input directory and initialize paths for T1 and T2 images
        self.input_dir = input_dir
        self.image_path_t1 = None
        self.image_path_t2 = None
        # Track unique filenames for generated tiles
        self.unique_filenames = set()
        # Set maximum workers for parallel processing, capped for safety
        self.max_workers = max_workers or min(mp.cpu_count() - 1 if mp.cpu_count() > 1 else 1, 8)
        # Set chunk size for batching tile positions
        self.chunk_size = chunk_size
        # Override scale factors if provided
        self.scale_factors = scale_factors

    def _create_folder_structure(self):
        """
        Create directory structure for test dataset and file lists.

        Sets up directories for reference images (A), test images (B), labels, and test list
        to organize the output of the preprocessing pipeline.

        Note:
            - Uses exist_ok=True to avoid errors if directories already exist.
        """
        print("Creating GeoTIFF-based folder structure...")
        for path in [self.folder_a_dir, self.folder_b_dir, self.label_dir, self.list_dir]:
            os.makedirs(path, exist_ok=True)

    def _get_image_info(self, image_path: str) -> Tuple[int, int, str, dict]:
        """
        Extract metadata from a GeoTIFF image.

        Reads the width, height, and profile of a GeoTIFF, assigning a default image index for
        naming consistency. The profile includes essential metadata for output tiles.

        Args:
            image_path (str): Path to the input GeoTIFF.

        Returns:
            Tuple[int, int, str, dict]: Width, height, image index, and profile dictionary.

        Note:
            - Uses a default image index of "1" for simplicity.
            - Includes LZW compression in the profile for efficient storage.
        """
        with rasterio.open(image_path) as src:
            # Set default image index for naming
            image_index = "1"
            # Create profile with key metadata
            profile_dict = {
                'driver': 'GTiff', 'dtype': src.profile['dtype'], 'nodata': src.profile.get('nodata'),
                'count': src.profile['count'], 'crs': src.profile['crs'], 'compress': 'lzw'
            }
            return src.width, src.height, image_index, profile_dict

    def _tile_and_process_image_parallel(self, image_path: str, target_folder: str):
        """
        Split a GeoTIFF into tiles using parallel processing.

        This function generates tile positions, batches them, and processes them in parallel to
        create GeoTIFF tiles with correct geospatial metadata. It also updates the set of unique
        filenames for the test list.

        Args:
            image_path (str): Path to the input GeoTIFF.
            target_folder (str): Directory to save output tiles.

        Note:
            - Uses ProcessPoolExecutor for CPU-bound tile extraction.
            - Displays a progress bar for monitoring.
        """
        print(f"Starting parallel processing of {os.path.basename(image_path)}...")
        img_width, img_height, image_index, profile_dict = self._get_image_info(image_path)
        
        # Generate batches of tile positions for parallel processing
        position_chunks = create_tile_positions_batch(
            img_width, img_height, self.tile_size, self.scale_factors, self.chunk_size
        )
        
        print(f"Distributing {sum(len(c) for c in position_chunks)} tiles into {len(position_chunks)} chunks for {self.max_workers} workers...")
        
        # Prepare arguments for each chunk
        process_args = [
            (image_path, target_folder, self.label_dir, self.tile_size, chunk, image_index, profile_dict)
            for chunk in position_chunks
        ]
        
        # Process tiles in parallel and collect filenames
        all_filenames = []
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            with tqdm(total=len(process_args), desc=f"Processing {os.path.basename(image_path)}") as pbar:
                for filenames_chunk in executor.map(process_tile_chunk, process_args):
                    all_filenames.extend(filenames_chunk)
                    pbar.update(1)
        
        # Update set of unique filenames
        self.unique_filenames.update(all_filenames)
        print(f"Finished processing {os.path.basename(image_path)}, generated {len(all_filenames)} tiles.")

    def _generate_test_list(self):
        """
        Generate a test.txt file listing unique tile filenames.

        Writes the list of unique tile filenames to a text file for use in the dataset pipeline,
        ensuring consistent naming for paired images.

        Note:
            - Sorts filenames for deterministic output.
            - Saves to the list_dir defined in ImageProcessor.
        """
        print("Generating test.txt file list...")
        test_file_path = os.path.join(self.list_dir, "test.txt")
        with open(test_file_path, 'w') as f:
            for name in sorted(list(self.unique_filenames)):
                f.write(name + "\n")
        print(f"List of {len(self.unique_filenames)} unique tile pairs saved to {test_file_path}")
        
    def pixel_resampler(self, target_pixel_size=0.3):
        """
        Resample input GeoTIFFs to a target pixel size using GDAL.

        This function aligns and resamples two input GeoTIFFs to a consistent pixel size (e.g., 0.3 meters)
        using GDAL's gdalwarp command. It calculates a global bounding box to ensure alignment and
        updates the image_path_t1 and image_path_t2 attributes.

        Args:
            target_pixel_size (float, optional): Target pixel size in meters (default: 0.3).

        Raises:
            AssertionError: If exactly two GeoTIFFs are not found in the input directory.
            FileNotFoundError: If GDAL commands fail or input files are missing.

        Note:
            - Uses bilinear resampling for imagery and nearest-neighbor for masks.
            - Snaps bounding box to the target pixel size grid for alignment.
            - Sets nodata value to 255 for consistency.
        """
        assert target_pixel_size is not None, "target_pixel_size cannot be None"
        # Create output directory for resampled GeoTIFFs
        output_folder = Path(self.input_dir).parent / f"{Path(self.input_dir).name}-resampled"
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # Initialize global bounding box for alignment
        ulx_all = math.inf
        uly_all = -math.inf
        lrx_all = -math.inf
        lry_all = math.inf

        # Calculate global extent from all input GeoTIFFs
        for tif in glob.glob(os.path.join(self.input_dir, "*.tif")):
            info = subprocess.check_output(["gdalinfo", tif], text=True)
            for line in info.splitlines():
                if line.startswith("Upper Left"):
                    ulx, uly = [float(x.replace(",", "")) for x in line.split("(")[1].split(")")[0].split()]
                    ulx_all = min(ulx_all, ulx)
                    uly_all = max(uly_all, uly)
                elif line.startswith("Lower Right"):
                    lrx, lry = [float(x.replace(",", "")) for x in line.split("(")[1].split(")")[0].split()]
                    lrx_all = max(lrx_all, lrx)
                    lry_all = min(lry_all, lry)

        # Snap bounding box to target pixel size grid
        def snap_down(value, res):
            return math.floor(value / res) * res

        def snap_up(value, res):
            return math.ceil(value / res) * res

        ulx_all = snap_down(ulx_all, target_pixel_size)
        uly_all = snap_up(uly_all, target_pixel_size)
        lrx_all = snap_up(lrx_all, target_pixel_size)
        lry_all = snap_down(lry_all, target_pixel_size)

        print(f"Global extent: {ulx_all}, {lry_all}, {lrx_all}, {uly_all}")

        # Process each GeoTIFF (exactly two expected)
        for idx, tif_file in enumerate(glob.glob(os.path.join(self.input_dir, "*.tif"))):
            assert len(glob.glob(os.path.join(self.input_dir, "*.tif"))) == 2, "Input directory should contain exactly two TIF files"
            output_file = os.path.join(output_folder, os.path.basename(tif_file))
            
            # Extract current pixel size from gdalinfo
            tif_info = subprocess.check_output(["gdalinfo", tif_file], text=True)
            px_size = None
            for line in tif_info.splitlines():
                if "Pixel Size =" in line:
                    vals = line.split("(")[1].split(")")[0].split(",")
                    # Average x and y resolution
                    px_size = (abs(float(vals[0])) + abs(float(vals[1]))) / 2
                    break
            
            if px_size is None:
                print(f"⚠ Could not read pixel size for {tif_file}, skipping...")
                continue
            
            # Define nodata value for output
            nodata_value = 255
            
            # Build gdalwarp command based on whether resampling is needed
            if px_size is not None and abs(px_size - target_pixel_size) > 1e-5:
                # Resample to target pixel size
                cmd = [
                    "gdalwarp",
                    "-tr", str(target_pixel_size), str(target_pixel_size),
                    "-tap",
                    "-te", str(ulx_all), str(lry_all), str(lrx_all), str(uly_all),
                    "-r", "bilinear",
                    "-dstalpha",
                    "-overwrite",
                    tif_file,
                    output_file
                ]
                print(f"Resampling {os.path.basename(tif_file)} from {px_size} → {target_pixel_size}")
            else:
                # Align without resampling
                cmd = [
                    "gdalwarp",
                    "-tr", str(target_pixel_size), str(target_pixel_size),
                    "-tap",
                    "-te", str(ulx_all), str(lry_all), str(lrx_all), str(uly_all),
                    "-r", "near",
                    "-dstalpha",
                    "-overwrite",
                    tif_file,
                    output_file
                ]
                print(f"Aligning {os.path.basename(tif_file)} (already correct resolution)")
            
            # Execute GDAL command
            subprocess.run(cmd)
            # Assign resampled file paths to T1 or T2
            if idx == 0:
                self.image_path_t1 = output_file
            elif idx == 1:
                self.image_path_t2 = output_file
            

    def run(self):
        """
        Execute the full preprocessing pipeline.

        This function orchestrates the preprocessing steps: creating the folder structure,
        tiling both input GeoTIFFs (T1, T2), and generating a test list. It ensures all tiles
        are processed and saved with correct metadata.

        Note:
            - Assumes image_path_t1 and image_path_t2 are set by pixel_resampler.
            - Warns if no tiles are generated.
        """
        print(f"Starting optimized preprocessing with up to {self.max_workers} workers...")
        self._create_folder_structure()
        self._tile_and_process_image_parallel(self.image_path_t1, self.folder_a_dir)
        self._tile_and_process_image_parallel(self.image_path_t2, self.folder_b_dir)
        
        if not self.unique_filenames:
            print("Warning: No tiles were generated.")
            return
            
        self._generate_test_list()
        print("\nOptimized GeoTIFF preprocessing complete!")
        print(f"Total unique tile pairs: {len(self.unique_filenames)}")


# --- Post-processing Class (Handles PNG masks) ---
class Postprocess(ImageProcessor):
    """
    Post-process PNG prediction masks and merge them into a final GeoTIFF and shapefile.

    This class extends ImageProcessor to clean individual prediction masks, convert them to
    GeoTIFFs with geospatial metadata, merge them by scale, and produce a final merged GeoTIFF
    and shapefile for geospatial analysis. It uses parallel processing for efficiency and
    temporary directories for intermediate results.

    Attributes:
        inference_dir (str): Directory containing PNG prediction masks.
        min_area (int): Minimum area for connected components in mask cleaning.
        simplify (bool): Whether to simplify contours during cleaning.
        postprocess_temp_dir (str): Directory for temporary processing files.
        cleaned_png_dir (str): Directory for cleaned PNG masks.
        geotiff_by_scale_dir (str): Directory for GeoTIFFs by scale.
        merged_by_scale_dir (str): Directory for merged GeoTIFFs by scale.
        final_output_path (str): Path for the final merged GeoTIFF.

    Args:
        inference_dir (str): Directory with PNG prediction masks.
        output_dir (str): Root directory for output files.
        min_area_filter (int, optional): Minimum area for mask cleaning (default: 50).
        simplify_contours (bool, optional): Whether to simplify contours (default: True).
        scale_factors (List[float], optional): Scale factors for merging (default: inherited).
        **kwargs: Additional arguments passed to ImageProcessor.
    """
    def __init__(self, tif_1_original_dir: str, tif_2_original_dir: str, inference_dir: str, output_dir: str, min_area_filter: int = 50, simplify_contours: bool = True, scale_factors: List[float] = None, config: Config = None, **kwargs):
        # Initialize parent class with output directory and other parameters
        super().__init__(tif_1_original_dir, tif_2_original_dir, output_dir, **kwargs)
        # Store inference directory and post-processing parameters
        self.inference_dir = os.path.abspath(inference_dir)
        self.min_area = min_area_filter
        self.simplify = simplify_contours
        # Store scale factors
        self.scale_factors = scale_factors

        # Define temporary and output directories for post-processing
        self.postprocess_temp_dir = os.path.join(self.output_dir, "postprocess_temp")
        self.cleaned_png_dir = os.path.join(self.postprocess_temp_dir, "1_cleaned_pngs")
        self.geotiff_by_scale_dir = os.path.join(self.postprocess_temp_dir, "2_geotiffs_by_scale")
        self.merged_by_scale_dir = os.path.join(self.postprocess_temp_dir, "3_merged_by_scale")
        self.final_output_path = os.path.join(self.output_dir, "final_merged_change_mask.tif")
        self.config = config

    def _setup_temp_dirs(self):
        """
        Create temporary directories for post-processing intermediates.

        Sets up directories for cleaned PNGs, GeoTIFFs by scale, and merged GeoTIFFs to organize
        the post-processing workflow.

        Note:
            - Uses exist_ok=True to avoid errors if directories already exist.
        """
        print("Setting up temporary directories for post-processing...")
        for path in [self.cleaned_png_dir, self.geotiff_by_scale_dir, self.merged_by_scale_dir]:
            os.makedirs(path, exist_ok=True)

    def _clean_individual_masks_sequential(self):
        """
        Clean individual PNG prediction masks (non-parallel implementation).

        This function processes each PNG mask by applying binarization, morphological operations,
        area filtering, and optional contour simplification. It is a fallback implementation for
        cleaning masks sequentially.

        Note:
            - Uses a fixed 5x5 elliptical kernel for morphological operations.
            - Skips non-PNG files and invalid masks.
        """
        print(f"Step 1: Cleaning individual PNG masks from {self.inference_dir}...")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for fname in tqdm(os.listdir(self.inference_dir), desc="Cleaning masks"):
            if not fname.lower().endswith(".png"): continue
            mask = cv2.imread(os.path.join(self.inference_dir, fname), cv2.IMREAD_GRAYSCALE)
            if mask is None: continue
            
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            filtered_mask = np.zeros_like(mask, dtype=np.uint8)
            for label in range(1, num_labels):
                if stats[label, cv2.CC_STAT_AREA] >= self.min_area:
                    filtered_mask[labels == label] = 255
            if self.simplify and np.any(filtered_mask):
                contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                simplified = np.zeros_like(filtered_mask)
                for cnt in contours:
                    epsilon = 0.05 * cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    cv2.drawContours(simplified, [approx], -1, 255, -1)
                filtered_mask = simplified
            cv2.imwrite(os.path.join(self.cleaned_png_dir, fname), filtered_mask)

    def _clean_individual_masks(self):
        """
        Clean individual PNG prediction masks using parallel processing.

        This function processes PNG masks in parallel by applying binarization, morphological
        operations, area filtering, and optional contour simplification. It uses ProcessPoolExecutor
        for efficient CPU-bound processing.

        Note:
            - Limits to 16 workers for balanced performance.
            - Skips non-PNG files.
        """
        print(f"Step 1: Cleaning individual PNG masks from {self.inference_dir}...")

        # Filter for PNG files
        png_files = [f for f in os.listdir(self.inference_dir) if f.lower().endswith(".png")]

        # Prepare arguments for parallel processing
        args_list = [
            (fname, self.inference_dir, self.cleaned_png_dir, self.min_area, self.simplify)
            for fname in png_files
        ]

        # Process masks in parallel with a progress bar
        with ProcessPoolExecutor(max_workers=16) as ex:
            list(tqdm(ex.map(process_mask_worker, args_list), total=len(args_list)))

    def _merge_by_scale_factor_sequential(self):
        """
        Convert cleaned PNG masks to GeoTIFFs and merge them by scale (non-parallel implementation).

        This function converts cleaned PNG masks to GeoTIFFs using metadata from reference tiles,
        then merges them by scale factor using rasterio's merge function. It is a fallback
        implementation for sequential processing.

        Note:
            - Uses 'max' method for merging to prioritize detected changes.
            - Skips scales with no valid PNGs or reference GeoTIFFs.
        """
        print("Step 2: Georeferencing masks and merging by scale factor...")
        for scale in self.scale_factors:
            scale_suffix_png = f"_{int(scale*100)}.png"
            scale_suffix_tif = f"_{int(scale*100)}.tif"
            scale_id = f"scale_{int(scale*100)}"
            
            temp_geotiff_dir = os.path.join(self.geotiff_by_scale_dir, scale_id)
            os.makedirs(temp_geotiff_dir, exist_ok=True)
            print(f"  - Processing scale: {scale}x")

            # Convert PNGs to GeoTIFFs
            png_files = [f for f in os.listdir(self.cleaned_png_dir) if f.endswith(scale_suffix_png)]
            for fname_png in tqdm(png_files, desc=f"    Converting {scale_id}"):
                base_name = os.path.splitext(fname_png)[0]
                
                # Find reference GeoTIFF in A or B directory
                ref_tif_path = os.path.join(self.folder_a_dir, f"{base_name}.tif")
                if not os.path.exists(ref_tif_path):
                    ref_tif_path = os.path.join(self.folder_b_dir, f"{base_name}.tif")
                if not os.path.exists(ref_tif_path): continue

                with rasterio.open(ref_tif_path) as ref:
                    profile = ref.profile
                    profile.update({"count": 1, "dtype": rasterio.uint8, "nodata": 0})
                
                mask = np.array(Image.open(os.path.join(self.cleaned_png_dir, fname_png)))
                out_tif_path = os.path.join(temp_geotiff_dir, f"{base_name}.tif")
                with rasterio.open(out_tif_path, "w", **profile) as dst:
                    dst.write(mask.astype(rasterio.uint8), 1)
            
            # Merge GeoTIFFs for the current scale
            tif_to_merge = [os.path.join(temp_geotiff_dir, f) for f in os.listdir(temp_geotiff_dir) if f.endswith(".tif")]
            if not tif_to_merge: continue

            src_files = [rasterio.open(fp) for fp in tif_to_merge]
            mosaic, out_trans = merge(src_files, method='max')
            out_meta = src_files[0].meta.copy()
            out_meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": out_trans})
            intermediate_merge_path = os.path.join(self.merged_by_scale_dir, f"merged_{scale_id}_cleaned.tif")
            with rasterio.open(intermediate_merge_path, "w", **out_meta) as dest:
                dest.write(mosaic)
            print(f"    Saved intermediate merge: {intermediate_merge_path}")
            for src in src_files: src.close()

    def _merge_by_scale_factor(self):
        """
        Convert cleaned PNG masks to GeoTIFFs and merge by scale using parallel processing and GDAL.

        This function converts PNG masks to GeoTIFFs with geospatial metadata, builds a virtual
        raster (VRT) for each scale, merges them into a single GeoTIFF, and applies cleaning to
        the merged result. It uses ThreadPoolExecutor for conversion and GDAL for merging.

        Note:
            - Uses parallel processing for PNG-to-GeoTIFF conversion.
            - Applies stricter cleaning to merged GeoTIFFs via clean_merged_tif.
            - Skips scales with no valid PNGs or GeoTIFFs.
        """
        print("Step 2: Georeferencing masks and merging by scale factor...")

        for scale in self.scale_factors:
            scale_suffix_png = f"_{int(scale*100)}.png"
            scale_id = f"scale_{int(scale*100)}"

            # Create directory for GeoTIFFs at this scale
            temp_geotiff_dir = os.path.join(self.geotiff_by_scale_dir, scale_id)
            os.makedirs(temp_geotiff_dir, exist_ok=True)
            print(f"  - Processing scale: {scale}x")

            # Find PNGs for the current scale
            png_files = [f for f in os.listdir(self.cleaned_png_dir) if f.endswith(scale_suffix_png)]
            if not png_files:
                continue

            # Convert PNGs to GeoTIFFs in parallel
            def convert_png(fname_png):
                base_name = os.path.splitext(fname_png)[0]

                # Find reference GeoTIFF in A or B directory
                ref_tif_path = os.path.join(self.folder_a_dir, f"{base_name}.tif")
                if not os.path.exists(ref_tif_path):
                    ref_tif_path = os.path.join(self.folder_b_dir, f"{base_name}.tif")
                if not os.path.exists(ref_tif_path):
                    return None

                mask_path = os.path.join(self.cleaned_png_dir, fname_png)
                out_tif_path = os.path.join(temp_geotiff_dir, f"{base_name}.tif")

                # Read metadata from reference GeoTIFF
                with rasterio.open(ref_tif_path) as ref:
                    profile = ref.profile.copy()
                    profile.update({
                        "count": 1,
                        "dtype": rasterio.uint8,
                        "nodata": 0
                    })

                # Convert PNG to GeoTIFF
                mask = np.array(Image.open(mask_path))
                with rasterio.open(out_tif_path, "w", **profile) as dst:
                    dst.write(mask.astype(np.uint8), 1)

                return out_tif_path

            print("    Converting PNG → georeferenced GeoTIFF...")
            with ThreadPoolExecutor(max_workers=20) as ex:
                results = list(tqdm(ex.map(convert_png, png_files), total=len(png_files)))

            tif_to_merge = [p for p in results if p is not None]
            if not tif_to_merge:
                print(f"    No valid TIFFs found for scale {scale_id}. Skipping.")
                continue

            # Build virtual raster (VRT) for merging
            vrt_path = Path(temp_geotiff_dir) / f"{scale_id}.vrt"
            
            # Step 1: write the list of tifs to a text file
            list_file = vrt_path.parent / f"tif_list_{scale_id}.txt"
            with open(list_file, "w") as f:
                for tif in tif_to_merge:
                    f.write(f"{tif}\n")

            # Step 2: call gdalbuildvrt with the -input_file_list option
            subprocess.run(["gdalbuildvrt", "-input_file_list", str(list_file), str(vrt_path)], check=True)

            # Merge VRT into a single GeoTIFF
            merged_out = os.path.join(self.merged_by_scale_dir, f"merged_{scale_id}.tif")
            os.makedirs(self.merged_by_scale_dir, exist_ok=True)
            subprocess.run([
                "gdal_translate", vrt_path, merged_out,
                "-co", "COMPRESS=LZW",
                "-ot", "Byte",
                "-a_nodata", "0"
            ], check=True)
            
            # Clean the merged GeoTIFF with stricter parameters
            clean_merged_tif(merged_out, os.path.join(self.merged_by_scale_dir, f"merged_{scale_id}_cleaned.tif"))            

            print(f"    Saved merged TIFF: {merged_out}")

    def _final_merge_sequential(self):
        """
        Merge GeoTIFFs from all scales into a final GeoTIFF (non-parallel implementation).

        This function merges all scale-specific GeoTIFFs into a single final mask using rasterio's
        merge function with the 'max' method to prioritize detected changes.

        Note:
            - Skips if no intermediate GeoTIFFs are found.
            - Preserves metadata from the first GeoTIFF.
        """
        print("Step 3: Performing final merge of all scales...")
        tifs_to_merge = [os.path.join(self.merged_by_scale_dir, f) for f in os.listdir(self.merged_by_scale_dir) if f.endswith(".tif")]
        if not tifs_to_merge:
            print("Error: No intermediate rasters found to merge.")
            return

        src_files = [rasterio.open(fp) for fp in tifs_to_merge]
        final_mosaic, out_trans = merge(src_files, method='max')
        out_meta = src_files[0].meta.copy()
        out_meta.update({"height": final_mosaic.shape[1], "width": final_mosaic.shape[2], "transform": out_trans})
        with rasterio.open(self.final_output_path, "w", **out_meta) as dest:
            dest.write(final_mosaic)
        print(f"\nFinal merged mask saved to: {self.final_output_path}")
        for src in src_files: src.close()

    def _final_merge(self):
        """
        Merge GeoTIFFs from all scales into a final GeoTIFF using GDAL.

        This function builds a virtual raster (VRT) from scale-specific cleaned GeoTIFFs and
        translates it into a final merged GeoTIFF with LZW compression and a nodata value of 0.

        Note:
            - Uses GDAL for efficient merging of large rasters.
            - Skips if no cleaned GeoTIFFs are found.
        """
        print("Step 3: Performing final merge of all scales...")

        # Find cleaned GeoTIFFs from all scales
        tifs_to_merge = [
            os.path.join(self.merged_by_scale_dir, f)
            for f in os.listdir(self.merged_by_scale_dir)
            if f.endswith("_cleaned.tif")
        ]
        if not tifs_to_merge:
            print("Error: No intermediate rasters found to merge.")
            return

        # Build VRT for all scale-level GeoTIFFs
        vrt_path = os.path.join(self.merged_by_scale_dir, "final_merged.vrt")
        subprocess.run(["gdalbuildvrt", vrt_path] + tifs_to_merge, check=True)

        # Translate VRT to final GeoTIFF
        os.makedirs(os.path.dirname(self.final_output_path), exist_ok=True)
        subprocess.run([
            "gdal_translate", vrt_path, self.final_output_path,
            "-co", "COMPRESS=LZW",
            "-ot", "Byte",
            "-a_nodata", "0"
        ], check=True)

        print(f"\nFinal merged mask saved to: {self.final_output_path}")

    def shp_from_merged_tif(self):
        """
        Generate a shapefile from the final merged GeoTIFF mask.

        This function extracts shapes from the binary mask, converts them to Shapely geometries,
        and saves them as a GeoDataFrame in a shapefile format for geospatial analysis.

        Note:
            - Applies a small buffer (0.1) to avoid artifacts in geometries.
            - Filters shapes with a minimum area of 20 to reduce noise.
            - Preserves the CRS from the input GeoTIFF.
        """
        # Read the final merged mask
        with rasterio.open(self.final_output_path) as src:
            mask_data = src.read(1)
            mask_data = np.where(mask_data > 0, 1, 0).astype(np.uint8)  # Ensure binary
            transform = src.transform
            crs = src.crs

        # Extract shapes and convert to Shapely geometries
        shapely_polygons = []
        for geom, value in shapes(mask_data, mask=None, transform=transform):
            if value == 1:
                # Apply buffer to smooth artifacts
                shp = shape(geom).buffer(0.1, join_style='bevel', quad_segs=100)
                shapely_polygons.append(shp) if shp.area > 20 else None

        # Create GeoDataFrame and save to shapefile
        gdf = gpd.GeoDataFrame(geometry=shapely_polygons, crs=crs)
        shp_path = self.final_output_path.replace(".tif", ".shp")
        gdf.to_file(shp_path, driver="ESRI Shapefile")
        print(f"Shapefile saved to: {shp_path}")
        
    def generate_pinpoint(self):
        # ---------------- CONFIG ----------------
        # FINAL_SIZE = (430, 350)          # (width, height)
        FINAL_SIZE = self.config.final_size
        CROP_SIZE = (int(FINAL_SIZE[0] * 1.5), int(FINAL_SIZE[1] * 1.5))  # (645, 525)
        FILL_VALUE = 0

        CRS_RASTER = "EPSG:28992" # Amersfoort, hardcoded
        CRS_JSON = "EPSG:4326" # WGS84, hardcoded
        # ----------------------------------------

        DATE_RE = re.compile(r"(\d{8})")

        def extract_date_str(fname: str) -> str:
            """Extract YYYYMMDD as YYYY_M_D from filename."""
            m = DATE_RE.search(fname)
            if not m:
                raise ValueError(f"No YYYYMMDD in filename: {fname}")
            dt = datetime.strptime(m.group(1), "%Y%m%d")
            return f"{dt.year}_{dt.month}_{dt.day}"

        def ensure_uid_folder(uid: str, output_dir: Path) -> Path:
            p = output_dir / uid
            p.mkdir(exist_ok=True)
            return p

        def read_centroids(shp_path: Path) -> list[tuple[float, float]]:
            gdf = gpd.read_file(shp_path)
            return [(pt.x, pt.y) for pt in gdf.geometry.centroid]

        def safe_read_crop(src: rasterio.io.DatasetReader, x: float, y: float) -> np.ndarray:
            """
            Read a crop of size CROP_SIZE centered at (x, y) in raster CRS.
            Uses boundless=True + fill_value so edges are padded to full size.
            Returns array shaped (H, W, C) with dtype uint8.
            """
            half_w = CROP_SIZE[0] // 2
            half_h = CROP_SIZE[1] // 2

            row, col = src.index(x, y)
            window = Window(col - half_w, row - half_h, CROP_SIZE[0], CROP_SIZE[1])

            arr = src.read(window=window, boundless=True, fill_value=FILL_VALUE)
            arr = np.transpose(arr, (1, 2, 0))  # (C,H,W) -> (H,W,C)

            # Normalize channel count
            if arr.ndim == 3:
                if arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                elif arr.shape[2] == 2:
                    arr = arr[:, :, 0]
                elif arr.shape[2] >= 3:
                    arr = arr[:, :, :3]
            else:
                arr = np.squeeze(arr)

            return arr.astype(np.uint8)

        def save_resized_png(arr: np.ndarray, out_path: Path):
            img = Image.fromarray(arr)
            img = img.resize(FINAL_SIZE, Image.Resampling.LANCZOS)
            img.save(out_path)

        # def process(main_dir: Path, tif1: Path, tif2: Path, output_dir: Path = Path("output")):
        # output_dir.mkdir(exist_ok=True)
        shp_path = Path(self.output_dir) / "final_merged_change_mask.shp"

        # Read centroids (EPSG:28992)
        centroids = read_centroids(shp_path)

        # Extract dates from tif filenames
        date1 = extract_date_str(Path(self.tif_1_original_dir).name)
        date2 = extract_date_str(Path(self.tif_2_original_dir).name)
        
        final_output_dir = Path(self.output_dir).parent.parent / "detection_data" / f"{date1}_{date2}"
        final_output_dir.mkdir(parents=True, exist_ok=True)

        # Transformer to EPSG:4326
        transformer = Transformer.from_crs(CRS_RASTER, CRS_JSON, always_xy=True)

        metadata = []

        for idx, (x, y) in tqdm(enumerate(centroids, start=1), total=len(centroids), desc="Processing images", leave=False):
            uid = f"{idx:04d}"
            uid_folder = ensure_uid_folder(uid, final_output_dir)

            # Save metadata
            lon, lat = transformer.transform(x, y)
            metadata.append({
                "uid": uid,
                "coord_4326": [float(lon), float(lat)]
            })

            for tif_path, date_str in [(self.tif_1_original_dir, date1), (self.tif_2_original_dir, date2)]:
                out_png = uid_folder / f"{date_str}.png"
                with rasterio.open(tif_path) as src:
                    arr = safe_read_crop(src, x, y)
                    save_resized_png(arr, out_png)

        # Save metadata.json
        with open(final_output_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
            
        print("Post-processing complete. Output saved to:", final_output_dir)


    def run(self):
        """
        Execute the full post-processing pipeline.

        This function orchestrates the post-processing steps: cleaning individual masks, merging by
        scale, creating a final merged GeoTIFF, and generating a shapefile. It manages temporary
        directories and cleans up intermediates to save disk space.

        Note:
            - Removes temporary directories after completion (except commented-out lines).
            - Ensures all steps are executed in sequence for consistency.
        """
        if os.path.exists(self.postprocess_temp_dir):
            shutil.rmtree(self.postprocess_temp_dir)
        self._setup_temp_dirs()
        self._clean_individual_masks()
        self._merge_by_scale_factor()
        self._final_merge()
        # shutil.rmtree(self.postprocess_temp_dir)
        self.shp_from_merged_tif()
        self.generate_pinpoint()
        shutil.rmtree(self.output_dir)

        print("Temporary directories cleaned up. Post-processing complete.")


if __name__ == "__main__":
    """
    Main Execution Block

    This block serves as the entry point for the script when run directly. It demonstrates the
    usage of the OptimizedPreprocess and Postprocess classes with predefined paths for input
    GeoTIFFs and inference results. It performs preprocessing (resampling and tiling) and
    post-processing (mask cleaning, merging, and shapefile generation) if the required files
    and directories exist.

    Note:
        - Assumes exactly two input GeoTIFFs (T1, T2) are provided.
        - Uses conservative parallel processing settings (20 workers, 250 chunk size).
        - Skips steps if input files or inference results are missing.
    """
    # # Define paths for input GeoTIFFs and output directories
    # IMAGE_T1_PATH = '/mnt/d/Projects/QI47/2025_Projects/DigitalTwin/2_Repo/CFNet/data/custom-data/input/tif/09_1.tif'
    # IMAGE_T2_PATH = '/mnt/d/Projects/QI47/2025_Projects/DigitalTwin/2_Repo/CFNet/data/custom-data/input/tif/18_1.tif'
    # MAIN_OUTPUT_DIR = '/mnt/d/Projects/QI47/2025_Projects/DigitalTwin/2_Repo/CFNet/data/custom-data/test_datasets/oldambt_final_1'
    # INFERENCE_RESULTS_DIR = '/mnt/d/Projects/QI47/2025_Projects/DigitalTwin/2_Repo/CFNet/data/custom-data/test_datasets/oldambt_final_1/predictions/'
    
    # # Run preprocessing if input GeoTIFFs exist
    # print("--- RUNNING OPTIMIZED GEOTIFF PREPROCESSING ---")
    # if os.path.exists(IMAGE_T1_PATH) and os.path.exists(IMAGE_T2_PATH):
    #     preprocessor = OptimizedPreprocess(
    #         image_path_t1=IMAGE_T1_PATH,
    #         image_path_t2=IMAGE_T2_PATH,
    #         output_dir=MAIN_OUTPUT_DIR,
    #         max_workers=20,  # Very conservative
    #         chunk_size=250   # Small chunks
    #     )
    #     preprocessor.pixel_resampler(target_pixel_size=0.3)
    #     preprocessor.run()
        
    # else:
    #     print("INFO: PREPROCESSING SKIPPED. Input TIF files not found.")

    # # Run post-processing if inference results and preprocessed data exist
    # print("\n--- RUNNING POST-PROCESSING ---")
    # if os.path.exists(INFERENCE_RESULTS_DIR) and os.path.exists(os.path.join(MAIN_OUTPUT_DIR, 'test', 'A')):
    #     postprocessor = Postprocess(
    #         inference_dir=INFERENCE_RESULTS_DIR,
    #         output_dir=MAIN_OUTPUT_DIR,
    #         min_area_filter=100
    #     )
    #     postprocessor.run()
    # else:
    #     print("INFO: POST-PROCESSING SKIPPED. Inference results or preprocessed data not found.")