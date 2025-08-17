# split_images.py
# Purpose: Split large GeoTIFF and PNG images into smaller patches with overlap for machine learning tasks.
# Author: Shah Jawad Islam
# Created: August 12, 2025
# Last Modified: August 15, 2025

import os
from PIL import Image
import sys
import numpy as np
from tqdm import tqdm
import rasterio
from rasterio.windows import Window


# Increase maximum image size to handle large GeoTIFFs
Image.MAX_IMAGE_PIXELS = 933120000


def split_geotiff_with_overlap(image_path, output_png_folder, output_tif_folder, patch_size=1024, step_size=768):
    """
    Split a GeoTIFF image into smaller patches with overlap, saving as both GeoTIFF and PNG files.

    This function reads a GeoTIFF image, extracts patches of specified size with overlap, and saves them
    as GeoTIFFs (retaining geospatial metadata) and PNGs (for machine learning compatibility). It is
    designed for preprocessing large satellite or aerial imagery for tasks like change detection.

    Args:
        image_path (str): Path to the input GeoTIFF file.
        output_png_folder (str): Directory to save PNG patches.
        output_tif_folder (str): Directory to save GeoTIFF patches.
        patch_size (int, optional): Size of each patch (width and height). Defaults to 1024.
        step_size (int, optional): Step size between patches, determining overlap. Defaults to 768.

    Raises:
        FileNotFoundError: If the input GeoTIFF file or output directories are invalid.
        ValueError: If patch_size or step_size are non-positive or incompatible with image dimensions.
    """
    # Validate input file existence
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"GeoTIFF file not found: {image_path}")

    # Validate patch and step sizes
    if patch_size <= 0 or step_size <= 0:
        raise ValueError("patch_size and step_size must be positive")
    if step_size > patch_size:
        raise ValueError("step_size cannot be larger than patch_size")

    # Open GeoTIFF and read metadata
    with rasterio.open(image_path) as src:
        img_width = src.width
        img_height = src.height
        profile = src.profile

        # Validate image dimensions against patch size
        if img_width < patch_size or img_height < patch_size:
            raise ValueError(f"Image dimensions ({img_width}x{img_height}) are smaller than patch_size ({patch_size})")

        # Extract base filename without extension
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        count = 0

        # Iterate over image with overlapping windows
        for i in range(0, img_width - patch_size + 1, step_size):
            for j in range(0, img_height - patch_size + 1, step_size):
                # Define window for the current patch
                window = Window(i, j, patch_size, patch_size)
                transform = src.window_transform(window)
                tile = src.read(window=window)  # Read patch data (channels, height, width)

                # Update GeoTIFF profile for the patch
                profile.update({
                    "height": patch_size,
                    "width": patch_size,
                    "transform": transform
                })

                # Save patch as GeoTIFF to preserve geospatial metadata
                tif_path = os.path.join(output_tif_folder, f"{base_name}_{count}.tif")
                with rasterio.open(tif_path, "w", **profile) as dst:
                    dst.write(tile)

                # Convert patch to PNG for machine learning compatibility
                # Transpose from (channels, height, width) to (height, width, channels)
                png_path = os.path.join(output_png_folder, f"{base_name}_{count}.png")
                Image.fromarray(tile.transpose(1, 2, 0)).save(png_path)

                count += 1

    print(f"Done: {count} tiles created for {image_path}.")


def process_geotiff_folder(input_folder, output_png_folder, output_tif_folder):
    """
    Process all GeoTIFF files in a folder, splitting each into patches.

    This function iterates over all .tif files in the input folder, applies
    `split_geotiff_with_overlap` to each, and saves the resulting patches to the specified
    output directories.

    Args:
        input_folder (str): Directory containing input GeoTIFF files.
        output_png_folder (str): Directory to save PNG patches.
        output_tif_folder (str): Directory to save GeoTIFF patches.

    Raises:
        FileNotFoundError: If the input folder does not exist.
    """
    # Validate input folder
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    # Create output directories if they don't exist
    os.makedirs(output_png_folder, exist_ok=True)
    os.makedirs(output_tif_folder, exist_ok=True)

    # Filter for .tif files (case-insensitive)
    files = [f for f in os.listdir(input_folder) if f.lower().endswith(".tif")]

    # Process each GeoTIFF with a progress bar
    for filename in tqdm(files, desc="Tiling GeoTIFFs"):
        split_geotiff_with_overlap(
            os.path.join(input_folder, filename),
            output_png_folder,
            output_tif_folder
        )


def split_image_with_overlap(image_path, output_folder):
    """
    Split a 1024x1024 PNG image into 25 256x256 patches with 64-pixel overlap.

    This function crops a PNG image into smaller patches with a specified overlap, suitable for
    machine learning tasks requiring fixed-size inputs. The patch size and step size are scaled
    by a factor of 4 to handle larger images if needed.

    Args:
        image_path (str): Path to the input PNG image.
        output_folder (str): Directory to save the output patches.

    Raises:
        FileNotFoundError: If the input image or output folder is invalid.
        ValueError: If the image dimensions are incompatible with the expected patch size.
    """
    # Load the image
    img = Image.open(image_path)
    img_width, img_height = img.size

    # Validate input file existence
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Define patch and step sizes (scaled for flexibility)
    scale_factor = 4
    patch_size = 256 * scale_factor  # 1024 pixels
    step_size = 192 * scale_factor   # 768 pixels, yielding 64-pixel overlap

    # Validate image dimensions
    if img_width < patch_size or img_height < patch_size:
        raise ValueError(f"Image dimensions ({img_width}x{img_height}) are smaller than patch_size ({patch_size})")

    # Extract base filename without extension
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    count = 0

    # Iterate over image with overlapping windows to create 25 patches
    for i in range(0, img_width - patch_size + 1, step_size):
        for j in range(0, img_height - patch_size + 1, step_size):
            # Crop the patch from the image
            box = (i, j, i + patch_size, j + patch_size)
            part = img.crop(box)

            # Save the patch as a PNG
            output_path = os.path.join(output_folder, f"{base_name}_{count}.png")
            part.save(output_path)
            count += 1

    print(f"Image {image_path} split into {count} patches and saved to {output_folder}.")


def process_folder(input_folder, output_folder):
    """
    Process all PNG images in a folder, splitting each into patches with overlap.

    This function iterates over all .png files in the input folder, applies
    `split_image_with_overlap` to each, and saves the resulting patches to the output directory.

    Args:
        input_folder (str): Directory containing input PNG images.
        output_folder (str): Directory to save output patches.

    Raises:
        FileNotFoundError: If the input folder does not exist.
    """
    # Validate input folder
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Process each PNG file with a progress bar
    for filename in tqdm(os.listdir(input_folder), total=len(os.listdir(input_folder)), desc="Splitting PNG images"):
        if filename.lower().endswith('.png'):
            image_path = os.path.join(input_folder, filename)
            split_image_with_overlap(image_path, output_folder)


if __name__ == "__main__":
    """
    Entry point for the script, processing a folder of GeoTIFF images into patches.

    Expects three command-line arguments: input folder, output PNG folder, and output GeoTIFF folder.
    Calls `process_geotiff_folder` to split all GeoTIFFs in the input folder.
    """
    # Validate command-line arguments
    if len(sys.argv) != 4:  # Expect script name + 3 arguments
        print("Usage: python split_images.py <input_folder_path> <output_png_folder_path> <output_tif_folder_path>")
        sys.exit(1)

    # Extract and validate input arguments
    input_folder = sys.argv[1]
    output_png_folder = sys.argv[2]
    output_tif_folder = sys.argv[3]

    # Process the GeoTIFF folder
    process_geotiff_folder(input_folder, output_png_folder, output_tif_folder)