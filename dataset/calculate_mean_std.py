import cv2
import numpy as np
import os
from tqdm import tqdm

def calculate_mean_std(image_path):
    """Calculates the mean and standard deviation of an image

    Args:
        image_path: Path to the image

    Returns:
        tuple: A tuple containing the mean and standard deviation (both 3-element vectors)
    """

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean, std = cv2.meanStdDev(img.astype(np.float64))
    return mean, std

def calculate_mean_std_tif(image_path):
    """
    Calculate the mean and standard deviation of an image's RGB channels, normalized to [0, 1].

    This function reads a TIFF image, converts it to RGB color space, computes the mean and
    standard deviation for each channel, and normalizes the results to a 0–1 scale. The output
    is suitable for tasks like image preprocessing or normalization in machine learning pipelines.

    Args:
        image_path (str): Path to the input TIFF image file.

    Returns:
        tuple: A tuple containing two lists:
            - mean (list): Mean values for each RGB channel, normalized to [0, 1].
            - std (list): Standard deviation values for each RGB channel, normalized to [0, 1].

    Raises:
        FileNotFoundError: If the image file at `image_path` cannot be found or read.
        ValueError: If the image is empty or invalid.

    Example:
        >>> mean, std = calculate_mean_std_tif("sample.tif")
        >>> print(mean, std)
        [0.45, 0.50, 0.55], [0.20, 0.22, 0.25]
    """
    # Load the image from the specified path
    img = cv2.imread(image_path)
    
    # Validate that the image was successfully loaded
    if img is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")
    
    # Convert BGR (OpenCV default) to RGB for consistent color channel ordering
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert image to float64 for precise mean and standard deviation calculations
    img_float = img.astype(np.float64)
    
    # Compute mean and standard deviation for each channel
    mean, std = cv2.meanStdDev(img_float)
    
    # Flatten arrays from shape (3,1) to (3,) and normalize to [0, 1] by dividing by 255
    mean = mean.flatten() / 255.0
    std = std.flatten() / 255.0
    
    # Convert numpy arrays to lists for easier serialization and compatibility
    return mean.tolist(), std.tolist()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Calculate mean and std of images in a folder.')
    parser.add_argument('folder_path', type=str, help='Path to the image folder')
    args = parser.parse_args()

    total_mean = np.zeros([3,])  # Ensure correct initialization
    total_std = np.zeros([3,])
    image_count = 0

    for filename in os.listdir(args.folder_path):
        if filename.endswith(".png"):
            image_path = os.path.join(args.folder_path, filename)
            mean, std = calculate_mean_std(image_path)
            total_mean += mean[:,0]
            total_std += std[:,0]
            image_count += 1

    mean = total_mean / image_count
    std = total_std / image_count

    print("mean:", mean / 255.0)
    print("std:", std / 255.0)