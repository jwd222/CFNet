"""
Test Pipeline Module

This module orchestrates the end-to-end inference pipeline for a change detection system using the CFNet model.
It handles preprocessing of GeoTIFF input images (resampling and scaling), performs model inference on test data,
and applies post-processing to the prediction masks (e.g., filtering small areas). The pipeline is designed for
processing paired images (e.g., pre- and post-event satellite imagery) to detect changes, with support for multi-scale
processing and GPU acceleration.

Key Components:
- Configuration: Parses command-line arguments for paths, hardware, and hyperparameters.
- Preprocessing: Uses OptimizedPreprocess to resample and prepare GeoTIFFs for input.
- Dataset and DataLoader: Loads test data with custom normalization.
- Model Inference: Loads CFNet, performs forward passes, thresholds predictions, and saves binary masks as PNGs.
- Post-processing: Applies filters to refine predictions using Postprocess class.

The script assumes a directory structure with 'input' for raw GeoTIFFs, 'input-resampled' for processed inputs,
and creates 'predictions' for output masks. It skips preprocessing or post-processing if required directories are missing.

Usage:
Run as a standalone script with command-line arguments defined in Config class.
Example: python test_pipeline.py --data-dir /path/to/data --gpu 0 --batch-size 8 --checkpoint /path/to/model.pth

Note:
- Ensure exactly two resampled GeoTIFFs (T1 and T2) are present for normalization.
- Scale factors i.e. [0.75, 1, 1.5] are used for multi-scale processing to improve robustness.
- Mixed precision (autocast) is enabled for efficient GPU inference.
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Normalize
from tqdm import tqdm
from dataset.dataset import MyDataset
from dataset.calculate_mean_std import *
from model.CFNet import CFNet

import torch.nn as nn
from torch.amp import autocast
import torchvision.transforms.functional as TF

from pathlib import Path
import shutil

from tools.image_processor_tif import *
from tools.main_config import *


def test(config=None):
    """
    Perform inference on the test dataset using the CFNet model and save binary change detection masks.

    This function configures the environment for GPU usage, loads the test dataset with dynamic normalization
    if needed, initializes and loads the CFNet model (with multi-GPU support), and runs inference in evaluation
    mode. Predictions are thresholded to binary masks and saved as PNG files. It uses a progress bar for monitoring
    and mixed precision for optimized performance on GPUs.

    Args:
        config (Config, optional): Configuration object containing paths, GPU IDs, batch size, etc. Defaults to None,
            but in practice, it is provided from the main block.

    Returns:
        None: Saves prediction masks directly to the output directory specified in config.pred_dir.

    Raises:
        FileNotFoundError: If checkpoint file or input images are missing.
        ValueError: If GPU configuration or data paths are invalid.

    Note:
        - Assumes the test dataset has exactly two input images for mean/std calculation.
        - Threshold of 0.5 is applied to convert logits to binary masks (change/no-change).
        - Filenames for saved predictions are based on dataset names or batch indices.
    """
    # Extract and validate configuration parameters for data paths, output, hardware, and training settings
    data_path = config.data_dir
    output_dir = config.pred_dir
    gpus = str(config.gpu[0])
    if len(config.gpu) > 1:
        for gpu in config.gpu[1:]:
            gpus += f",{gpu}"
    batch_size = config.batch_size
    num_workers = config.gpu_workers
    checkpoint = config.checkpoint
    
    # Configure CUDA environment variables to specify visible GPUs and device ordering for consistent multi-GPU setup
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    
    # Instantiate the custom MyDataset for test mode, loading paired images and labels
    test_data = MyDataset(data_path, "test")
    
    # Dynamically compute and set normalization transforms if not predefined in the dataset
    # This ensures images are scaled to [0,1] with dataset-specific mean and std for better model performance
    print("Calculate mean and std for test data")
    input_images_dir = os.path.join(data_path, "input-resampled")
    input_images = os.listdir(input_images_dir)
    test_A_path = os.path.join(input_images_dir, input_images[0])
    test_B_path = os.path.join(input_images_dir, input_images[1])
    if test_data._normalize_A is None or test_data._normalize_B is None:
        A_mean, A_std = calculate_mean_std_tif(test_A_path)
        test_data._normalize_A = Normalize(mean=A_mean, std=A_std)
        
        B_mean, B_std = calculate_mean_std_tif(test_B_path)
        test_data._normalize_B = Normalize(mean=B_mean, std=B_std)    
    
    # Log the size of the test dataset to inform the user of the inference scope
    print("Test on {} image-pairs".format(len(test_data)))
    
    # Create a DataLoader for batched, parallel loading of test data without shuffling
    test_loader = DataLoader(test_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    # Determine the computation device, preferring the first GPU if available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Initialize the CFNet model architecture with 3 input channels (RGB) and 3 output classes (likely for change detection features)
    model = CFNet(3, 3)
    
    # Wrap the model in DataParallel for multi-GPU distribution if more than one GPU is detected
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)
    
    # Load pretrained weights from the checkpoint file if provided, ensuring model is ready for inference
    if checkpoint!=None:
        model.load_state_dict(torch.load(checkpoint,weights_only=False))
        print("Checkpoint {} succesfully loaded".format(checkpoint))
        
    # Transfer the model to the selected device and switch to evaluation mode (disables dropout, batch norm updates)
    model = model.to(device)
    model.eval()

    # Set up a progress bar for the inference loop using tqdm for visual feedback
    loop = tqdm(test_loader,position=0,leave=False)

    # Disable gradient computation to save memory and speed up inference
    with torch.no_grad():
        for batch_idx, (x1, x2, target, names) in enumerate(loop):
            # Transfer input tensors to the device and ensure float precision for model compatibility
            x1 = x1.to(device).float()
            x2 = x2.to(device).float()
            target = target.to(device).float()

            # Enable automatic mixed precision (AMP) for faster computation on supported hardware
            with autocast(device.type+":"+str(device.index)):
                y_change, _, _, _, _ = model(x1, x2, device)

            # Apply binary threshold to the change detection output for creating masks
            y_change = (y_change > 0.5).float()

            # Iterate over batch items to save individual prediction masks
            for i in range(y_change.size(0)):
                pred_img = TF.to_pil_image(y_change[i].cpu())  # Convert tensor to CPU and PIL image for saving
                filename = names[i] + ".png" if isinstance(names[i], str) else f"pred_{batch_idx}_{i}.png"
                pred_img.save(os.path.join(output_dir, filename))
                

def detection_main(tif_file_t1: str, tif_file_t2: str, output_dir: str):
    """
    Main Execution Function for Change Detection.
    ... (rest of the docstring) ...
    """
    # 1. Initialize the configuration programmatically
    # The new Config class takes the output_dir and handles the rest.
    config = Config(data_dir=output_dir)
    
    # Print the dynamically determined configuration for verification
    print(config)

    # Use Pathlib for robust, platform-independent directory and file path management
    MAIN_DIRECTORY = Path(config.data_dir)
    MAIN_DIRECTORY.mkdir(parents=True, exist_ok=True)

    # The config object now creates the pred_dir path, but we still need to ensure it exists.
    INFERENCE_RESULTS_DIR = Path(config.pred_dir)
    INFERENCE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    scale_factors = [0.75, 1, 1.5]
    
    # --- The rest of your function remains largely the same ---

    # Define and create the directory to hold the input TIFFs for preprocessing
    INPUT_DIR = MAIN_DIRECTORY / 'input'
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy the provided TIFF files into the designated 'input' directory
    try:
        shutil.copy(tif_file_t1, INPUT_DIR)
        shutil.copy(tif_file_t2, INPUT_DIR)
    except Exception as e:
        print(f"An error occurred while copying files: {e}")
        return

    # Initiate optimized preprocessing for GeoTIFF inputs
    print("--- RUNNING OPTIMIZED GEOTIFF PREPROCESSING ---")
    if INPUT_DIR.exists():
        preprocessor = OptimizedPreprocess(
            tif_1_original_dir=tif_file_t1,
            tif_2_original_dir=tif_file_t2,
            input_dir=str(INPUT_DIR),
            output_dir=str(MAIN_DIRECTORY),
            # Use the dynamically set number of workers from the config object
            max_workers=config.cpu_workers,
            chunk_size=250,
            scale_factors=scale_factors
        )
        preprocessor.pixel_resampler(target_pixel_size=config.pixel_size)
        preprocessor.run()
        
    else:
        print("INFO: PREPROCESSING SKIPPED. Input TIF files not found.")
        
    test(config=config)
    
    # Initiate post-processing on inference results if required directories exist
    print("\n--- RUNNING POST-PROCESSING ---")
    # Apply post-processing to refine predictions
    if INFERENCE_RESULTS_DIR.exists():
        postprocessor = Postprocess(
            tif_1_original_dir=tif_file_t1,
            tif_2_original_dir=tif_file_t2,
            inference_dir=str(INFERENCE_RESULTS_DIR),
            output_dir=str(MAIN_DIRECTORY),
            min_area_filter=20,
            scale_factors=scale_factors,
            config=config
        )
        postprocessor.run()
    else:
        print("INFO: POST-PROCESSING SKIPPED. Inference results or preprocessed data not found.")
        

if __name__ == "__main__":
    # """
    # Main Execution Block

    # This block serves as the entry point for the script when run directly. It initializes the configuration,
    # sets up directories for preprocessing and inference results, handles optional preprocessing of GeoTIFF inputs,
    # runs the test function for model inference, and applies post-processing to refine predictions. It uses Path
    # for cross-platform path handling and conditional logic to skip steps if directories or files are missing.

    # The pipeline supports multi-scale processing with predefined scale factors for improved accuracy in change detection.
    # Preprocessing includes pixel resampling to a uniform resolution (0.3 meters), while post-processing filters out
    # small areas (min_area_filter=20) to reduce noise in masks.

    # Note:
    #     - Assumes 'input' directory contains raw GeoTIFFs (T1 and T2).
    #     - Creates 'predictions' directory if not present.
    #     - Raises FileNotFoundError if resampled TIFFs are missing during preprocessing.
    # """
    # # Parse command-line arguments and create a Config object to hold all settings
    # config = Config()
    
    # # Use Pathlib for robust, platform-independent directory and file path management
    # MAIN_DIRECTORY = Path(config.data_dir)
    # scale_factors = [0.75, 1, 1.5]
    
    # # Define directories for preprocessing (same as main) and inference outputs
    # PREPROCESS_DIR = MAIN_DIRECTORY
    # INFERENCE_RESULTS_DIR = MAIN_DIRECTORY / 'predictions'
    # if not INFERENCE_RESULTS_DIR.exists():    
    #     INFERENCE_RESULTS_DIR.mkdir(parents=True)
        
    # # Update the config with the string path to the predictions directory for use in test function
    # config.pred_dir = str(INFERENCE_RESULTS_DIR)
    
    # # Initiate optimized preprocessing for GeoTIFF inputs if the 'input' directory exists
    # print("--- RUNNING OPTIMIZED GEOTIFF PREPROCESSING ---")
    # if (MAIN_DIRECTORY / 'input').exists():
    #     preprocessor = OptimizedPreprocess(
    #         input_dir=str(MAIN_DIRECTORY / 'input'),
    #         output_dir=str(PREPROCESS_DIR),
    #         max_workers=20,  # Limit workers to 20 for balanced parallel processing without overwhelming system resources
    #         chunk_size=250,   # Use small chunk size (250) to manage memory usage during large image processing
    #         scale_factors=scale_factors
    #     )
    #     # Resample input images to a target pixel size of 0.3 meters for consistent resolution across datasets
    #     preprocessor.pixel_resampler(target_pixel_size=0.3)
    #     if not preprocessor.image_path_t1 is not None or not preprocessor.image_path_t2 is not None:
    #         # Collect paths to resampled TIFF files assuming exactly two (T1 and T2) are present
    #         tmp_tif = []
    #         if (MAIN_DIRECTORY / 'input-resampled').exists():
    #             for tif in (MAIN_DIRECTORY / 'input-resampled').iterdir():
    #                 if tif.name.endswith('.tif'):
    #                     tmp_tif.append(tif) 
    #             IMAGE_T1_PATH = tmp_tif[0]
    #             IMAGE_T2_PATH = tmp_tif[1]
    #         else:
    #             raise FileNotFoundError('No resampled tif files found')
    #     # Execute the full preprocessing workflow (e.g., splitting, scaling)
    #     preprocessor.run()
        
    # else:
    #     print("INFO: PREPROCESSING SKIPPED. Input TIF files not found.")
        
    # # Call the test function to perform model inference and save predictions
    # test(config=config)
    

    # # Initiate post-processing on inference results if required directories exist
    # print("\n--- RUNNING POST-PROCESSING ---")
    # if INFERENCE_RESULTS_DIR.exists() and (PREPROCESS_DIR / 'test' / 'A').exists():
    #     postprocessor = Postprocess(
    #         inference_dir=str(INFERENCE_RESULTS_DIR),
    #         output_dir=str(PREPROCESS_DIR),
    #         min_area_filter=20,
    #         scale_factors=scale_factors
    #     )
    #     # Run post-processing to refine masks, such as merging multi-scale predictions and filtering small changed areas
    #     postprocessor.run()
    # else:
    #     print("INFO: POST-PROCESSING SKIPPED. Inference results or preprocessed data not found.")
    tif_file_t1 = r"D:\Projects\QI47\2025_Projects\DigitalTwin\2_Repo\CFNet\data\alkmaar_data\20240514_111654_SVNEO-02_RGB_clip_20250814132732.tif"
    tif_file_t2 = r"D:\Projects\QI47\2025_Projects\DigitalTwin\2_Repo\CFNet\data\alkmaar_data\20250111_105321_PNEO-03_1_1_RGB_clip_20250814132358.tif"
    output_dir = r"D:\Projects\QI47\2025_Projects\DigitalTwin\4_Delivery\Digital-Twin-Phase-III-EPP\data\detection_output_tmp\20240514_111654_SVNEO-02_RGB_clip_20250814132732_20250111_105321_PNEO-03_1_1_RGB_clip_20250814132358"
    
    detection_main(tif_file_t1, tif_file_t2, output_dir)