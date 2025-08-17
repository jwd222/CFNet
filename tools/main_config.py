# config.py
# Purpose: Programmatically manage configuration for the detection pipeline.
# Author: Shah Jawad Islam
# Created: August 13, 2025
# Last Modified: August 16, 2025

import os
import psutil
import pynvml
from pathlib import Path
import math

class Config:
    """
    Configuration class that dynamically adapts to system hardware for the detection pipeline.

    This class auto-configures GPU and CPU resources based on system inspection and
    a performance heuristic derived from known model behavior. It separates worker
    configurations for CPU-bound tasks (preprocessing) and GPU-bound data loading (inference).

    Attributes:
        data_dir (str): The root directory for all data and results.
        pred_dir (str): Path for prediction outputs.
        gpu (list[int]): The ID of the best available GPU. Empty list for CPU-only mode.
        batch_size (int): Optimal batch size for inference, calculated based on available VRAM.
        gpu_workers (int): Number of workers for the GPU's DataLoader during inference.
        cpu_workers (int): Number of workers for CPU-bound multiprocessing (pre/post-processing).
    """
    def __init__(self, data_dir: str):
        """
        Initializes the Config object.

        Args:
            data_dir (str): The root directory where all processing data and results will be stored.
        """
        if not data_dir:
            raise ValueError("data_dir must be provided.")
            
        # 1. Set up paths
        self.data_dir = data_dir
        self.pred_dir = str(Path(self.data_dir) / 'predictions')
        
        # 2 . Model path using the script path
        self.checkpoint = str(Path(__file__).parent.parent / 'checkpoints' / 'levir-cd.pth')
        assert Path(self.checkpoint).exists(), f"Model checkpoint not found: {self.checkpoint}"

        # 3. Dynamically configure hardware-dependent parameters
        self.setup_hardware_resources()
        
        # 4. Initialize other attributes as needed
        self.final_size = (430, 350)          # (width, height), hardcoded for now
        self.pixel_size = 0.3                 # meters per pixel
        
    def setup_hardware_resources(self):
        """
        Detects available hardware (CPU, GPU) and sets optimal parameters for different workloads.
        """
        # --- 1. CPU Worker Configuration (for Pre/Post-Processing) ---
        # Use a safe number of CPU cores for parallel processing tasks, leaving
        # resources for the OS and other processes.
        total_logical_cores = os.cpu_count()
        self.cpu_workers = max(1, total_logical_cores - 2) if total_logical_cores > 32 else min(20, total_logical_cores - 8)
        print(f"System CPU Info: {total_logical_cores} logical cores detected. "
              f"Setting cpu_workers to {self.cpu_workers} for pre/post-processing.")

        # --- 2. GPU, Batch Size, and GPU Worker Configuration (for Inference) ---
        # Set safe defaults for a CPU-only scenario
        self.gpu = []
        self.batch_size = 8
        self.gpu_workers = 8
        
        try:
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            if device_count == 0:
                print("No NVIDIA GPUs detected. Using CPU-only settings for inference.")
                return

            print(f"Found {device_count} NVIDIA GPU(s). Searching for the best one...")
            max_free_mem_gb = 0
            best_gpu_id = -1

            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                free_mem_gb = mem_info.free / (1024**3)
                print(f"  - GPU {i}: {pynvml.nvmlDeviceGetName(handle)} | Free Memory: {free_mem_gb:.2f} GB")
                if free_mem_gb > max_free_mem_gb:
                    max_free_mem_gb = free_mem_gb
                    best_gpu_id = i
            
            if best_gpu_id != -1:
                self.gpu = [best_gpu_id]
                print(f"Selected GPU {best_gpu_id} with {max_free_mem_gb:.2f} GB free memory for inference.")
                
                # --- HEURISTIC BASED ON YOUR 4070 (12GB) PERFORMANCE ---
                # Anchor point: 12GB VRAM supports batch_size=32 and gpu_workers=32.
                # Let's reserve 2GB for the model weights and CUDA context.
                BASE_VRAM_RESERVATION_GB = 2.0
                
                # This leaves 10GB of "usable" memory on your 12GB card for the data batch.
                # Calculate the scaling factor: 32 (batch size) / 10 (usable GB) = 3.2
                BATCH_SIZE_PER_USABLE_GB = 3.2
                
                # Calculate memory available for batching on the selected GPU
                usable_mem_for_batch = max_free_mem_gb - BASE_VRAM_RESERVATION_GB

                if usable_mem_for_batch > 1.0: # Require at least 1GB usable memory
                    # Calculate the theoretical batch size
                    raw_batch_size = usable_mem_for_batch * BATCH_SIZE_PER_USABLE_GB
                    self.batch_size = 2 ** math.floor(math.log2(max(4, int(raw_batch_size))))
                    
                    # Set gpu_workers based on this new batch size, but cap it by
                    # the system's available CPU workers to prevent bottlenecks.
                    self.gpu_workers = min(self.batch_size, 32) # Added a cap of 32 based on your example
                    
                    print(f"GPU-based settings: batch_size set to {self.batch_size}, gpu_workers set to {self.gpu_workers}.")
                else:
                    # Fallback for very low memory GPUs
                    self.batch_size = 4
                    self.gpu_workers = min(4, self.cpu_workers)
                    print(f"Warning: Low free VRAM. Using safe fallback: batch_size={self.batch_size}, gpu_workers={self.gpu_workers}.")

        except pynvml.NVMLError as error:
            print(f"Warning: Failed to access NVIDIA GPU. Using CPU-only settings for inference. Error: {error}")
        finally:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass

    def __str__(self):
        settings = "\n--- Configuration Settings ---\n"
        for attr, value in self.__dict__.items():
            settings += f"{attr:25}: {value}\n"
        settings += "----------------------------\n"
        return settings