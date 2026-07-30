# NVIDIA GPU Programming Demo

This is a simple demonstration of GPU programming using PyTorch. The application showcases:
1. GPU availability checking
2. Matrix multiplication performance comparison between CPU and GPU
3. A simple neural network training on GPU

## Prerequisites

- Python 3.7 or higher
- NVIDIA GPU with CUDA support
- CUDA Toolkit installed
- PyTorch with CUDA support

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Running the Demo

Simply run the Python script:
```bash
python gpu_demo.py
```

The script will:
1. Check if CUDA is available and display GPU information
2. Perform matrix multiplication on both CPU and GPU to show the speed difference
3. Train a simple neural network on the GPU (if available)

## Expected Output

You should see output similar to:
```
NVIDIA GPU Programming Demo
==============================
CUDA is available! Using GPU: NVIDIA GeForce RTX XXXX
Number of GPUs: 1

CPU Matrix Multiplication Time: X.XXXX seconds
GPU Matrix Multiplication Time: X.XXXX seconds
Speedup: XX.XXx

Training neural network on GPU...
Training completed in X.XXXX seconds
```

## Notes

- The actual performance improvement will depend on your specific GPU model
- The matrix size and neural network parameters can be adjusted in the code
- If CUDA is not available, the script will still run but will only use CPU 