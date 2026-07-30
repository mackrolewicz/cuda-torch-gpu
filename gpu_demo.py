import torch
import numpy as np
import time

print("Starting program...")

def check_gpu_availability():
    """Check if CUDA is available and print GPU information."""
    print("Checking GPU availability...")
    try:
        if torch.cuda.is_available:
            print(f"CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")
            
            # Get CUDA device properties
            device = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device)
            
            # Print GPU information
            print(f"Streaming Multiprocessors (SMs): {props.multi_processor_count}")
            print(f"Note: RTX 4060 Laptop GPU has 3072 CUDA cores total")
            print(f"CUDA cores test: ", props.multi_processor_count * 32)
            print(f"Compute Capability: {props.major}.{props.minor}")
            print(f"Total Memory: {props.total_memory / 1024**3:.2f} GB")
            
            return True
        else:
            print("CUDA is not available. Using CPU.")
            return False
    except Exception as e:
        print(f"Error checking GPU: {e}")
        return False

def matrix_multiplication_demo():
    """Demonstrate the speed difference between CPU and GPU for matrix multiplication."""
    print("\nStarting matrix multiplication demo...")
    # Create large matrices
    size = 5000
    print(f"Creating {size}x{size} matrices...")
    
    # Create a small sample matrix to show the numbers
    sample_size = 3
    sample_matrix = torch.randn(sample_size, sample_size)
    print("\nSample of random numbers in matrix (3x3):")
    print(sample_matrix)
    print("\nThese are the kind of random numbers being generated in the larger matrices")
    
    # Run multiple times for average
    num_runs = 3
    cpu_times = []
    gpu_times = []
    
    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        matrix1 = torch.randn(size, size)
        matrix2 = torch.randn(size, size)
        matrix3 = torch.randn(size, size)
        
        # CPU computation
        print("Performing CPU computation...")
        start_time = time.time()
        cpu_result = torch.mm(matrix1, matrix2)
        cpu_time = time.time() - start_time
        cpu_times.append(cpu_time)
        print(f"CPU Matrix Multiplication Time: {cpu_time:.4f} seconds")
        
        if torch.cuda.is_available():
            print("Performing GPU computation...")
            # Move matrices to GPU
            matrix1_gpu = matrix1.cuda()
            matrix2_gpu = matrix2.cuda()
            matrix3_gpu = matrix3.cuda()
            
            # GPU computation
            start_time = time.time()
            gpu_result = torch.mm(matrix1_gpu, matrix2_gpu)
            gpu_result2 = torch.mm(gpu_result, matrix3_gpu)
            # Synchronize GPU
            torch.cuda.synchronize()
            gpu_time = time.time() - start_time
            gpu_times.append(gpu_time)
            print(f"GPU Matrix Multiplication Time: {gpu_time:.4f} seconds")
            print(f"Speedup: {cpu_time/gpu_time:.2f}x")
    
    # Calculate and print averages
    if cpu_times and gpu_times:
        avg_cpu_time = sum(cpu_times) / len(cpu_times)
        avg_gpu_time = sum(gpu_times) / len(gpu_times)
        avg_speedup = avg_cpu_time / avg_gpu_time
        print(f"\nAverage Results:")
        print(f"Average CPU Time: {avg_cpu_time:.4f} seconds")
        print(f"Average GPU Time: {avg_gpu_time:.4f} seconds")
        print(f"Average Speedup: {avg_speedup:.2f}x")




def neural_network_demo():
    """Demonstrate a simple neural network on GPU."""
    print("\nStarting neural network demo...")
    if not torch.cuda.is_available():
        print("GPU not available, skipping neural network demo")
        return
    
    # Create a simple neural network
    print("Creating neural network...")
    model = torch.nn.Sequential(
        torch.nn.Linear(1000, 500),
        torch.nn.ReLU(),
        torch.nn.Linear(500, 100)
    ).cuda()
    
    # Create random input data
    print("Generating random data...")
    input_data = torch.randn(100, 1000).cuda()
    target = torch.randn(100, 100).cuda()
    
    # Define loss function and optimizer
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Training loop
    print("Training neural network on GPU...")
    start_time = time.time()
    for epoch in range(100):
        optimizer.zero_grad()
        output = model(input_data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize()
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.4f} seconds")

def main():
    print("NVIDIA GPU Programming Demo")
    print("=" * 30)
    
    # Check GPU availability
    has_gpu = check_gpu_availability()
    
    # Run demos
    matrix_multiplication_demo()
    if has_gpu:
        neural_network_demo()

if __name__ == "__main__":
    main() 