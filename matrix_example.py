import torch

def simple_matrix_example():
    # Create two small matrices
    matrix1 = torch.tensor([
        [1, 2, 3],
        [4, 5, 6]
    ], dtype=torch.float32)
    
    matrix2 = torch.tensor([
        [7, 8],
        [9, 10],
        [11, 12]
    ], dtype=torch.float32)
    
    print("Matrix 1 (2x3):")
    print(matrix1)
    print("\nMatrix 2 (3x2):")
    print(matrix2)
    
    # Perform matrix multiplication
    result = torch.mm(matrix1, matrix2)
    print("\nResult of multiplication (2x2):")
    print(result)
    
    # Show how it's calculated
    print("\nHow it's calculated:")
    print("First element (1,1): 1×7 + 2×9 + 3×11 =", 1*7 + 2*9 + 3*11)
    print("First element (1,2): 1×8 + 2×10 + 3×12 =", 1*8 + 2*10 + 3*12)
    print("Second element (2,1): 4×7 + 5×9 + 6×11 =", 4*7 + 5*9 + 6*11)
    print("Second element (2,2): 4×8 + 5×10 + 6×12 =", 4*8 + 5*10 + 6*12)

if __name__ == "__main__":
    simple_matrix_example() 