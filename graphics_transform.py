import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def create_cube():
    # Define the 8 vertices of a cube
    vertices = torch.tensor([
        [-1, -1, -1],  # Vertex 0
        [ 1, -1, -1],  # Vertex 1
        [ 1,  1, -1],  # Vertex 2
        [-1,  1, -1],  # Vertex 3
        [-1, -1,  1],  # Vertex 4
        [ 1, -1,  1],  # Vertex 5
        [ 1,  1,  1],  # Vertex 6
        [-1,  1,  1]   # Vertex 7
    ], dtype=torch.float32)
    
    # Define the edges (which vertices are connected)
    edges = [
        (0,1), (1,2), (2,3), (3,0),  # Bottom face
        (4,5), (5,6), (6,7), (7,4),  # Top face
        (0,4), (1,5), (2,6), (3,7)   # Connecting edges
    ]
    
    return vertices, edges

def rotation_matrix(angle_x, angle_y, angle_z):
    # Convert angles to radians
    angle_x = torch.tensor(angle_x * np.pi / 180)
    angle_y = torch.tensor(angle_y * np.pi / 180)
    angle_z = torch.tensor(angle_z * np.pi / 180)
    
    # Create rotation matrices for each axis
    Rx = torch.tensor([
        [1, 0, 0],
        [0, torch.cos(angle_x), -torch.sin(angle_x)],
        [0, torch.sin(angle_x), torch.cos(angle_x)]
    ])
    
    Ry = torch.tensor([
        [torch.cos(angle_y), 0, torch.sin(angle_y)],
        [0, 1, 0],
        [-torch.sin(angle_y), 0, torch.cos(angle_y)]
    ])
    
    Rz = torch.tensor([
        [torch.cos(angle_z), -torch.sin(angle_z), 0],
        [torch.sin(angle_z), torch.cos(angle_z), 0],
        [0, 0, 1]
    ])
    
    # Combine rotations
    return torch.mm(torch.mm(Rz, Ry), Rx)

def scale_matrix(scale_x, scale_y, scale_z):
    return torch.tensor([
        [scale_x, 0, 0],
        [0, scale_y, 0],
        [0, 0, scale_z]
    ])

def translate_matrix(tx, ty, tz):
    return torch.tensor([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ])

def transform_cube(vertices, rotation_angles=(0, 0, 0), scale=(1, 1, 1), translation=(0, 0, 0)):
    # Apply rotation
    R = rotation_matrix(*rotation_angles)
    rotated = torch.mm(vertices, R)
    
    # Apply scaling
    S = scale_matrix(*scale)
    scaled = torch.mm(rotated, S)
    
    # Apply translation
    # For translation, we need to add a fourth coordinate (homogeneous coordinates)
    vertices_homogeneous = torch.cat([scaled, torch.ones(len(scaled), 1)], dim=1)
    T = translate_matrix(*translation)
    transformed = torch.mm(vertices_homogeneous, T)
    
    return transformed[:, :3]  # Return only x,y,z coordinates

def plot_cube(vertices, edges, title):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot edges
    for edge in edges:
        points = vertices[edge]
        ax.plot3D(points[:, 0], points[:, 1], points[:, 2], 'b-')
    
    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # Set equal aspect ratio
    ax.set_box_aspect([1,1,1])
    
    plt.show()

def main():
    # Create original cube
    vertices, edges = create_cube()
    
    # Plot original cube
    plot_cube(vertices, edges, "Original Cube")
    
    # Rotate cube (45 degrees around each axis)
    rotated = transform_cube(vertices, rotation_angles=(45, 45, 45))
    plot_cube(rotated, edges, "Rotated Cube (45°, 45°, 45°)")
    
    # Scale cube
    scaled = transform_cube(vertices, scale=(2, 1, 0.5))
    plot_cube(scaled, edges, "Scaled Cube (2x, 1x, 0.5x)")
    
    # Translate cube
    translated = transform_cube(vertices, translation=(2, 1, 0))
    plot_cube(translated, edges, "Translated Cube (2, 1, 0)")

if __name__ == "__main__":
    main() 