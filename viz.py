# import trimesh
# import open3d as o3d
# import numpy as np

# # Load the GLB file
# glb_path = "glbscene_50_All_maskbFalse_maskwFalse_camTrue_skyFalse_predDepthmap_and_Camera_Branch.glb"
# mesh = trimesh.load(glb_path)

# # Extract point cloud from scene
# all_vertices = []
# all_colors = []

# if isinstance(mesh, trimesh.Scene):
#     for name, geometry in mesh.geometry.items():
#         if hasattr(geometry, 'vertices'):
#             all_vertices.append(np.array(geometry.vertices))
#             if hasattr(geometry, 'visual') and hasattr(geometry.visual, 'vertex_colors'):
#                 colors = np.array(geometry.visual.vertex_colors)[:, :3]
#                 all_colors.append(colors)
#             else:
#                 all_colors.append(np.ones((len(geometry.vertices), 3), dtype=np.uint8) * 128)
# else:
#     all_vertices.append(np.array(mesh.vertices))

# all_vertices = np.concatenate(all_vertices, axis=0)
# all_colors = np.concatenate(all_colors, axis=0)

# print(f"Total points: {len(all_vertices)}")

# # Save as PLY
# pcd = o3d.geometry.PointCloud()
# pcd.points = o3d.utility.Vector3dVector(all_vertices)
# pcd.colors = o3d.utility.Vector3dVector(all_colors / 255.0)

# o3d.io.write_point_cloud("reconstruction.ply", pcd)
# print("Saved to reconstruction.ply")

# # Visualize
# o3d.visualization.draw_geometries(
#     [pcd],
#     window_name="MASt3R Reconstruction",
#     width=1280,
#     height=720
# )

import open3d as o3d

pcd = o3d.io.read_point_cloud("/home/praks/drone/reconstruction_allpoints.ply")
print(f"Total points: {len(pcd.points):,}")

o3d.visualization.draw_geometries(
    [pcd],
    window_name="VGGT Reconstruction",
    width=1280,
    height=720,
    point_show_normal=False
)