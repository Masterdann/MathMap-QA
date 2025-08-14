import os
import numpy as np
import open3d as o3d

# Parámetros intrínsecos para TUM fr1 (fijos)
intrinsics = o3d.camera.PinholeCameraIntrinsic()
intrinsics.set_intrinsics(
    width=640, height=480,
    fx=517.3, fy=516.5,
    cx=318.6, cy=255.3
)

def read_rgbd_pairs(root, max_frames=40):
    # Carga timestamps y archivos de rgb/depth
    def parse_list(fname):
        entries = []
        with open(fname, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) >= 2:
                    entries.append((float(parts[0]), parts[1]))
        return entries

    rgb_list = parse_list(os.path.join(root, "rgb.txt"))
    depth_list = parse_list(os.path.join(root, "depth.txt"))

    # Emparejar por timestamp simple: para cada rgb buscar depth más cercano
    pairs = []
    d_idx = 0
    for t_rgb, rgb_path in rgb_list:
        while d_idx + 1 < len(depth_list) and abs(depth_list[d_idx+1][0] - t_rgb) < abs(depth_list[d_idx][0] - t_rgb):
            d_idx += 1
        t_depth, depth_path = depth_list[d_idx]
        pairs.append((rgb_path, depth_path))
        if len(pairs) >= max_frames:
            break
    return pairs  # lista de (rgb relative, depth relative)

def build_point_cloud_from_pairs(root, pairs):
    pcd = o3d.geometry.PointCloud()
    for rgb_rel, depth_rel in pairs:
        rgb = o3d.io.read_image(os.path.join(root, rgb_rel))
        depth = o3d.io.read_image(os.path.join(root, depth_rel))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb, depth,
            depth_scale=5000.0,  # TUM usa 5000
            depth_trunc=3.0,
            convert_rgb_to_intensity=False
        )
        temp = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, intrinsics
        )
        # transformar Y hacia arriba (coherencia con visualización)
        temp.transform([[1, 0, 0, 0],
                        [0, -1, 0, 0],
                        [0, 0, -1, 0],
                        [0, 0, 0, 1]])
        pcd += temp
    # Filtrar y bajar resolución
    pcd = pcd.voxel_down_sample(voxel_size=0.02)
    pcd.estimate_normals()
    return pcd

def compute_procrustes(A, B):
    """
    Dado A, B correspondidos (Nx3), calcula R,t que minimiza ||R B + t - A||.
    Fórmula standard: centrar, SVD de H = (B_centered)^T (A_centered)
    """
    assert A.shape == B.shape
    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)
    A_c = A - centroid_A
    B_c = B - centroid_B

    H = B_c.T @ A_c  # 3x3
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # corregir reflexión si existe
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = centroid_A - R @ centroid_B
    return R, t

def rms_error(A, B):
    return np.sqrt(np.mean(np.sum((A - B)**2, axis=1)))

def main():
    root = "data/rgbd_dataset_freiburg1_xyz"
    if not os.path.isdir(root):
        print(f"No se encuentra la carpeta de datos en {root}")
        return

    pairs = read_rgbd_pairs(root, max_frames=40)
    # dividir en dos mitades
    half = len(pairs) // 2
    base_pairs = pairs[:half]
    target_pairs = pairs[half:]

    print(f"Construyendo nube base con {len(base_pairs)} frames y target con {len(target_pairs)} frames...")
    base_pcd = build_point_cloud_from_pairs(root, base_pairs)
    target_pcd = build_point_cloud_from_pairs(root, target_pairs)

    # Registro ICP para obtener correspondencias iniciales
    threshold = 0.05  # distancia máxima para correspondencia
    print("Corriendo ICP para obtener correspondencias iniciales...")
    icp_result = o3d.pipelines.registration.registration_icp(
        target_pcd, base_pcd, threshold,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    corres = np.asarray(icp_result.correspondence_set)
    if len(corres) == 0:
        print("No se obtuvieron correspondencias. Ajusta el threshold o revisa las nubes.")
        return

    # Extraer los puntos correspondientes
    target_pts = np.asarray(target_pcd.points)[corres[:, 0]]
    base_pts = np.asarray(base_pcd.points)[corres[:, 1]]

    # Error antes de Procrustes (usando correspondencias)
    err_before = rms_error(base_pts, target_pts)
    print(f"RMS error antes de Procrustes: {err_before:.6f}")

    # Calcular transformada rígida con SVD
    R, t = compute_procrustes(base_pts, target_pts)
    # Aplicar a todos los puntos de target
    transformed_target = (R @ np.asarray(target_pcd.points).T).T + t

    # Error entre correspondencias después
    transformed_corr = (R @ target_pts.T).T + t
    err_after = rms_error(base_pts, transformed_corr)
    print(f"RMS error después de Procrustes: {err_after:.6f}")

    # Guardar la nube transformada para visualización
    aligned_pcd = o3d.geometry.PointCloud()
    aligned_pcd.points = o3d.utility.Vector3dVector(transformed_target)
    aligned_pcd.colors = target_pcd.colors  # conservar colores
    o3d.io.write_point_cloud("target_aligned.ply", aligned_pcd)
    o3d.io.write_point_cloud("base.ply", base_pcd)
    print("Guardado: base.ply y target_aligned.ply")

if __name__ == "__main__":
    main()
