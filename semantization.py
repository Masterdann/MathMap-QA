import os
import json
import numpy as np
import open3d as o3d
import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image
from sklearn.mixture import GaussianMixture
from alignment import read_rgbd_pairs, intrinsics

# Carga Mask R-CNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval().to(device)

def project_pixel_to_3d(u, v, depth, intr):
    fx, fy = intr.get_focal_length()
    cx, cy = intr.get_principal_point()
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z])

def main():
    root = "data/rgbd_dataset_freiburg1_xyz"
    pairs = read_rgbd_pairs(root, max_frames=40)
    centroids = []

    # Tomamos los primeros 20 frames
    for rgb_rel, depth_rel in pairs[:20]:
        rgb = Image.open(os.path.join(root, rgb_rel)).convert("RGB")
        depth_im = np.asarray(o3d.io.read_image(os.path.join(root, depth_rel))).astype(np.float32) / 5000.0

        img_tensor = F.to_tensor(rgb).to(device)
        with torch.no_grad():
            preds = model([img_tensor])[0]

        # Filtrar detecciones con score >0.8 y quedarnos con 4
        kept = []
        for box, score, lbl in zip(preds["boxes"], preds["scores"], preds["labels"]):
            if score < 0.8: continue
            kept.append((box.cpu().numpy(), lbl.item()))
            if len(kept) == 4:
                break

        for box, lbl in kept:
            u = (box[0] + box[2]) / 2
            v = (box[1] + box[3]) / 2
            z = depth_im[int(v), int(u)]
            if z == 0:
                continue
            pt3 = project_pixel_to_3d(u, v, z, intrinsics)
            centroids.append({"label": int(lbl), "point": pt3.tolist()})

        if len(centroids) >= 4:
            break

    if len(centroids) < 4:
        print("❌ No se obtuvieron 4 centroides válidos.")
        return

    # Ajustar GMM
    pts = np.array([c["point"] for c in centroids[:4]])
    gmm = GaussianMixture(n_components=4, covariance_type='full').fit(pts)
    means = gmm.means_.tolist()
    covs = gmm.covariances_.tolist()

    # Guardar resultados en JSON
    out = {
        "centroids": centroids[:4],
        "gmm": {"means": means, "covariances": covs}
    }
    with open("semantization.json", "w") as f:
        json.dump(out, f, indent=2)

    # Imprimir resumen
    print("✅ Semantización completada:")
    for i, c in enumerate(centroids[:4]):
        print(f"  Objeto {i+1}: label={c['label']}  centroide={np.array(c['point'])}")
    print("\nGMM Means:")
    for m in means:
        print(f"  {np.array(m)}")
    print("\nGMM Covariances (resumido por trace):")
    for cov in covs:
        print(f"  trace={np.trace(cov):.4f}")

    print("\nLos resultados se guardaron en semantization.json")

if __name__ == "__main__":
    main()
