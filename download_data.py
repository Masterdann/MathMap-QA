import os
import urllib.request
import tarfile

URL = "https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"
OUT = "data/rgbd_dataset_freiburg1_xyz.tgz"

os.makedirs("data", exist_ok=True)
print("Descargando datos...")
urllib.request.urlretrieve(URL, OUT)
print("Descomprimiendo...")
with tarfile.open(OUT, "r:gz") as tar:
    tar.extractall(path="data")
print("¡Listo! Datos en data/rgbd_dataset_freiburg1_xyz/")
