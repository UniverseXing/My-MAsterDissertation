import pycolmap
import numpy as np

reconstruction_ori = pycolmap.Reconstruction("./kitchen/sparse")
reconstruction_distill = pycolmap.Reconstruction("./kitchen_1/sparse")

errors_ori = []
errors_distill = []

for point3D_id_ori, point3D_ori in reconstruction_ori.points3D.items():
    # 获取该 3D 点在所有观测图像中的重投影误差
    errors_ori.append(point3D_ori.error)

for point3D_id_distill, point3D_distill in reconstruction_distill.points3D.items():
    # 获取该 3D 点在所有观测图像中的重投影误差
    errors_distill.append(point3D_distill.error)

mean_error_ori = np.mean(errors_ori)
std_error_ori = np.std(errors_ori)

mean_error_distill = np.mean(errors_distill)
std_error_distill = np.std(errors_distill)

print(f"{'指标':<15} | {'原版 VGGT':<15} | {'蒸馏版 VGGT':<15}")
print("-" * 50)
# print(f"平均重投影误差: {mean_error:.4f} px")
print(f"{'平均重投影误差':<15} | {mean_error_ori:.4f} px | {mean_error_distill:.4f} px")
print(f"{'平均重投影误差标准差':<15} | {std_error_ori:.4f} px | {std_error_distill:.4f} px")