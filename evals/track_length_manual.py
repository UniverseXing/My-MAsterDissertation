import pycolmap
import numpy as np
from scipy.spatial import KDTree

def reconstruct_track_length(model_path, dist_threshold=1.5):
    rec = pycolmap.Reconstruction(model_path)
    
    # 1. 提取所有 3D 点坐标
    p3d_ids = list(rec.points3D.keys())
    xyzs = np.array([rec.points3D[idx].xyz for idx in p3d_ids])
    
    # 记录每个 3D 点被观测到的次数
    # 初始设为 0
    hit_counts = {idx: 0 for idx in p3d_ids}

    # 2. 遍历每一张图像，进行反向投影匹配
    for img_id, image in rec.images.items():
        if not image.has_camera(): continue
        camera = rec.cameras[image.camera_id]
        
        # 获取该图中所有的 2D 特征点坐标，建立 KD-Tree 加速查找
        p2d_coords = np.array([p.xy for p in image.points2D])
        if len(p2d_coords) == 0: continue
        tree = KDTree(p2d_coords)
        
        # --- 修复部分开始 ---
        # 获取世界坐标系到相机坐标系的变换矩阵 (Rigid3d)
        cam_from_world = image.cam_from_world
        
        # 1. 外参变换：世界坐标 -> 相机坐标
        # image.cam_from_world 是一个 Rigid3d 对象，支持对 numpy 数组的批量乘法
        p3d_in_cam = image.cam_from_world * xyzs
        
        # 2. 深度过滤：只保留相机前方的点 (Z > 0)
        mask = p3d_in_cam[:, 2] > 0
        valid_indices = np.where(mask)[0]
        
        if len(valid_indices) == 0: continue
        
        # 3. 内参投影：相机坐标 -> 像素坐标
        # 使用 img_from_cam 替代原先的 world_to_image
        # 它会自动处理畸变模型（如 PINHOLE, OPENCV 等）
        projected_p2d = camera.img_from_cam(p3d_in_cam[valid_indices])
        
        # 在该图中查找距离最近的原始特征点
        distances, indices = tree.query(projected_p2d)
        
        # 如果距离小于阈值（例如1.5像素），则判定为一次有效观测
        for i, dist in enumerate(distances):
            if dist < dist_threshold:
                original_p3d_idx = p3d_ids[valid_indices[i]]
                hit_counts[original_p3d_idx] += 1

    # 提取最终的 track lengths
    final_tracks = np.array(list(hit_counts.values()))
    # 过滤掉 0 次观测的点（虽然理论上至少有 1 次）
    final_tracks = final_tracks[final_tracks > 0]
    
    return {
        "mean": np.mean(final_tracks),
        "total_points": len(final_tracks),
        "distribution": final_tracks
    }

# 对比实验
print("正在处理原版模型...")
orig_res = reconstruct_track_length("kitchen/txt2")
print("正在处理蒸馏版模型...")
distill_res = reconstruct_track_length("kitchen/sparse")

print(f"\n对比报告:")
print(f"原版 - 平均 Track Length: {orig_res['mean']:.2f}, 点云数: {orig_res['total_points']}")
print(f"蒸馏 - 平均 Track Length: {distill_res['mean']:.2f}, 点云数: {distill_res['total_points']}")