import pycolmap
import numpy as np
import matplotlib.pyplot as plt

def get_track_stats(model_path):
    # 加载重建模型
    reconstruction = pycolmap.Reconstruction(model_path)
    
    # 提取每个 3D 点的 track length (即观测到该点的图像数量)
    track_lengths = []
    for point3D_id, point3D in reconstruction.points3D.items():
        track_lengths.append(point3D.track.length())
    
    track_lengths = np.array(track_lengths)
    mean = np.mean(track_lengths)
    # --- 新增逻辑 ---
    # 计算 track_length 大于 3 的数量
    count_gt_3 = np.sum(track_lengths >mean)
    # ----------------
    
    stats = {
        "mean": mean,
        "median": np.median(track_lengths),
        "min": np.min(track_lengths),
        "max": np.max(track_lengths),
        "total_points": len(track_lengths),
        "points_gt_avg": count_gt_3,  # 将结果存入字典
        "raw_data": track_lengths
    }
    return stats


# 1. 获取两个模型的统计数据
orig_stats = get_track_stats("./kitchen_dis/sparse_ori")
sparse_path = "./kitchen_dis/sparse_13"
distill_stats = get_track_stats(sparse_path)

# 2. 打印对比结果
print(f"{'指标':<15} | {'原版 VGGT':<15} | {'蒸馏版 VGGT':<15}")
print("-" * 50)
for key in ["mean", "median", "total_points", "points_gt_avg", "min", "max"]:
    print(f"{key:<15} | {orig_stats[key]:<15.2f} | {distill_stats[key]:<15.2f}")

'''# 3. 绘制直方图对比
plt.figure(figsize=(10, 6))
plt.hist(orig_stats["raw_data"], bins=range(2, 20), alpha=0.5, label='Original VGGT', density=True)
plt.hist(distill_stats["raw_data"], bins=range(2, 20), alpha=0.5, label='Distilled VGGT', density=True)
plt.title('Track Length Distribution (Normalized)')
plt.xlabel('Number of Observations (Images per Point)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()'''