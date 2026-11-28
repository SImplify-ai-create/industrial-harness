"""按工况簇归一化传感器（C 线）：settings 上的 k-means 簇 = 工况，簇内对传感器做 z-score。

只用训练集拟合；簇数 6 对应 C-MAPSS 六个飞行工况，settings 带噪声所以用聚类而不是精确匹配。
"""
import numpy as np


def _kmeans(z, k, seed, iterations=40):
    rng = np.random.default_rng(seed)
    centers = z[rng.choice(len(z), k, replace=False)].copy()
    assignment = None
    for _ in range(iterations):
        assignment = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        moved = False
        for j in range(k):
            rows = assignment == j
            if rows.any():
                new = z[rows].mean(axis=0)
                moved = moved or not np.array_equal(new, centers[j])
                centers[j] = new
        if not moved:
            break
    return centers


def fit_regime(x, paths, k=6, seed=0):
    """返回写进 checkpoint meta 的工况统计量（纯 JSON 可序列化）。"""
    settings = [i for i, p in enumerate(paths) if '"settings"' in p]
    sensors = [i for i in range(len(paths)) if i not in settings]
    if len(settings) != 3 or not sensors:
        raise ValueError("regime transform needs exactly three settings.* features and sensors.* features")
    settings_mean = x[:, settings].mean(axis=0)
    settings_scale = np.maximum(x[:, settings].std(axis=0), 1e-12)
    z = (x[:, settings] - settings_mean) / settings_scale
    centers = _kmeans(z, min(k, len(z)), seed)
    assignment = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    global_mean, global_scale = x[:, sensors].mean(axis=0), np.maximum(x[:, sensors].std(axis=0), 1e-6)
    mean, scale = [], []
    for j in range(len(centers)):
        rows = assignment == j
        # 小簇的均值/方差不可信（合成或极小数据集），回退到全局统计量；真实 C 训练集每簇上万行。
        if rows.sum() < 30:
            mean.append(global_mean.tolist()); scale.append(global_scale.tolist())
            continue
        mean.append(x[rows][:, sensors].mean(axis=0).tolist())
        scale.append(np.maximum(x[rows][:, sensors].std(axis=0), 1e-6).tolist())
    return {"settings_index": settings, "sensors_index": sensors,
            "settings_mean": settings_mean.tolist(), "settings_scale": settings_scale.tolist(),
            "centers": centers.tolist(), "mean": mean, "scale": scale, "rows": [int((assignment == j).sum()) for j in range(len(centers))]}
