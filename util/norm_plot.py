# tools/figure5_plotter.py
import torch, os, pickle, matplotlib.pyplot as plt
from collections import defaultdict
import numpy

@torch.no_grad()
def cache_hyperbolic_norms(text_hyp, img_hyp, split, out_dir="cache_norm"):
    """
    text_hyp: [L,B,D]  已 permute 回 (L,B,D)
    img_hyp:  [197,B,D]
    split:    'val' or 'test'
    """
    os.makedirs(out_dir, exist_ok=True)
    # 取 cls token 或 mean pool 都可，这里用 mean
    text_norm = text_hyp.mean(dim=0).norm(dim=-1).cpu()   # [B]
    img_norm  = img_hyp.mean(dim=0).norm(dim=-1).cpu()    # [B]
    save = {"text": text_norm, "multimodal": img_norm}
    path = os.path.join(out_dir, f"{split}_norms.pkl")
    with open(path, "wb") as f:
        pickle.dump(save, f)
    # print(f"[Figure5] cached -> {path}")


# 2. 创建缓存距离的工具函数
def cache_hyperbolic_distances(root_dist, edge_dist, split, out_dir):
    """缓存根节点和边节点到原点的距离"""
    import os
    import pickle
    os.makedirs(out_dir, exist_ok=True)
    file_path = os.path.join(out_dir, f"{split}_distances.pkl")
    
    # 读取已有数据
    data = []
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
    
    # 添加新数据
    data.append({
        'root_dist': root_dist,
        'edge_dist': edge_dist
    })
    
    # 保存更新后的数据
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

def load_hyperbolic_distances(out_dir, split):
    """加载缓存的距离数据"""
    import os
    import pickle
    file_path = os.path.join(out_dir, f"test_distances.pkl")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"距离数据文件不存在: {file_path}")
    
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def plot_figure5_like(cache_dir="cache_norm", save_path="my_fig5.pdf"):
    """
    画 HyCoCLIP 图 5-a 的直方图版本
    """
    import glob
    files = glob.glob(os.path.join(cache_dir, "*_norms.pkl"))
    data = defaultdict(list)
    for fp in files:
        with open(fp, "rb") as f:
            tmp = pickle.load(f)
            for k, v in tmp.items():
                data[k].append(v.numpy())
    # 拼成一条长数组
    for k in data:
        data[k] = numpy.concatenate(data[k])

    plt.figure(figsize=(5,3))
    for k, arr in data.items():
        plt.hist(arr, bins=40, alpha=0.6, density=True, label=k)
    plt.xlabel("Poincaré norm ‖z‖")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[Figure5] plot saved -> {save_path}")