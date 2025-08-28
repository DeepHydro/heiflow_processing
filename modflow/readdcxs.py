import numpy as np
import os
from typing import Tuple
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def readdcxs(filename: str) -> Tuple[np.ndarray, str, int, int]:
    """
    从给定的数据立方体文件加载3D矩阵，该文件只包含一个变量
    
    Args:
        filename: 数据立方体文件名，扩展名为.dcx
        
    Returns:
        ac_data: 加载的数据数组，形状为 (num_timesteps, ncell)
        var_name: 变量名
        nvar: 变量数量
        ncell: 网格数
    """
    # 获取文件大小
    filesize = os.path.getsize(filename)
    
    with open(filename, 'rb') as fid:
        # 读取变量数量
        nvar = np.fromfile(fid, dtype=np.int32, count=1)[0]
        ncell = 0
        filesize -= 4  # 减去已读取的4字节
        
        # 变量个数循环
        for i in range(nvar):
            # 读取变量名字符长度（4字节）
            var_len = np.fromfile(fid, dtype=np.int32, count=1)[0]
            
            # 读取变量名（var_len个字节）
            buf = np.fromfile(fid, dtype=np.uint8, count=var_len)
            var_name = buf.tobytes().decode('ascii')
            
            # 读取网格数（4字节）
            ncell = np.fromfile(fid, dtype=np.int32, count=1)[0]
            
            filesize -= 4 + var_len + 4  # 减去已读取的字节数
        
        # 计算时间步数
        num_timesteps = filesize // (4 * ncell)
        
        # 预分配数据数组
        ac_data = np.zeros((num_timesteps, ncell), dtype=np.float32)
        
        # 时间步长循环
        for t in range(num_timesteps):
            # 一次性读取所有网格数据
            mat = np.fromfile(fid, dtype=np.float32, count=ncell)
            
            for v in range(nvar):
                ac_data[t, :] = mat
    
    return ac_data, var_name, nvar, ncell

# 使用示例
if __name__ == "__main__":
    # 示例用法
    filename = "D:\\BaiduSyncdisk\\model\\slh\\model\\slh\\input\\prms\\slh_tmax.dcx"
    
    try:
        ac_data, var_name, nvar, ncell = readdcxs(filename)
        
        print(f"变量名: {var_name}")
        print(f"变量数量: {nvar}")
        print(f"网格数: {ncell}")
        print(f"时间步数: {ac_data.shape[0]}")
        print(f"数据形状: {ac_data.shape}")
        print(f"数据范围: [{ac_data.min():.4f}, {ac_data.max():.4f}]")
        
        # 可选：绘制第一个时间步的数据

        plt.figure(figsize=(10, 6))
        plt.plot(ac_data[0])
        plt.title(f"Variable: {var_name}, Time Step: 0")
        plt.xlabel("Cell Index")
        plt.ylabel("Value")
        plt.grid(True)
        plt.show()
        
    except FileNotFoundError:
        print(f"文件 {filename} 不存在")
    except Exception as e:
        print(f"读取文件时出错: {e}")