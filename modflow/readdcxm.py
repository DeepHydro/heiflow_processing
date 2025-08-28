import numpy as np
import os
from typing import Tuple
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def loaddcxm(filename: str) -> Tuple[np.ndarray, str, int, int]:
    """
    从.dcx文件加载3D数据立方体（自动计算时间步数）
    
    Args:
        filename: .dcx文件路径
        
    Returns:
        data: 3D数组 (变量数, 时间步数, 网格数)
        var_name: 变量名
        nvar: 变量数量
        ncell: 网格数
    """
    filesize = os.path.getsize(filename)
    
    with open(filename, 'rb') as fid:
        # 读取变量数量
        nvar = np.fromfile(fid, dtype=np.int32, count=1)[0]
        ncell = 0
        header_size = 4  # 已读取nvar的4字节
        
        # 读取变量信息
        var_names = []
        for _ in range(nvar):
            # 读取变量名长度和名称
            var_len = np.fromfile(fid, dtype=np.int32, count=1)[0]
            var_name = np.fromfile(fid, dtype=np.uint8, count=var_len).tobytes().decode('ascii')
            var_names.append(var_name)
            
            # 读取网格数
            ncell = np.fromfile(fid, dtype=np.int32, count=1)[0]
            
            header_size += 4 + var_len + 4  # 累计头部大小
        
        # 计算时间步数 = (文件大小 - 头部) / (变量数 * 网格数 * 4字节)
        remaining_bytes = filesize - header_size
        num_timesteps = remaining_bytes // (nvar * ncell * 4)
        
        # 预分配3D数组
        data = np.zeros((nvar, num_timesteps, ncell), dtype=np.float32)
        
        # 读取时间步数据
        for t in range(num_timesteps):
            mat = np.fromfile(fid, dtype=np.float32, count=nvar*ncell).reshape(nvar, ncell)
            data[:, t, :] = mat
    
    return data, var_names, nvar, ncell

# 使用示例
if __name__ == "__main__":
    try:
        filename = "D:\\BaiduSyncdisk\\model\\slh\\model\\slh\\output\\slh_sfrout.dcx"
        data, var_name, nvar, ncell = loaddcxm(filename)
        
        print(f"加载成功: 变量'{var_name}'")
        print(f"数组维度: {data.shape} (变量×时间×网格)")
        print(f"时间步数: {data.shape[1]}")
        
        # 绘制第一个变量的第一个时间步

        plt.figure(figsize=(10, 4))
        plt.plot(data[0, 0, :])
        plt.title(f"{var_name} (首时间步)")
        plt.xlabel("网格索引")
        plt.ylabel("值")
        plt.grid(True)
        plt.show()
        
    except FileNotFoundError:
        print("错误: 文件不存在")
    except Exception as e:
        print(f"读取错误: {str(e)}")