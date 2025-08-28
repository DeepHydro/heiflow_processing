import os
import struct
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Callable, Optional
from matplotlib.animation import FuncAnimation
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

class CBCFile:
    def __init__(self, filename: str, nrow: int, ncol: int, nlayer: int, var_index: int, layer_index: int):
        self._filename = filename
        self._nrow = nrow
        self._ncol = ncol
        self._nlayer = nlayer
        self.scale = 1.0
        self.no_data_value = np.nan  # 将无数据值设为nan
        self.variables = []
        self.num_time_step = 0  # 文件中的总时间步数
        self.max_time_step = 0  # 用户设置的最大加载时间步数
        self.on_loading_callback = None  # 进度回调函数
        self._var_index = var_index
        self._layer_index = layer_index
    
    def set_max_time_steps(self, max_steps: int) -> None:
        """设置最大加载时间步数"""
        self.max_time_step = max_steps
    
    def set_on_loading_callback(self, callback: Callable[[int], None]) -> None:
        """设置进度回调函数"""
        self.on_loading_callback = callback
    
    def _on_loading(self, progress: int) -> None:
        """触发进度回调"""
        if self.on_loading_callback:
            self.on_loading_callback(progress)
    
    def scan(self) -> None:
        """扫描文件获取变量信息和时间步数"""
        self.variables = self._get_variables()
        
        # 计算每个变量的字节数
        var_byte = (4 * 2 + 16 + 4 * 3 + self._nrow * self._ncol * 4 * self._nlayer) * len(self.variables)
        
        # 获取文件总大小并计算时间步数
        file_size = os.path.getsize(self._filename)
        self.num_time_step = file_size // var_byte
        
        # 如果用户没有设置max_time_step，则默认为全部时间步
        if self.max_time_step <= 0:
            self.max_time_step = self.num_time_step
        else:
            # 确保不超过文件实际时间步数
            self.max_time_step = min(self.max_time_step, self.num_time_step)
    
    def _get_variables(self) -> List[str]:
        """获取文件中包含的所有变量名"""
        vn_list = []
        
        with open(self._filename, 'rb') as f:
            layer_byte = self._nrow * self._ncol * 4
            
            while f.tell() != os.path.getsize(self._filename):
                # 跳过前8字节
                f.seek(8, 1)
                
                # 读取16字节的变量名
                vn_bytes = f.read(16)
                vn = vn_bytes.decode('ascii').strip()
                
                # 跳过12字节
                f.seek(12, 1)
                
                if vn in vn_list:
                    break
                else:
                    # 跳过当前变量的所有层数据
                    f.seek(layer_byte * self._nlayer, 1)
                    vn_list.append(vn)
        
        return vn_list
    
    def load_data_cube(self, var_index: int, curlayer: int, 
                      start_step: int = 0, end_step: Optional[int] = None) -> np.ndarray:
        """
        加载指定变量和层的数据
        Args:
            var_index: 变量索引
            curlayer: 要加载的层
            start_step: 起始时间步(从0开始)
            end_step: 结束时间步(不包含), None表示到max_time_step
        Returns:
            numpy.ndarray: 形状为 (time_steps, nrow, ncol) 的3D数组，无数据值设为nan
        """
        if self.max_time_step <= 0 or self.num_time_step == 0:
            self.scan()
        
        # 处理时间步范围
        if end_step is None:
            end_step = self.max_time_step
        else:
            end_step = min(end_step, self.max_time_step)
        
        start_step = max(0, start_step)
        end_step = min(end_step, self.num_time_step)
        
        if start_step >= end_step:
            print("Warning: start_step >= end_step, no data will be loaded")
            return np.empty((0, self._nrow, self._ncol), dtype=np.float32)
        
        nstep = end_step - start_step
        layer_byte = self._nrow * self._ncol * 4
        var_byte = 8 + 16 + 12 + layer_byte * self._nlayer
        total_var_byte = var_byte * len(self.variables)
        
        # 预分配结果数组并初始化为nan
        result = np.full((nstep, self._nrow, self._ncol), np.nan, dtype=np.float32)
        
        with open(self._filename, 'rb') as f:
            # 定位到起始时间步
            f.seek(start_step * total_var_byte, 0)
            
            for t in range(nstep):
                # 跳过前面的变量
                for v in range(var_index):
                    f.seek(var_byte, 1)
                
                # 跳过前8字节
                f.seek(8, 1)
                
                # 读取变量名(16字节)
                vn_bytes = f.read(16)
                vn = vn_bytes.decode('ascii').strip()
                print(vn)
                
                # 跳过12字节
                f.seek(12, 1)
                
                # 跳过不需要的层
                if curlayer > 0:
                    f.seek(layer_byte * curlayer, 1)
                
                # 一次性读取当前层数据
                buf = np.fromfile(f, dtype=np.float32, count=self._nrow*self._ncol)
                # 应用scale并替换无数据值
                data = buf.reshape((self._nrow, self._ncol)) * self.scale
                # 将-9999替换为nan
                data[data == -9999] = np.nan
                result[t] = data
                
                # 跳过剩余的层
                remaining_layers = self._nlayer - curlayer - 1
                if remaining_layers > 0:
                    f.seek(layer_byte * remaining_layers, 1)
                
                # 跳过后面的变量
                for v in range(var_index + 1, len(self.variables)):
                    f.seek(var_byte, 1)
                
                # 更新进度
                progress = int((t + 1) * 100 / nstep)
                self._on_loading(progress)
        
        return result

    def plot_data(self, data: np.ndarray, time_step: int = 0) -> None:
        """绘制指定时间步的数据"""
        if data.size == 0 or time_step >= data.shape[0]:
            print(f"No data available for plotting (requested time step {time_step}, available {data.shape[0] if data.size > 0 else 0})")
            return
        varname = self.variables[self._var_index]
        layer = self._layer_index
        plt.figure(figsize=(10, 8))
        
        # 使用masked array处理nan值
        masked_data = np.ma.masked_invalid(data[time_step])
        plt.imshow(masked_data, cmap='viridis', origin='lower')
        
        plt.colorbar(label='Value')
        plt.title(f"Variable: {varname}, Layer: {layer}, Time Step: {time_step}/{data.shape[0]-1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.show()

    def animate_data(self, data: np.ndarray, interval: int = 200) -> FuncAnimation:
        """创建数据动画"""
        if data.size == 0:
            print("No data available for animation")
            return None
        
        varname = self.variables[self._var_index]
        layer = self._layer_index
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 使用masked array处理nan值
        masked_data = np.ma.masked_invalid(data[0])
        img = ax.imshow(masked_data, cmap='viridis', origin='lower', animated=True)
        
        plt.colorbar(img, label='Value')
        
        def update(frame):
            masked_frame = np.ma.masked_invalid(data[frame])
            img.set_array(masked_frame)
            ax.set_title(f"Variable: {varname}, "
                        f"Layer: {layer}, Time Step: {frame}/{data.shape[0]-1}")
            return img,
        
        ani = FuncAnimation(fig, update, frames=data.shape[0], interval=interval, blit=True)
        return ani

# 使用示例
if __name__ == "__main__":
    # 假设文件参数
    filename = "D:\\BaiduSyncdisk\\model\\slh\\model\\slh\\output\\slh.cbc"
    if "prb" in filename:
        nrow = 262
        ncol = 638
        nlayer = 3
        start_step = 0
        end_step = 30
        var_index = 1
        layer_index = 1
    elif "slh" in filename:    
        nrow = 153
        ncol = 406
        nlayer = 3
        start_step = 0
        end_step = 10
        var_index = 7
        layer_index = 3
    
    # 创建CBC文件读取器
    cbc_reader = CBCFile(filename, nrow, ncol, nlayer, var_index, layer_index)
    
    # 设置进度回调
    def loading_callback(progress: int):
        print(f"Loading progress: {progress}%\n", flush=True)
    
    cbc_reader.set_on_loading_callback(loading_callback)
    
    # 扫描文件
    cbc_reader.scan()
    print(f"\nFound variables: {cbc_reader.variables}")
    print(f"Total time steps in file: {cbc_reader.num_time_step}")
    print(f"Max time steps to load: {cbc_reader.max_time_step}")
    

    if len(cbc_reader.variables) > 0:
        print("Loading data from time step ({start_step} to {end_step})...")
        data = cbc_reader.load_data_cube(var_index=var_index, curlayer=layer_index, start_step=start_step, end_step=end_step)
        print(f"\nLoaded data shape: {data.shape} (from {start_step} to {end_step})")
        
        if data.size > 0:
            # 绘制第一个加载的时间步数据
            cbc_reader.plot_data(data, 0)
            
            # 创建动画
            ani = cbc_reader.animate_data(data)
            plt.show()