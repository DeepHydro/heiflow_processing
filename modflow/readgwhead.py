import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def read_gw_head(filename, nlayer, nrow, ncol):
    """
    读取modflow生成的地下水位文件
    
    Parameters:
    filename: FHD 文件名
    nlayer: 层数
    nrow: 行数
    ncol: 列数
    
    Returns:
    gwl: 返回地下水位三维数组[nrow, ncol, ntime]
    """
    
    with open(filename, 'rb') as file_id:
        # 获取文件大小以确定时间步数
        file_id.seek(0, 2)  # 移动到文件末尾
        file_size = file_id.tell()
        file_id.seek(0)  # 回到文件开头
        
        # 计算时间步数 (跳过文件头)
        header_size = 32 + 4 * 3  # 与MATLAB代码一致的头部大小
        # 计算每个时间步的数据量
        # 每个时间步有 nlayer 个层，每层有 nrow*ncol 个 float32 (4字节)
        bytes_per_layer = nrow * ncol * 4 + header_size
        bytes_per_time_step = nlayer * bytes_per_layer
        
        ntime = file_size // bytes_per_time_step
        
        print(f"文件大小: {file_size} 字节")
        print(f"时间步数: {ntime}")
        print(f"每个时间步数据量: {bytes_per_time_step} 字节")
        
        # 初始化数组
        gwl = np.zeros((nrow, ncol, ntime))
        
        for t in range(ntime):
            gwl_layers = np.zeros((nrow, ncol, nlayer))
            
            for l in range(nlayer):
                # 跳过头部
                file_id.seek(header_size, 1)  # 相对当前位置跳过头部
                
                # 读取一层数据
                buf = np.fromfile(file_id, dtype=np.float32, count=nrow*ncol)
                buf = buf.reshape(nrow, ncol)  # 转置以匹配MATLAB的读取方式
                gwl_layers[:, :, l] = buf
            
            # 处理无效值并取各层最大值
            gwl_layers[gwl_layers == -999] = np.nan
            gwl_layers[gwl_layers == -9999] = np.nan
            gwl[:, :, t] = np.nanmax(gwl_layers, axis=2)
            
            # 显示进度
            if (t + 1) % max(1, ntime // 10) == 0:
                print(f"已读取 {t + 1}/{ntime} 个时间步")
    
    return gwl

def plot_gw_head(gwl_data, time_step, title=None, save_path=None):
    """
    绘制指定时间步的水头分布图
    
    Parameters:
    gwl_data: 地下水位数据 [nrow, ncol, ntime]
    time_step: 要绘制的时间步 (0-based)
    title: 图标题
    save_path: 保存路径 (可选)
    """
    if time_step >= gwl_data.shape[2]:
        raise ValueError(f"时间步 {time_step} 超出范围 (0-{gwl_data.shape[2]-1})")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 获取数据并处理无效值
    data = gwl_data[:, :, time_step].copy()
    data[data <= -999] = np.nan  # 处理MODFLOW的无效值
    
    # 创建等高线图
    #contour = ax.contourf(data, cmap='viridis', levels=20, alpha=0.8)
    contour = ax.contourf(data, cmap='viridis', 
                     norm=LogNorm(vmin=200, vmax=3600),  # 对数标准化
                     levels=np.logspace(np.log10(200), np.log10(3600), 20))  # 对数间隔的levels
    # 添加等高线
    contour_lines = ax.contour(data, colors='black', linewidths=0.5, levels=10)
    ax.clabel(contour_lines, inline=True, fontsize=8)
    
    # 设置颜色栏
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('水头高程 (m)', rotation=270, labelpad=15)
    
    # 设置标题和标签
    if title is None:
        title = f'地下水位分布 - 时间步 {time_step + 1}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('列号')
    ax.set_ylabel('行号')
    ax.set_aspect('equal')
    
    # 设置网格
    ax.grid(True, alpha=0.3)
    
    # 反转y轴以匹配MODFLOW坐标系
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    
    plt.show()
    
    return fig, ax

def create_gw_head_animation(gwl_data, output_path, fps=2, dpi=100):
    """
    创建水头动态分布动画
    
    Parameters:
    gwl_data: 地下水位数据 [nrow, ncol, ntime]
    output_path: 输出动画文件路径
    fps: 帧率
    dpi: 分辨率
    """
    ntime = gwl_data.shape[2]
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 获取数据范围用于统一颜色映射
    valid_data = gwl_data[gwl_data > -999]  # 排除无效值
    vmin, vmax = np.nanmin(valid_data), np.nanmax(valid_data)
    
    # 初始化图像 - 改为使用contourf以保持与plot_water_head一致
    data = gwl_data[:, :, 0].copy()
    data[data <= -999] = np.nan
    #contour = ax.contourf(data, cmap='viridis', levels=20, alpha=0.8, vmin=vmin, vmax=vmax)
    contour = ax.contourf(data, cmap='viridis', 
                     norm=LogNorm(vmin=200, vmax=3600),  # 对数标准化
                     levels=np.logspace(np.log10(200), np.log10(3600), 20))  # 对数间隔的levels
    contour_lines = ax.contour(data, colors='black', linewidths=0.5, levels=10)
    ax.clabel(contour_lines, inline=True, fontsize=8)
    
    # 添加颜色栏
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('水头高程 (m)', rotation=270, labelpad=15)
    
    # 设置标题和标签
    ax.set_title('地下水位动态分布 - 时间步 1', fontsize=14, fontweight='bold')
    ax.set_xlabel('列号')
    ax.set_ylabel('行号')
    ax.invert_yaxis()  # 反转y轴以匹配MODFLOW坐标系
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    # 更新函数
    def update(frame):
        ax.clear()  # 清除当前内容
        
        data = gwl_data[:, :, frame].copy()
        data[data <= -999] = np.nan
        
        # 重新绘制所有内容
        contour = ax.contourf(data, cmap='viridis', levels=20, alpha=0.8, vmin=vmin, vmax=vmax)
        contour_lines = ax.contour(data, colors='black', linewidths=0.5, levels=10)
        ax.clabel(contour_lines, inline=True, fontsize=8)
        
        ax.set_title(f'地下水位动态分布 - 时间步 {frame + 1}/{ntime}')
        ax.set_xlabel('列号')
        ax.set_ylabel('行号')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        
        return [contour, contour_lines]
    
    # 创建动画
    animation = FuncAnimation(fig, update, frames=ntime, 
                             interval=1000//fps, blit=False)  # blit=False因为我们要更新多个元素
    
    # 保存动画
    if output_path.endswith('.gif'):
        animation.save(output_path, writer='pillow', fps=fps, dpi=dpi)
    else:
        animation.save(output_path, writer='ffmpeg', fps=fps, dpi=dpi)
    
    print(f"动画已保存至: {output_path}")
    plt.close(fig)
    
    return animation

def plot_cell_timeseries(gwl_data, row, col, title=None, save_path=None):
    """
    绘制指定网格位置的水头时间序列
    
    Parameters:
    gwl_data: 地下水位数据 [nrow, ncol, ntime]
    row: 行号 (0-based)
    col: 列号 (0-based)
    title: 图标题 (可选)
    save_path: 保存路径 (可选)
    """
    if row >= gwl_data.shape[0] or col >= gwl_data.shape[1]:
        raise ValueError(f"网格位置 ({row}, {col}) 超出数据范围")
    
    # 提取时间序列数据
    ts_data = gwl_data[row, col, :].copy()
    ts_data[ts_data <= -999] = np.nan  # 处理无效值
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 绘制时间序列
    ax.plot(ts_data, 'b-', linewidth=1.5, label='水头高程')
    
    # 标记无效数据点
    nan_mask = np.isnan(ts_data)
    if np.any(nan_mask):
        ax.plot(np.where(nan_mask)[0], np.zeros(np.sum(nan_mask)), 
                'rx', markersize=6, label='无效数据')
    
    # 设置图形属性
    if title is None:
        title = f'网格 ({row}, {col}) 水头时间序列'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('时间步', fontsize=12)
    ax.set_ylabel('水头高程 (m)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # 自动调整x轴范围
    ax.set_xlim(0, len(ts_data)-1)
    
    # 标记数据统计特性
    stats_text = (f"最小值: {np.nanmin(ts_data):.1f} m\n"
                  f"最大值: {np.nanmax(ts_data):.1f} m\n"
                  f"平均值: {np.nanmean(ts_data):.1f} m\n"
                  f"变化范围: {np.nanmax(ts_data)-np.nanmin(ts_data):.1f} m")
    ax.text(0.98, 0.98, stats_text, 
            transform=ax.transAxes, 
            verticalalignment='top', 
            horizontalalignment='right',
            bbox=dict(facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    
    plt.show()
    return fig, ax
# 示例用法
if __name__ == "__main__":
    # 读取数据
    print("正在读取地下水位数据...")
    
    gwl_data = read_gw_head('E:\Model\mjm\Output\mjm.fhd', nlayer=3, 
                       nrow=524, ncol=195)
    
    print(f"数据形状: {gwl_data.shape}")
    print(f"数据范围: {np.nanmin(gwl_data):.2f} - {np.nanmax(gwl_data):.2f}")
    
    # 绘制第一个时间步的水头分布
    print("\n绘制第一个时间步的水头分布...")
    plot_gw_head(gwl_data, time_step=0, 
                   title="初始地下水位分布",
                   save_path="water_head_time0.png")
    
    # 绘制最后一个时间步的水头分布
    print("\n绘制最后一个时间步的水头分布...")
    last_step = gwl_data.shape[2] - 1
    plot_gw_head(gwl_data, time_step=last_step, 
                   title="最终地下水位分布",
                   save_path="water_head_final.png")
    
    # 创建动画 (可选)
    print("\n创建水头动态分布动画...")
    create_gw_head_animation(gwl_data, 
                               output_path="water_head_animation.gif",
                               fps=5, dpi=100)
    
# 4. 绘制特定网格的时间序列 (示例：第100行50列的网格)
    plot_cell_timeseries(gwl_data, row=100, col=50,
                        title="网格 (100, 50) 水头变化过程线",
                        save_path="grid_100_50_timeseries.png")
    
    print("处理完成!")