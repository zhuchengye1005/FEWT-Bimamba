import argparse
import math
from typing import Union

class BaseConfig:
    """基类，包含所有模型共享的超参数"""

    def __init__(self):
        self.task_name = 'long_term_forecast'
        self.is_training = 1
        self.model_id = 'test'
        self.seq_len = 168
        self.label_len = 12
        self.pred_len = 96
        self.embed = 'timeF'
        self.activation = 'gelu'
        self.dropout = 0.1
        self.use_norm = 1
        self.channel_independence = 1
        self.decomp_method = 'moving_avg'
        self.moving_avg = 24
        self.factor = 1


class PatchTSTConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.d_model = 128
        self.n_heads = 8
        self.e_layers = 2
        self.d_ff = 128
        self.enc_in = 12

        self.lr = 0.002
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.5
        self.decaypatience = 4


class TimeMixerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast'、'short_term_forecast'、'imputation' 等
        self.seq_len = 168  # 输入序列长度 T
        # 目标序列长度 L
        self.pred_len = 24  # 预测时间步长
        self.down_sampling_window = 2  # 下采样窗口大小
        self.channel_independence = False  # 是否进行通道独立处理
        self.e_layers = 3  # 编码器层数
        self.down_sampling_layers = 2  # 下采样层数
        self.enc_in = 12  # 输入通道数
        self.embed = 64  # 嵌入层维度
        self.d_model = 64  # 模型内部表示的维度
        self.freq = 'h'  # 数据的频率（如：'h'表示小时数据）
        self.dropout = 0.1  # Dropout比率
        self.use_norm = 1  # 是否使用归一化（1表示使用）
        self.c_out = 12  # 输出通道数（通常用于预测任务）
        self.moving_avg = 3  # 时间序列分解中的移动平均窗口大小
        self.down_sampling_method = 'avg'  # 下采样方法（'max'、'avg'、'conv'）
        self.d_ff = 64
        self.lr = 0.0001
        self.batchsize = 256
        self.epochs = 50
        self.weightdecay = 0.6
        self.decaypatience = 4


class TimesNetConfig(BaseConfig):
    def __init__(self):
        super().__init__()

        # Task-related configurations
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast', 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification'
        self.seq_len = 168  # 输入序列长度 T (例如，168表示一周的小时数据)
        self.label_len = 96  # 目标序列长度 L (用于预测的时间步数)
        self.pred_len = 96  # 预测时间步长
        self.e_layers = 2  # 编码器层数
        self.d_model = 32  # 模型的维度（例如：每个时间步的特征数量）
        self.dropout = 0.1  # Dropout比率
        self.freq = 'h'  # 数据频率（例如：'h'表示小时数据）

        # Embedding-related configurations
        self.enc_in = 12  # 输入特征的数量
        self.embed = 16  # 嵌入层的维度
        self.use_norm = 1  # 是否使用归一化（1表示使用）

        # Output-related configurations
        self.c_out = 3  # 输出通道数（通常用于回归任务）
        # self.num_class = 10  # 分类任务的类别数（如果是分类任务使用）
        self.num_kernels = 4
        # Time series specific configurations
        self.moving_avg = 3  # 时间序列分解中的移动平均窗口大小
        self.down_sampling_window = 2  # 下采样窗口大小
        self.channel_independence = False  # 是否进行通道独立处理
        self.down_sampling_layers = 2  # 下采样层数
        self.down_sampling_method = 'avg'  # 下采样方法（'max', 'avg', 'conv'）
        self.top_k = 5

        # Feed-forward layer dimension
        self.d_ff = 16  # Feed-forward层的维度

        self.lr = 0.00008
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.8
        self.decaypatience = 5


class TSMixerConfig(BaseConfig):
    def __init__(self):
        super().__init__()

        # Task-related configurations
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast', 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification'
        self.seq_len = 168  # 输入序列长度 T (例如，168表示一周的小时数据)
        self.label_len = 96  # 目标序列长度 L (用于预测的时间步数)
        self.pred_len = 96  # 预测时间步长
        self.e_layers = 2  # 编码器层数
        self.d_model = 64  # 模型的维度（例如：每个时间步的特征数量）
        self.dropout = 0.2  # Dropout比率
        self.freq = 'h'  # 数据频率（例如：'h'表示小时数据）

        # 输入和输出的通道数，通常在时间序列预测任务中，这会是特征的数量
        self.enc_in = 12  # 输入特征维度 (例如：7个通道或7种特征)
        self.dec_in = 12  # 如果有解码器输入，通常与编码器相同

        self.lr = 0.0008
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.5
        self.decaypatience = 4


class FITSConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.enc_in = 12
        self.seq_len = 168
        self.pred_len = 96
        self.individual = True

        self.lr = 0.002
        self.batchsize = 256
        self.epochs = 50
        self.weightdecay = 0.5
        self.decaypatience = 5


class GraphMambaConfig(BaseConfig):
    """Graph-Mamba配置类"""
    def __init__(self):
        super().__init__()
        # Graph-Mamba特定配置
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 64
        self.enc_in = 12
        self.e_layers = 2
        self.d_state = 12  # SSM状态维度
        self.d_conv = 2  # 卷积核大小
        self.expand = 3  # 扩展因子
        self.d_ff = 128
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.class_strategy = 'max'
        self.use_node_prioritization = True  # 是否使用节点优先级
        self.dropout = 0.1  # Dropout比率

        # 训练参数
        self.lr = 0.0001
        self.batchsize = 64
        self.epochs = 100
        self.weightdecay = 0.5
        self.decaypatience = 3





class smambaConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 128
        self.enc_in = 12
        self.e_layers = 1
        self.d_state = 96
        self.d_ff = 256
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.embed  = 'timeF'
        self.class_strategy = 'max'
        self.lr = 0.0001
        self.batchsize = 64
        self.epochs = 100
        self.weightdecay = 0.5
        self.decaypatience = 3
        self.dropout = 0.3


class smamba2Config(BaseConfig):
    """自适应S_Mamba配置 - 基础版本"""

    def __init__(self):
        super().__init__()
        # 基础模型参数
        self.seq_len = 168
        self.pred_len = 48
        self.d_model = 128
        self.enc_in = 12
        self.e_layers = 1
        self.d_state = 28
        self.d_conv = 2
        self.expand = 2
        self.d_ff = 256
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.embed = 'timeF'
        self.class_strategy = 'max'
        self.dropout = 0.15

        # 自适应小波变换参数 - 深层设置
        self.wavelet_levels = 5  # 更多层级
        self.wavelet_adaptive = True
        self.wavelet_dropout = 0.05  # 较低dropout
        self.wavelet_use_bn = True
        self.wavelet_use_residual = True
        self.wavelet_weight_init = 0.08
        self.wavelet_temperature = 1.2

        # 训练参数
        self.lr = 0.00008
        self.batchsize = 64
        self.epochs = 150
        self.weightdecay = 0.7
        self.decaypatience = 6

class smamba1Config(BaseConfig):
    def __init__(self):
        super().__init__()
        self.seq_len = 168
        self.pred_len = 96
        self.d_model = 128
        self.enc_in = 12
        self.e_layers = 1
        self.d_state = 64
        self.d_conv = 2
        self.expand = 1
        self.d_ff = 256
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.embed = 'timeF'
        self.class_strategy = 'max'
        self.lr = 0.00015
        self.batchsize = 64
        self.epochs = 50
        self.weightdecay = 0.5
        self.decaypatience = 3
        self.dropout = 0.4
        self.wavelet_levels = 3  # 小波分解层数
        self.wavelet_kernel_strategy = 'exponential'  # 'exponential', 'linear', 'fibonacci'
        self.wavelet_fusion_method = 'conv'  # 'conv', 'attention', 'linear'
        self.wavelet_use_residual = True  # 是否使用残差连接
        self.wavelet_dropout = 0.15  # 小波模块的Dropout率
        self.wavelet_weight_init = 0.6 # 初始融合权重

        # 消融实验参数
        self.use_mamba = True  # 是否使用Mamba模块
        self.use_freq_denoise = False  # 是否使用频域去噪
        self.use_wavelet = False  # 是否使用小波变换

class semamba1Config(BaseConfig):
    def __init__(self):
        super().__init__()
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 128
        self.enc_in = 12
        self.e_layers = 1
        self.d_state = 64
        self.d_conv = 2
        self.expand = 1
        self.d_ff = 256
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.embed = 'timeF'
        self.class_strategy = 'max'
        self.lr = 0.0003
        self.batchsize = 64
        self.epochs = 100
        self.weightdecay = 0.5
        self.decaypatience = 4
        self.dropout = 0.4
        self.wavelet_levels = 3  # 小波分解层数
        self.wavelet_kernel_strategy = 'linear'  # 'exponential', 'linear', 'fibonacci'
        self.wavelet_fusion_method = 'attention'  # 'conv', 'attention', 'linear'
        self.wavelet_use_residual = True  # 是否使用残差连接
        self.wavelet_dropout = 0.15  # 小波模块的Dropout率
        self.wavelet_weight_init = 0.6 # 初始融合权重
        self.channel_attn = True  # 启用通道注意力
        self.attn_reduction = 4  # 通道压缩比例
        self.spatio_temp_attn = False # 选择注意力类型


class Smamba3Config(BaseConfig):
    """优化后的S_Mamba1配置"""
    def __init__(self):
        super().__init__()

        # === 基础模型参数 ===
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 128  # 增加模型容量
        self.enc_in = 12
        self.e_layers = 1  # 增加层数

        # === Mamba参数优化 ===
        self.d_state = 64  # 增加状态维度
        self.d_conv = 2  # 增加卷积核大小
        self.expand = 1  # 增加扩展因子
        self.d_ff = 256  # 增加前馈网络维度

        # === 小波变换参数 ===
        self.wavelet_levels = 4
        self.wavelet_type = 'db4'  # 可选: 'haar', 'db4', 'coif2', 'bior2.2'
        self.wavelet_learnable = True
        self.wavelet_dropout = 0.05
        self.wavelet_use_residual = True
        self.wavelet_weight_init = 0.1

        # === 注意力机制参数 ===
        self.channel_attn = True
        self.attn_reduction = 8  # 增加压缩比例
        self.multi_scale_attention = True

        # === 时序卷积参数 ===
        self.temporal_conv_layers = 3
        self.temporal_kernel_size = 3
        self.temporal_dilations = [1, 2, 4]  # 不同膨胀率

        # === 特征融合参数 ===
        self.cross_scale_fusion = True
        self.fusion_num_heads = 8
        self.fusion_dropout = 0.1

        # === 正则化参数 ===
        self.dropout = 0.15
        self.individual = False
        self.output_attention = False
        self.freq = 'h'
        self.embed = 'timeF'
        self.class_strategy = 'max'
        self.use_norm = True

        # === FITS集成参数 ===
        self.use_fits_preprocessing = True
        self.fits_dominance_freq_ratio = 0.3  # 控制FITS频域截断

        # === 训练参数优化 ===
        self.lr = 0.0001
        self.batchsize = 64  # 减小batch size适应更大模型
        self.epochs = 100  # 增加训练轮数
        self.weightdecay = 0.01
        self.decaypatience = 8  # 增加patience

        # === 学习率调度 ===
        self.lr_scheduler = 'cosine'  # 'cosine', 'step', 'plateau'
        self.warmup_epochs = 10
        self.min_lr = 1e-6

        # === 数据增强参数 ===
        self.use_data_augmentation = True
        self.noise_level = 0.01
        self.cutmix_prob = 0.3

        # === 损失函数参数 ===
        self.loss_type = 'hybrid'  # 'mse', 'mae', 'mape', 'hybrid'
        self.loss_weights = {'mse': 0.4, 'mae': 0.3, 'mape': 0.3}

class CFCConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.in_features = 12
        self.hidden_size = 64
        self.out_feature = 3
        self.seq_in_len = 168
        self.seq_out_len =96
        self.individual = True
        self.batch = 256
        self.pred_len = self.seq_out_len

        self.lr = 0.001
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.8
        self.decaypatience = 5

class iTransformerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.output_attention = False  # 不输出注意力
        self.features = 'M'
        self.use_norm = True
        self.patch_len = 24
        self.enc_in = 12
        self.d_model = 256
        self.n_heads = 4
        self.e_layers = 2
        self.d_ff = 128
        self.factor = 5
        self.freq = 'h'  # 数据频率
        self.seq_len = 168
        self.pred_len = 24
        # 训练相关参数
        self.lr = 0.0001  # 学习率
        self.batchsize = 256  # 训练的批量大小
        self.epochs = 100  # 训练的轮数
        self.weightdecay = 0.5  # 权重衰减系数
        self.decaypatience = 5  # 用于学习率调整等机制中，控制耐心值


class MambaTimeMixerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 256  # 定义模型的隐藏层维度
        self.n_layer = 2  # 定义模型的层数
        # vocab_size: int  # 定义词汇表的大小
        self.d_state = 16  # 定义状态空间的维度，默认为16
        self.expand  = 2  # 定义扩展因子，默认为2
        self.dt_rank = 'auto'  # 定义输入依赖步长Δ的秩，'auto'表示自动设置
        self.d_conv = 4  # 定义卷积核的维度，默认为4
        # pad_vocab_size_multiple: int = 8  # 定义词汇表大小的最小公倍数，默认为8
        self.conv_bias = True  # 定义卷积层是否使用偏置项
        self.bias = False  # 定义其他层（如线性层）是否使用偏置项

        # 训练参数
        self.lr = 0.0001
        self.batchsize = 128
        self.epochs = 50
        self.weightdecay = 0.6
        self.decaypatience = 4


# 【文件：get_config.py】新增内容

class PINNLSTMConfig(BaseConfig):
    """
    物理引导 LSTM 配置类 (Physics-Guided LSTM)
    """

    def __init__(self):
        super().__init__()
        # === 基础数据参数 ===
        self.task_name = 'long_term_forecast'
        self.seq_len = 168  # 输入序列长度 (过去一周)
        self.label_len = 48  # 标签长度 (用于Transformer类模型，LSTM可忽略)
        self.pred_len = 24  # 预测长度 (未来24小时)
        self.enc_in = 12  # 输入特征数 (对应ASU数据集的列数)
        self.dec_in = 12 # 输出特征数
        self.c_out = 12 # 输出维度
        self.freq = 'h'

        # === 模型架构参数 ===
        self.d_model = 256  # LSTM 隐藏层维度
        self.n_layers = 3  # LSTM 层数
        self.dropout = 0.4

        # === 物理约束参数 (PINN核心) ===
        self.lambda_smooth = 0.5  # 平滑度约束权重 (防止震荡)
        self.lambda_kcl = 0.1  # (可选) 节点功率平衡约束权重

        # === 训练参数 ===
        self.lr = 0.0001
        self.batchsize = 128
        self.epochs = 50
        self.weightdecay = 1e-5
        self.decaypatience = 5










def get_config(model_name: str):
    """根据模型名称获取特定的超参数配置"""
    if model_name == 'simplemamba':
        return MambaTimeMixerConfig()
    if model_name == 'PINNLSTM':
        return PINNLSTMConfig()
    if model_name == 'Mamba':
        return semamba1Config()
    if model_name == 'semamba1':
        return semamba1Config()
    if model_name == 'graphm':
        return GraphMambaConfig()
    if model_name == 'smamba':
        return smambaConfig()
    if model_name == 'fewtbimamba':
        return smamba1Config()
    if model_name == 'xiaorong':
        return smamba1Config()
    if model_name == 'smamba2':
        return smamba2Config()
    if model_name == 'smamba3':
        return Smamba3Config()
    if model_name == 'iTransformer':
        return iTransformerConfig()
    if model_name == 'PatchTST':
        return PatchTSTConfig()
    if model_name == 'TimeMixer':
        return TimeMixerConfig()
    if model_name == 'TimesNet':
        return TimesNetConfig()
    if model_name == 'TSMixer':
        return TSMixerConfig()
    if model_name == 'FITS':
        return FITSConfig()
    if model_name == 'CFC':
        return CFCConfig()


    else:
        raise ValueError(f"Unsupported model name: {model_name}")
