import torch
import torch.nn as nn
import torch.nn.functional as F
from fuheyuce.layers.Mamba_EncDec import Encoder, EncoderLayer
from fuheyuce.layers.Embed import DataEmbedding_inverted
from fuheyuce.test_model.FITS import FModel
from mamba_ssm import Mamba
import math


class EnhancedWaveletTransform(nn.Module):
    """增强版小波变换模块 - 可配置的多尺度特征提取"""

    def __init__(self, configs):
        super().__init__()
        # 从配置文件获取参数
        self.in_channels = configs.enc_in
        self.levels = configs.wavelet_levels
        self.kernel_strategy = configs.wavelet_kernel_strategy  # 'exponential', 'linear', 'fibonacci'
        self.fusion_method = configs.wavelet_fusion_method  # 'conv', 'attention', 'linear'
        self.use_residual = configs.wavelet_use_residual
        self.dropout_rate = configs.wavelet_dropout

        # 动态生成卷积核大小
        self.kernel_sizes = self._generate_kernel_sizes()

        # 多尺度卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(self.in_channels, self.in_channels,
                      kernel_size=k, padding='same', groups=self.in_channels)
            for k in self.kernel_sizes
        ])

        # 特征融合策略
        total_channels = self.in_channels * (self.levels + 1)
        if self.fusion_method == 'conv':
            self.fusion = nn.Conv1d(total_channels, self.in_channels, 1)
        elif self.fusion_method == 'attention':
            self.fusion = self._build_attention_fusion(total_channels)
        else:  # linear
            self.fusion = nn.Linear(total_channels, self.in_channels)

        # Dropout层
        self.dropout = nn.Dropout(self.dropout_rate)

        # 残差连接权重
        if self.use_residual:
            self.residual_weight = nn.Parameter(torch.tensor(getattr(configs, 'wavelet_weight_init', 0.1)))

    def _generate_kernel_sizes(self):
        """根据策略生成卷积核大小"""
        if self.kernel_strategy == 'exponential':
            return [2 ** i + 1 for i in range(self.levels)]
        elif self.kernel_strategy == 'linear':
            return [3 + 2 * i for i in range(self.levels)]
        elif self.kernel_strategy == 'fibonacci':
            fib = [1, 1]
            for i in range(2, self.levels):
                fib.append(fib[i - 1] + fib[i - 2])
            return [f * 2 + 1 for f in fib[:self.levels]]
        else:
            return [3, 5, 7, 9, 11][:self.levels]  # 默认

    def _build_attention_fusion(self, input_dim):
        """构建注意力融合机制"""
        return nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.ReLU(),
            nn.Linear(input_dim // 4, self.in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: [B, L, C] - 输入时间序列
        Returns:
            output: [B, L, C] - 增强后的特征
        """
        B, L, C = x.shape
        x_transposed = x.transpose(1, 2)  # [B, C, L]
        original_length = x_transposed.size(2)

        # 收集多尺度特征
        outputs = [x_transposed]  # 原始特征

        for conv in self.convs:
            conv_output = conv(x_transposed)
            # 确保输出长度一致
            if conv_output.size(2) != original_length:
                conv_output = conv_output[:, :, :original_length]
            outputs.append(conv_output)

        # 特征融合
        fused = torch.cat(outputs, dim=1)  # [B, C*(levels+1), L]

        if self.fusion_method == 'linear':
            fused = fused.transpose(1, 2)  # [B, L, C*(levels+1)]
            enhanced_features = self.fusion(fused)  # [B, L, C]
        else:
            if self.fusion_method == 'attention':
                # 注意力加权融合
                attention_weights = self.fusion(fused.transpose(1, 2)).transpose(1, 2)
                enhanced_features = (fused * attention_weights.unsqueeze(1)).sum(dim=1, keepdim=True).squeeze(1)
                enhanced_features = enhanced_features.transpose(1, 2)
            else:  # conv
                enhanced_features = self.fusion(fused).transpose(1, 2)  # [B, L, C]

        # Dropout
        enhanced_features = self.dropout(enhanced_features)

        # 残差连接
        if self.use_residual:
            output = x + self.residual_weight * enhanced_features
        else:
            output = enhanced_features

        return output


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm

        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.class_strategy = configs.class_strategy

        # 增强版小波变换模块
        self.wavelet_transform = EnhancedWaveletTransform(configs)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    Mamba(
                        d_model=configs.d_model,
                        d_state=configs.d_state,
                        d_conv=configs.d_conv,
                        expand=configs.expand,
                    ),
                    Mamba(
                        d_model=configs.d_model,
                        d_state=configs.d_state,
                        d_conv=configs.d_conv,
                        expand=configs.expand,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)
        self.fmodel = FModel(configs)

    def get_parameter_number(self):
        """
        Number of model parameters
        """
        total_num = sum(p.numel() for p in self.parameters())
        trainable_num = sum(p.numel() for p in self.parameters() if p.requires_grad)
        trainable_ratio = trainable_num / total_num

        print('total_num:', total_num)
        print('trainable_num:', trainable_num)
        print('trainable_ratio:', trainable_ratio)

        return {
            'total': total_num,
            'trainable': trainable_num,
            'ratio': trainable_ratio
        }

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        # 增强版小波特征提取 (内部已处理残差连接)
        x_enc = self.wavelet_transform(x_enc)

        # Embedding
        # B L N -> B N E (B L N -> B L E in the vanilla Transformer)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)

        # B N E -> B N E (B L E -> B L E in the vanilla Transformer)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # B N E -> B N S -> B S N
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :12]  # filter the covariates

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x_enc = x_enc.squeeze()
        dec_out = self.fmodel(x_enc)
        dec_out = self.forecast(dec_out)
        return dec_out[:, -self.pred_len:, :3]  # [B, L, D]