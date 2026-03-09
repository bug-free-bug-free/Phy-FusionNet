import math

import torch
import torch.nn as nn


class FourierPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe = torch.zeros(1, max_len, embed_dim)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


class MixtureOfHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.head_gate = nn.Sequential(
            nn.Linear(embed_dim, num_heads),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, freq_features=None):
        batch_size, seq_len, embed_dim = x.shape
        qkv = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = map(lambda tensor: tensor.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2), qkv)

        q = q * self.scaling
        scores = torch.matmul(q, k.transpose(-2, -1))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        head_out = torch.matmul(attn, v)
        head_out = head_out.transpose(1, 2)
        alpha = self.head_gate(x)
        weighted_out = alpha.unsqueeze(-1) * head_out
        out = weighted_out.reshape(batch_size, seq_len, embed_dim)
        return self.out_proj(out)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_att = self.conv1(x_cat)
        return self.sigmoid(x_att)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class MemoryEncoder(nn.Module):
    def __init__(self, embed_dim, memory_dim):
        super().__init__()
        self.conv = nn.Conv1d(embed_dim, memory_dim, kernel_size=3, padding=1)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.conv(x))


class MemoryBank(nn.Module):
    def __init__(self, capacity, memory_dim):
        super().__init__()
        self.capacity = capacity
        self.memory_dim = memory_dim
        self.register_buffer('memory_queue', torch.zeros(capacity, memory_dim))
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long))
        self.is_full = False

    def add_memory(self, memory_features):
        with torch.no_grad():
            memory_features = memory_features.detach()
            batch_size = memory_features.size(0)
            ptr = int(self.ptr[0])
            if ptr + batch_size >= self.capacity:
                self.memory_queue[ptr:] = memory_features[:self.capacity - ptr]
                self.ptr[0] = 0
                self.is_full = True
            else:
                self.memory_queue[ptr:ptr + batch_size] = memory_features
                self.ptr[0] += batch_size

    def get_memory(self):
        if not self.is_full and self.ptr[0] == 0:
            return None
        memory = self.memory_queue[:int(self.ptr[0])] if not self.is_full else self.memory_queue
        return memory.detach().clone()


class MemoryConditionedAttention(nn.Module):
    def __init__(self, embed_dim, memory_dim, num_heads):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.mem_proj = nn.Linear(memory_dim, embed_dim)

    def forward(self, x, memory):
        if memory is None:
            return x
        memory = self.mem_proj(memory).unsqueeze(0).expand(x.size(0), -1, -1)
        out, _ = self.cross_attn(query=x, key=memory, value=memory)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        self.attn = MixtureOfHeadAttention(embed_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, freq_features=None):
        x = x + self.dropout(self.attn(self.norm1(x), freq_features))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class PhyFusionNet(nn.Module):
    def __init__(self, input_dim, embed_dim, memory_dim, num_heads, num_layers, num_classes, dropout, memory_capacity):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, embed_dim)
        self.pos_encoder = FourierPositionalEncoding(embed_dim)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.cbam = CBAM(embed_dim)
        self.memory_encoder = MemoryEncoder(embed_dim, memory_dim)
        self.memory_bank = MemoryBank(memory_capacity, memory_dim)
        self.memory_conditioned_attn = MemoryConditionedAttention(embed_dim, memory_dim, num_heads)
        self.fc = nn.Linear(embed_dim, num_classes)
        self.gamma = nn.Parameter(torch.tensor(0.95))

    def forward(self, x):
        x = self.input_linear(x)
        x = x.unsqueeze(1)
        x = self.pos_encoder(x)

        stored_memory = self.memory_bank.get_memory()
        if stored_memory is not None:
            mem_conditioned_x = self.memory_conditioned_attn(x, stored_memory)
            x = x + mem_conditioned_x

        for block in self.transformer_blocks:
            x = block(x)

        seq_embedding = x.squeeze(1)
        x_reshaped_for_cbam = seq_embedding.unsqueeze(2)
        x_attended = self.cbam(x_reshaped_for_cbam)

        if self.training:
            encoded_mem = self.memory_encoder(x_attended).squeeze(2)
            self.memory_bank.add_memory(encoded_mem.detach())

        final_features = x_attended.squeeze(2)
        out = self.fc(final_features)
        return out
