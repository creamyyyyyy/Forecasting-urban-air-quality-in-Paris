"""Single-step adaptation of zhouhaoyi/Informer2020 (see informer2020/LICENSE)."""
from dataclasses import dataclass

import torch
from torch import nn

from .informer2020.attn import AttentionLayer, FullAttention, ProbAttention
from .informer2020.decoder import Decoder, DecoderLayer
from .informer2020.embed import DataEmbedding
from .informer2020.encoder import ConvLayer, Encoder, EncoderLayer


@dataclass(frozen=True)
class InformerConfig:
    enc_in: int
    dec_in: int
    seq_len: int = 24
    label_len: int = 12
    pred_len: int = 1
    c_out: int = 1
    d_model: int = 32
    n_heads: int = 4
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 64
    factor: int = 5
    dropout: float = .1
    attn: str = "prob"
    distil: bool = True


class Informer(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = self.config = config
        if c.attn != "prob" or not c.distil or c.enc_in != c.dec_in:
            raise ValueError("Expected ProbSparse self-attention, distillation and shared input channels")
        self.enc_embedding = DataEmbedding(c.enc_in, c.d_model, "timeF", "project_hour", c.dropout)
        self.dec_embedding = DataEmbedding(c.dec_in, c.d_model, "timeF", "project_hour", c.dropout)

        def attention(kind, causal, mix=False):
            inner = kind(causal, c.factor, attention_dropout=c.dropout)
            return AttentionLayer(inner, c.d_model, c.n_heads, mix=mix)

        self.encoder = Encoder([
            EncoderLayer(attention(ProbAttention, False), c.d_model, c.d_ff, c.dropout, "gelu")
            for _ in range(c.e_layers)
        ], [ConvLayer(c.d_model) for _ in range(c.e_layers-1)], nn.LayerNorm(c.d_model))
        self.decoder = Decoder([
            DecoderLayer(attention(ProbAttention, True, mix=True), attention(FullAttention, False),
                         c.d_model, c.d_ff, c.dropout, "gelu") for _ in range(c.d_layers)
        ], nn.LayerNorm(c.d_model))
        self.projection = nn.Linear(c.d_model, c.c_out)

    def decoder_inputs(self, x, history_calendar, target_calendar):
        c = self.config
        values = torch.cat((x[:, -c.label_len:], x.new_zeros(len(x), c.pred_len, c.dec_in)), dim=1)
        marks = torch.cat((history_calendar[:, -c.label_len:], target_calendar.unsqueeze(1)), dim=1)
        return values, marks

    def forward(self, x, history_calendar, target_calendar):
        c = self.config
        if x.shape[1:] != (c.seq_len, c.enc_in) or history_calendar.shape != (len(x), c.seq_len, 6) or target_calendar.shape != (len(x), 6):
            raise ValueError("Invalid measurement window or calendar shape")
        dec, marks = self.decoder_inputs(x, history_calendar, target_calendar)
        memory, _ = self.encoder(self.enc_embedding(x, history_calendar))
        decoded = self.decoder(self.dec_embedding(dec, marks), memory)
        return self.projection(decoded[:, -c.pred_len:])
