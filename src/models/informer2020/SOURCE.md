# Informer2020 核心模块来源

官方仓库为 [zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020/tree/29f2a739226a509202a092b464163da81fa74960)。固定提交为 `29f2a739226a509202a092b464163da81fa74960`。原始 Apache License 2.0 全文随本目录的 LICENSE 分发。

attn.py、encoder.py、decoder.py、embed.py 来自上游 models 目录，masking.py 来自 utils。项目改动有两处：attn.py 使用相对导入查找同目录的 mask；embed.py 为第三阶段的六维小时日历增加 timeF 输入宽度。项目侧的 informer.py 按上游 models/model.py 组合模块，封装单步预测和 decoder 零占位。编码器及解码器自注意力使用 ProbAttention，交叉注意力使用 FullAttention；层间保留卷积蒸馏。沿用 GELU 和上游解码器 mix 设置。
