class PartialAttention(nn.Module):
    """
    Partial self-attention + Conv expansion/compression block.

    Designed to replace the self-attention module in
    Ultralytics RT-DETR DeformableTransformerDecoderLayer.

    Input:
        query: [N, B, C]
        key:   [N, B, C]
        value: [N, B, C]

    Output:
        [N, B, C]

    Architecture:

        C
        ├── C/2 -> Self-Attention -> Residual
        │                 ↓
        │              Conv C/2 -> C
        │                 ↓
        │              Conv C -> C/2
        │                 ↓
        │              Residual
        │
        └── C/2 -> Bypass

        [C/2 + C/2] -> C
    """

    def __init__(
        self,
        d_model=256,
        num_heads=8,
        attn_ratio=0.5,
        dropout=0.0,
        use_norm=False,
        expansion=2,
    ):
        super().__init__()

        if not 0.0 < attn_ratio <= 1.0:
            raise ValueError(
                f"attn_ratio must be in (0, 1], got {attn_ratio}"
            )

        self.d_model = d_model
        self.attn_dim = int(d_model * attn_ratio)
        self.bypass_dim = d_model - self.attn_dim

        if self.attn_dim % num_heads != 0:
            raise ValueError(
                f"Attention dimension {self.attn_dim} must be "
                f"divisible by num_heads {num_heads}."
            )

        self.norm = (
            nn.LayerNorm(d_model)
            if use_norm
            else nn.Identity()
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=self.attn_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,  # VERY IMPORTANT: [N, B, C]
        )

        self.attn_dropout = nn.Dropout(dropout)

        hidden_dim = int(self.attn_dim * expansion)

        self.conv1 = nn.Conv1d(
            in_channels=self.attn_dim,
            out_channels=hidden_dim,
            kernel_size=1,
            bias=True,
        )

        self.act = nn.GELU()

        self.conv2 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=self.attn_dim,
            kernel_size=1,
            bias=True,
        )

        self.conv_dropout = nn.Dropout(dropout)

        self.out_proj = nn.Linear(
            self.attn_dim + self.bypass_dim,
            d_model,
        )

    def forward(
        self,
        query,
        key,
        value,
        attn_mask=None,
    ):
        """
        query/key/value:
            [N, B, C]

        attn_mask:
            [N, N]
        """

        if query.dim() != 3:
            raise ValueError(
                f"Expected query to have 3 dimensions, "
                f"got {query.shape}"
            )

        if query.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected C={self.d_model}, "
                f"got query.shape={query.shape}"
            )

        if key.shape != query.shape:
            raise ValueError(
                f"query and key shapes must match, "
                f"got {query.shape} and {key.shape}"
            )

        if value.shape != query.shape:
            raise ValueError(
                f"query and value shapes must match, "
                f"got {query.shape} and {value.shape}"
            )
        
        query = self.norm(query)
        key = self.norm(key)
        value = self.norm(value)

        q_attn = query[..., :self.attn_dim]
        k_attn = key[..., :self.attn_dim]
        v_attn = value[..., :self.attn_dim]

        bypass = value[..., self.attn_dim:]

        attn_out, _ = self.self_attn(
            q_attn,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            need_weights=False,
        )

        x_attn = v_attn + self.attn_dropout(attn_out)

        conv_input = x_attn.transpose(0, 1).transpose(1, 2)

        conv_residual = conv_input

        conv_out = self.conv1(conv_input)

        conv_out = self.act(conv_out)

        conv_out = self.conv2(conv_out)

        conv_out = conv_residual + self.conv_dropout(conv_out)

        x_attn = conv_out.transpose(1, 2).transpose(0, 1)

        out = torch.cat(
            [x_attn, bypass],
            dim=-1,
        )

        out = self.out_proj(out)

        return out
