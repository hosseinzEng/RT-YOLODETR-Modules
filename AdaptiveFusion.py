class AdaptiveFusion(nn.Module):
    def __init__(self, c1, c2, c_out, reduction=4):
        super().__init__()

        self.c_out = c_out
        self.proj1 = (
            nn.Identity()
            if c1 == c_out
            else nn.Conv2d(c1, c_out, 1, 1, 0, bias=False)
        )
        self.proj2 = (
            nn.Identity()
            if c2 == c_out
            else nn.Conv2d(c2, c_out, 1, 1, 0, bias=False)
        )

        hidden = 2
        self.router = nn.Sequential(
            nn.Conv2d(c_out * 2, hidden, 1, 1, 0, bias=True),
            nn.ReLU(inplace=True),
        )

        self.dwconv = nn.Conv2d(
            c_out,
            c_out,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=c_out,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x1, x2 = x

        if x1.shape[-2:] != x2.shape[-2:]:
            x2 = F.interpolate(
                x2,
                size=x1.shape[-2:],
                mode="nearest",
            )

        x1 = self.proj1(x1)
        x2 = self.proj2(x2)

        pooled = torch.cat([x1, x2], dim=1)
        pooled = F.adaptive_avg_pool2d(pooled, 1)

        logits = self.router(pooled)

        # [B, 2, 1, 1]
        weights = torch.softmax(logits, dim=1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]

        out = w1 * x1 + w2 * x2

        out = self.dwconv(out)
        out = self.bn(out)
        out = self.act(out)

        return out