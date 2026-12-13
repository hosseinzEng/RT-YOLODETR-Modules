class ECA(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k,
            padding=(k - 1) // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        B, C, _, _ = x.shape
        y = self.avgpool(x).view(B, C)
        y = y.unsqueeze(1)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.squeeze(1).unsqueeze(-1).unsqueeze(-1)

        return x * y

class CA(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        hidden = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.Hardswish()

        self.conv_h = nn.Conv2d(hidden, channels, 1)
        self.conv_w = nn.Conv2d(hidden, channels, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        identity = x

        b, c, h, w = x.shape

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).transpose(2, 3)

        y = torch.cat([x_h, x_w], dim=2)

        y = self.act(self.bn(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)

        x_w = x_w.transpose(2, 3)

        a_h = self.sigmoid(self.conv_h(x_h))
        a_w = self.sigmoid(self.conv_w(x_w))

        return identity * a_h * a_w

class ECACA(nn.Module):

    def __init__(self,
                 c1,
                 c2=None,
                 reduction=32,
                 gamma=2,
                 b=1,
                 shortcut=True):
        super().__init__()

        c2 = c1 if c2 is None else c2
        self.shortcut = shortcut and c1 == c2
        if c1 != c2:
            self.conv = nn.Conv2d(c1, c2, 1, bias=False)
            self.bn = nn.BatchNorm2d(c2)
        else:
            self.conv = nn.Identity()
            self.bn = nn.Identity()
        self.eca = ECA(c2, gamma, b)
        self.ca = CA(c2, reduction)

    def forward(self, x):

        identity = x
        x = self.bn(self.conv(x))
        x = self.eca(x)
        x = self.ca(x)
        if self.shortcut:
            x = x + identity

        return x

