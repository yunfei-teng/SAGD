import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

def kaiming_weights_init(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)
is_affine = is_track_running_stats = True

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)

class View(nn.Module):
    def __init__(self):
        super(View, self).__init__()
    def forward(self, x):
        return x.view(x.size(0), -1)

class CNN5(nn.Module):
    """
    CNN‑5 : 5‑convolutional‑layer classifier for 28×28 RGB images

    Pipeline & tensor shapes
    ┌─────────────────── Input ─────────────────────┐
    │   3 × 28 × 28                                     │
    ├────────────── Block 1 (2 conv + pool) ───────────┤
    │  64 × 14 × 14                                    │
    ├────────────── Block 2 (2 conv + pool) ───────────┤
    │ 128 ×  7 ×  7                                    │
    ├────────────── Block 3 (1 conv) ──────────────────┤
    │ 256 ×  7 ×  7                                    │
    ├────────── Global AvgPool (7×7 → 1×1) ────────────┤
    │ 256                                             │
    └────────────── Fully‑connected ──────────────────┘
    
    logits →  num_classes
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # -------- Block 1: 3 → 64 → 64 ; 28 → 14 --------
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)      # 28 → 14
        )

        # -------- Block 2: 64 → 128 → 128 ; 14 → 7 -------
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)      # 14 → 7
        )

        # -------- Block 3: 128 → 256 (single conv) -------
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # -------- Classification head --------------------
        self.fc = nn.Linear(256, num_classes)
        self._init_weights()

    # ----------------------------------------------------
    # Kaiming/He initialisation for ReLU layers
    # ----------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ----------------------------------------------------
    # Forward pass
    # ----------------------------------------------------
    def forward(self, x):
        x = self.block1(x)                    # 64 × 14 × 14
        x = self.block2(x)                    # 128 × 7 × 7
        x = self.block3(x)                    # 256 × 7 × 7
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)  # 256
        return self.fc(x)                     # logits

def cnn5(num_classes: int = 10) -> CNN5:
    return CNN5(num_classes)

# 7-layer model from section 5.1 of EASGD paper (https://arxiv.org/pdf/1412.6651.pdf)
class EASGD_7_layer(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(  3,  64, 5), nn.ReLU(True), nn.MaxPool2d(2, 2), # 32
            nn.Conv2d( 64, 128, 5), nn.ReLU(True), nn.MaxPool2d(2, 2), # 12
            nn.Conv2d(128,  64, 3), nn.ReLU(True), # 256
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 256), nn.Dropout(0.5), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(x.size(0), -1))
        return x

def easgd7l(num_classes=10):
    return EASGD_7_layer(num_classes)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(planes, affine=is_affine, track_running_stats=is_track_running_stats)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(planes, affine=is_affine, track_running_stats=is_track_running_stats)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                """ For CIFAR10 ResNet paper uses option A """
                self.shortcut = LambdaLayer(lambda x: F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes//4, planes//4), "constant", 0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride),
                    nn.BatchNorm2d(self.expansion * planes, affine=is_affine, track_running_stats=is_track_running_stats)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes):
        super(ResNet, self).__init__()
        self.in_planes = 16
        self.features  = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16, affine=is_affine, track_running_stats=is_track_running_stats)
        )
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)
        self.apply(kaiming_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.features(x))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def resnet20(num_classes=10):
    return ResNet(BasicBlock, [3, 3, 3], num_classes)

def resnet34(num_classes=10):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)

# VGG16 for CIFAR10: https://github.com/chengyangfu/pytorch-vgg-cifar10
def vgg_make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(True)]
            else:
                layers += [conv2d, nn.ReLU(True)]
            in_channels = v
    return nn.Sequential(*layers)

class VGG(nn.Module):
    ''' VGG model '''
    def __init__(self, features, num_classes):
        super(VGG, self).__init__()
        self.features = features
        self.classifier = nn.Sequential(
            nn.Dropout(), nn.Linear(512, 512), nn.ReLU(True),
            nn.Dropout(), nn.Linear(512, 512), nn.ReLU(True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(x.size(0), -1))
        return x

cfg = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],
}

def vgg16(num_classes=10):
    # VGG 16-layer model (configuration D)
    return VGG(vgg_make_layers(cfg['D'], batch_norm=True), num_classes)

class wide_basic(nn.Module):
    def __init__(self, in_planes, planes, dropout_rate, stride=1):
        super(wide_basic, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, bias=True)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=True),
            )

    def forward(self, x):
        out = self.dropout(self.conv1(F.relu(self.bn1(x))))
        out = self.conv2(F.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out

class Wide_ResNet(nn.Module):
    def __init__(self, depth, widen_factor, dropout_rate, num_classes):
        super(Wide_ResNet, self).__init__()
        self.in_planes = 8
        assert ((depth - 4) % 6 ==0), 'Wide-resnet depth should be 6n+4'
        n = (depth - 4) / 6; k = widen_factor
        nStages = [self.in_planes, self.in_planes * k, 2* self.in_planes * k, 4 * self.in_planes * k]

        self.conv1  = nn.Conv2d(3, nStages[0], kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = self._wide_layer(wide_basic, nStages[1], n, dropout_rate, stride=1)
        self.layer2 = self._wide_layer(wide_basic, nStages[2], n, dropout_rate, stride=2)
        self.layer3 = self._wide_layer(wide_basic, nStages[3], n, dropout_rate, stride=2)
        self.batch_norm = nn.BatchNorm2d(nStages[3])
        self.classifier = nn.Linear(nStages[3], num_classes)

    def _wide_layer(self, block, planes, num_blocks, dropout_rate, stride):
        strides = [stride] + [1]*(int(num_blocks)-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, dropout_rate, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(self.batch_norm(F.relu(out)), 7)
        out = self.classifier(torch.flatten(out, 1))
        return out

def wrn16x10(num_classes=100):
    return Wide_ResNet(16, 10, 0.3, num_classes)

def wrn28x10(num_classes=100):
    return Wide_ResNet(28, 10, 0.3, num_classes)

def wrn40x10(num_classes=100):
    return Wide_ResNet(40, 10, 0.3, num_classes)

# === Use a modified ResNet-18 for SVHN dataset ===
class SVHNBasicBlock(nn.Module):
    expansion = 1 # output channel multiplier (kept at 1)
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample      # 1×1 conv if we need to match shapes

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class SVHNResNet18(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()

        # -------- Stem: (3×32×32) → (64×32×32) --------------------
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.relu  = nn.ReLU(inplace=True)
        # (No early max‑pool)

        # -------- Four stages, 2 blocks each ----------------------
        self.layer1 = self._make_layer( 64, blocks=2, stride=1)  # 32×32
        self.layer2 = self._make_layer(128, blocks=2, stride=2)  # 16×16
        self.layer3 = self._make_layer(256, blocks=2, stride=2)  # 8×8
        self.layer4 = self._make_layer(512, blocks=2, stride=2)  # 4×4

        self.pool = nn.AdaptiveAvgPool2d(1)        # 512×1×1
        self.fc   = nn.Linear(512, num_classes)

        self._init_weights()

    # ---- helper to stack residual blocks -------------------------
    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes)
            )
        layers = [SVHNBasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(SVHNBasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    # ---- Kaiming/He weight initialisation ------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.)
                nn.init.constant_(m.bias, 0.)

    # ---- Forward pass -------------------------------------------
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))  # stem
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)            # global pool → (B, 512)
        return self.fc(x)                      # logits

def resnet18(num_classes=10):
    return SVHNResNet18(num_classes)