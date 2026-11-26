import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights


class CSRNetB(nn.Module):
    def __init__(self, pretrained=True):
        super(CSRNetB, self).__init__()

        self.frontend = make_layers([
            64, 64, "M",
            128, 128, "M",
            256, 256, 256, "M",
            512, 512, 512
        ])

        self.backend = make_layers(
            [512, 512, 512, 256, 128, 64],
            in_channels=512,
            dilation_rate=2
        )

        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        self._initialize_weights()

        if pretrained:
            self._load_pretrained_frontend()

    def forward(self, x):
        return self.output_layer(self.backend(self.frontend(x)))

    def _load_pretrained_frontend(self):
        print("Loading ImageNet-pretrained VGG16 frontend...")
        vgg = vgg16(weights=VGG16_Weights.DEFAULT)
        self.frontend.load_state_dict(vgg.features[:23].state_dict())
        print("Pretrained VGG16 frontend loaded successfully.")

    def _initialize_weights(self):
        for module in self.backend.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.01)
        if self.output_layer.bias is not None:
            nn.init.constant_(self.output_layer.bias, 0.0)


def make_layers(cfg, in_channels=3, batch_norm=False, dilation_rate=1):
    layers = []
    for value in cfg:
        if value == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(
                in_channels, value, kernel_size=3,
                padding=dilation_rate, dilation=dilation_rate
            )
            layers.append(conv)
            if batch_norm:
                layers.append(nn.BatchNorm2d(value))
            layers.append(nn.ReLU(inplace=True))
            in_channels = value
    return nn.Sequential(*layers)


if __name__ == "__main__":
    model = CSRNetB(pretrained=False)
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        y = model(x)
    print("Input Shape :", x.shape)
    print("Output Shape:", y.shape)
    print("CSRNet-B model test completed.")
