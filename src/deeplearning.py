#CNN

import torch
from torch import nn



def conv_block(in_ch, out_ch, dropout, first=False):

    layers = []
    if not first:
        layers.append(nn.ReLU()) #relu

    layers += [
        nn.MaxPool2d(2), #pool
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.ReLU(), #relu
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.Dropout(dropout),
    ]
    return nn.Sequential(*layers)



class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43, dropout_conv=0.2, dropout_fc=0.5, widths=(32, 64, 128), fc_size=256):
        super().__init__()

        blocks = []
        in_ch = 3
        for i, w in enumerate(widths):
            blocks.append(conv_block(in_ch, w, dropout_conv, first=(i == 0)))
            #(input + 2 x padding - kernel) / stride + 1
            # 3 * 32 * 32
            #pool = 3 * 16 * 16
            #conv = 32 * 16 * 16
            in_ch = w
        self.features = nn.Sequential(*blocks)
        # conv = 128 * 4 * 4

        self.shrink = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.ReLU(),
            # uses last conv 128 * 4  *4
            nn.Flatten(),
            #128 to 2048
            nn.Linear(in_ch * 4 * 4, fc_size),
            #2048 to 256
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(fc_size, num_classes),
        )



    def forward(self, x):
        return self.classifier(self.shrink(self.features(x)))

def count_paras(deeplearning):
    return sum(p.numel() for p in deeplearning.parameters() if p.requires_grad)



if __name__ == "__main__":

    m = TrafficSignCNN()

    out = m(torch.randn(8, 3, 32, 32))

    print(m)

    print(tuple(out.shape))

    print(count_paras(m))
#CNN

import torch
from torch import nn



def conv_block(in_ch, out_ch, dropout, first=False):

    layers = []
    if not first:
        layers.append(nn.ReLU()) #relu

    layers += [
        nn.MaxPool2d(2), #pool
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.ReLU(), #relu
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.Dropout(dropout),
    ]
    return nn.Sequential(*layers)


class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43, dropout_conv=0.2, dropout_fc=0.5, widths=(32, 64, 128), fc_size=256):
        super().__init__()

        blocks = []
        in_ch = 3
        for i, w in enumerate(widths):
            blocks.append(conv_block(in_ch, w, dropout_conv, first=(i == 0)))
            #(input + 2 x padding - kernel) / stride + 1
            # 3 * 32 * 32
            #pool = 3 * 16 * 16
            #conv = 32 * 16 * 16
            in_ch = w
        self.features = nn.Sequential(*blocks)
        # conv = 128 * 4 * 4

        self.shrink = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.ReLU(),
            # uses last conv 128 * 4  *4
            nn.Flatten(),
            #128 to 2048
            nn.Linear(in_ch * 4 * 4, fc_size),
            #2048 to 256
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(fc_size, num_classes),
        )



    def forward(self, x):
        return self.classifier(self.shrink(self.features(x)))

def count_paras(deeplearning):
    return sum(p.numel() for p in deeplearning.parameters() if p.requires_grad)



if __name__ == "__main__":

    m = TrafficSignCNN()

    out = m(torch.randn(8, 3, 32, 32))

    print(m)

    print(tuple(out.shape))

    print(count_paras(m))