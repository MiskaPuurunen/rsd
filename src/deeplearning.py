#CNN

import torch
from torch import nn



def conv_block(in_ch, out_ch, dropout):

    return nn.Sequential(
        nn.ReLU(), #relu
        nn.MaxPool2d(2), #pool
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.ReLU(), #relu
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), #conv
        nn.BatchNorm2d(out_ch), #stabler
        nn.Dropout(dropout),
    )


class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43, dropout_conv=0.2, dropout_fc=0.5):
        super().__init__()

        self.features = nn.Sequential(

            conv_block(3, 32, dropout_conv),
            #(input + 2 x padding - kernel) / stride + 1
            # 3 * 32 * 32
            #pool = 3 * 16 * 16
            #conv = 32 * 16 * 16
            conv_block(32, 64, dropout_conv),
            conv_block(64, 128, dropout_conv),
            # conv = 128 * 4 * 4
        )

        self.classifier = nn.Sequential(
            nn.ReLU(),
            # uses last conv 128 * 4  *4
            nn.Flatten(),
            #128 to 2048
            nn.Linear(128 * 4 * 4, 256),
            #2048 to 256
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(256, num_classes),
        )



    def forward(self, x):
        return self.classifier(self.features(x))

def count_paras(deeplearning):
    return sum(p.numel() for p in deeplearning.parameters() if p.requires_grad)



if __name__ == "__main__":

    m = TrafficSignCNN()

    out = m(torch.randn(8, 3, 32, 32))

    print(m)

    print(tuple(out.shape))

    print(count_paras(m))