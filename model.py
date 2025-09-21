# src/model.py
import torch, torch.nn as nn, torch.nn.functional as F

NUM_CLASSES = 5  # A,C,G,T,blank

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, k, s=1, d=1):
        super().__init__()
        p = (k//2) * d
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=k, stride=s, padding=p, dilation=d, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x); x = self.pw(x); x = self.bn(x)
        return self.act(x)

class ConvStack(nn.Module):
    def __init__(self, in_ch=1, channels=(128,128,256,256), ks=(5,5,5,5), strides=(2,1,2,1), dilations=(1,1,2,2)):
        super().__init__()
        layers = []
        cprev = in_ch
        for c,k,s,d in zip(channels, ks, strides, dilations):
            layers.append(DepthwiseSeparableConv1d(cprev, c, k, s, d))
            cprev = c
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # (B,1,T) -> (B,C,T')
        return self.net(x)

class Basecaller(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, cnn_channels=(128,128,256,256), lstm_hidden=512, lstm_layers=3, dropout=0.1):
        super().__init__()
        self.cnn = ConvStack(in_ch=1, channels=cnn_channels)
        feat_c = cnn_channels[-1]
        self.proj = nn.Conv1d(feat_c, lstm_hidden, kernel_size=1)
        self.lstm = nn.LSTM(input_size=lstm_hidden, hidden_size=lstm_hidden, num_layers=lstm_layers,
                            dropout=dropout, bidirectional=True, batch_first=False)
        self.classifier = nn.Linear(2*lstm_hidden, num_classes)

    def forward(self, x, x_lens):
        feat = self.cnn(x)            # (B,C,T')
        feat = self.proj(feat)        # (B,H,T')
        feat = feat.permute(2,0,1)    # (T',B,H)
        # Estimate new lengths from shrink ratio
        time_reduction = x.shape[-1] / feat.shape[0]
        new_lens = (x_lens.float() / time_reduction).long().clamp(min=1)
        out,_ = self.lstm(feat)       # (T',B,2H)
        logits = self.classifier(out) # (T',B,C)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, new_lens