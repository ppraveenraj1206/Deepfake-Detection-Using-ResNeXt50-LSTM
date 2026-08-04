# model_resnext_lstm.py
import torch
import torch.nn as nn
import torchvision.models as models

class ResNeXt50_LSTM(nn.Module):
    """
    ResNeXt-50 backbone (up to layer4, keep spatial maps) + GAP -> LSTM -> binary head
    Exposes last conv activations & grads for Grad-CAM via hooks.
    """
    def __init__(self, feat_dim=2048, lstm_hidden=512, lstm_layers=1, bidir=False, dropout=0.3, pretrained=True):
        super().__init__()
        base = models.resnext50_32x4d(
            weights=models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # keep conv layers up to layer4 (exclude avgpool & fc)
        self.backbone = nn.Sequential(*list(base.children())[:-2])  # -> (B,2048,h,w)
        self.gap = nn.AdaptiveAvgPool2d((1,1))

        self.lstm = nn.LSTM(
            input_size=feat_dim, hidden_size=lstm_hidden, num_layers=lstm_layers,
            batch_first=True, bidirectional=bidir, dropout=dropout if lstm_layers>1 else 0.0
        )
        lstm_out = lstm_hidden * (2 if bidir else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_out, 1))

        # Grad-CAM buffers
        self._last_conv_acts = None
        self._last_conv_grads = None
        target_layer = self.backbone[-1]  # layer4 (Sequential)

        def fwd_hook(m, inp, out):
            self._last_conv_acts = out.detach()
        def bwd_hook(m, gin, gout):
            self._last_conv_grads = gout[0].detach()

        target_layer.register_forward_hook(fwd_hook)
        target_layer.register_full_backward_hook(bwd_hook)

    def _conv_features(self, clip):  # clip: (B,T,C,H,W)
        B, T, C, H, W = clip.shape
        x = clip.view(B*T, C, H, W)
        conv = self.backbone(x)             # (B*T, 2048, h, w)
        return conv

    def forward(self, clip):
        B, T, C, H, W = clip.shape
        conv = self._conv_features(clip)            # (B*T,2048,h,w)
        gap = self.gap(conv).view(B, T, -1)         # (B,T,2048)
        self.lstm.flatten_parameters()
        out, _ = self.lstm(gap)                     # (B,T,H)
        logits = self.head(out[:, -1, :]).squeeze(1)  # (B,)
        return logits

    # Grad-CAM accessors (after a forward+backward pass)
    def get_last_conv_maps(self):  # (B*T, C, h, w)
        return self._last_conv_acts
    def get_last_conv_grads(self): # (B*T, C, h, w)
        return self._last_conv_grads
