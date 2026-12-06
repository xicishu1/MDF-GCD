import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class MLPHead(nn.Module):
    def __init__(self, in_channels, mlp_hidden_size=2048, out_channels=128):
        super(MLPHead, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(in_channels, mlp_hidden_size),
            nn.BatchNorm1d(mlp_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden_size, out_channels)
        )

    def forward(self, x):
        return self.net(x)

class ComplexConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ComplexConv, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.padding = padding

        self.conv_re = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)
        self.conv_im = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):
        x_real = x[:, 0:x.shape[1]//2, :]
        x_img = x[:, x.shape[1] // 2 : x.shape[1], :]
        real = self.conv_re(x_real) - self.conv_im(x_img)
        imaginary = self.conv_re(x_img) + self.conv_im(x_real)
        output = torch.cat((real, imaginary), dim=1)
        return output

class SqueezeExciteBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(SqueezeExciteBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)

    def forward(self, x):
        out = self.avg_pool(x).squeeze(-1)
        out = F.relu(self.fc1(out))
        out = torch.sigmoid(self.fc2(out))
        out = out.unsqueeze(-1)
        return x * out

class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True, 
                 nlayers=3, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        elif nlayers != 0:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x_orig, x_refined=None):
        x_proj_orig = self.mlp(x_orig)
        x_orig_norm = nn.functional.normalize(x_orig, dim=-1, p=2) 
        logits_orig = self.last_layer(x_orig_norm)

        if not self.training:
            return x_proj_orig, logits_orig

        x_proj_refined = self.mlp(x_refined)
        x_refined_norm = nn.functional.normalize(x_refined, dim=-1, p=2)
        logits_refined = self.last_layer(x_refined_norm)
        return x_proj_orig, logits_orig, x_proj_refined, logits_refined


class ContrastiveLearningViewGenerator(object):

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        if not isinstance(self.base_transform, list):
            return [self.base_transform(x) for i in range(self.n_views)]
        else:
            return [self.base_transform[i](x) for i in range(self.n_views)]

class SupConLoss(torch.nn.Module):
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

def nn_info_nce_logits(features, nn_features, n_views=2, temperature=1.0, device='cuda'):
    b_ = int(features.size(0) / n_views)

    features = F.normalize(features, dim=1)
    nn_features = F.normalize(nn_features, dim=1)

    positives = torch.sum(features * nn_features, dim=1, keepdim=True)

    similarity_matrix = torch.matmul(features, features.T)

    labels = torch.cat([torch.arange(b_) for i in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    labels_out = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature
    return logits, labels_out

def info_nce_logits(features, n_views=2, temperature=1.0, device='cuda'):

    b_ = 0.5 * int(features.size(0))

    labels = torch.cat([torch.arange(b_) for i in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    features = F.normalize(features, dim=1)

    similarity_matrix = torch.matmul(features, features.T)

    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature
    return logits, labels


def get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]


class DistillLoss(nn.Module):
    def __init__(self, warmup_teacher_temp_epochs, nepochs, 
                 ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
                 student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp
        self.ncrops = ncrops
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp,
                        teacher_temp, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
        ))

    def forward(self, student_output, teacher_output, epoch):
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        temp = self.teacher_temp_schedule[epoch]
        teacher_out = F.softmax(teacher_output / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        return total_loss

# Parallel complex kernels capture RF distortions at multiple temporal scales.
class MultiScaleComplexConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        
        self.conv_k1 = ComplexConv(in_channels, out_channels, kernel_size=1, stride=stride)
        self.conv_k3 = ComplexConv(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv_k5 = ComplexConv(in_channels, out_channels, kernel_size=5, stride=stride, padding=2)
        

    def forward(self, x):
        out1 = self.conv_k1(x)
        out3 = self.conv_k3(x)
        out5 = self.conv_k5(x)
        return out3 + out5 + out1


AVAILABLE_FEATURE_EXTRACTORS = (
    'ms_complex_se',
    'cnn1d',
    'complex_cnn',
    'resnet1d',
    'tcn',
    'transformer',
    'timenet',
    'inceptiontime',
)


def normalize_feature_extractor_name(name):
    key = name.lower().replace('-', '_')
    aliases = {
        'ours': 'ms_complex_se',
        'rffgcd': 'ms_complex_se',
        'cnn': 'cnn1d',
        'complex': 'complex_cnn',
        'resnet': 'resnet1d',
        'resnet_1d': 'resnet1d',
        'transformer1d': 'transformer',
        'time_net': 'timenet',
        'timenet_gru': 'timenet',
        'gru': 'timenet',
        'inception': 'inceptiontime',
        'inception_time': 'inceptiontime',
    }
    return aliases.get(key, key)


class ConvBNAct1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None,
                 dilation=1, dropout=0.0):
        super().__init__()
        if padding is None:
            padding = (kernel_size // 2) * dilation
        layers = [
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ComplexConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, use_se=False):
        super().__init__()
        self.conv = ComplexConv(in_channels, out_channels, kernel_size=kernel_size,
                                stride=stride, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm1d(out_channels * 2)
        self.se = SqueezeExciteBlock(out_channels * 2) if use_se else nn.Identity()

    def forward(self, x):
        return self.se(self.bn(F.relu(self.conv(x))))


class PlainCNNExtractor1D(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [64, 64, 64, 128, 128, 128, 128, 128, 128]
        layers = []
        in_channels = 2
        for out_channels in channels:
            layers.append(ConvBNAct1D(in_channels, out_channels, kernel_size=5,
                                      stride=2, padding=2))
            in_channels = out_channels
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SingleScaleComplexCNNExtractor1D(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 1
        for _ in range(9):
            layers.append(ComplexConvBlock(in_channels, 64, kernel_size=3,
                                           stride=2, use_se=False))
            in_channels = 64
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.shortcut(x))


class ResNetExtractor1D(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [64, 64, 64, 128, 128, 128, 128, 128, 128]
        blocks = []
        in_channels = 2
        for out_channels in channels:
            blocks.append(ResidualBlock1D(in_channels, out_channels, stride=2))
            in_channels = out_channels
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class TCNBlock1D(nn.Module):
    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct1D(channels, channels, kernel_size=3, dilation=dilation,
                        dropout=dropout),
            ConvBNAct1D(channels, channels, kernel_size=3, dilation=dilation,
                        dropout=dropout),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class TCNExtractor1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct1D(2, 128, kernel_size=7, stride=4, padding=3)
        self.blocks = nn.Sequential(*[
            TCNBlock1D(128, dilation=d) for d in (1, 2, 4, 8, 16, 32)
        ])
        self.pool = nn.AdaptiveAvgPool1d(16)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.pool(x)


class TransformerExtractor1D(nn.Module):
    def __init__(self, embed_dim=128, patch_size=16, num_layers=3,
                 num_heads=8, ff_dim=256, dropout=0.1):
        super().__init__()
        self.patch_embed = nn.Conv1d(2, embed_dim, kernel_size=patch_size,
                                     stride=patch_size, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, 512, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.pool = nn.AdaptiveAvgPool1d(16)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        x = self.patch_embed(x).transpose(1, 2)
        length = x.shape[1]
        if length <= self.pos_embed.shape[1]:
            pos = self.pos_embed[:, :length, :]
        else:
            pos = F.interpolate(self.pos_embed.transpose(1, 2), size=length,
                                mode='linear', align_corners=False).transpose(1, 2)
        x = self.norm(x + pos)
        x = self.encoder(x)
        x = x.transpose(1, 2)
        return self.pool(x)


class TimeNetExtractor1D(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.pre = nn.Sequential(
            ConvBNAct1D(2, 64, kernel_size=9, stride=4, padding=4),
            ConvBNAct1D(64, 64, kernel_size=7, stride=4, padding=3),
        )
        self.gru = nn.GRU(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.bn = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(16)

    def forward(self, x):
        x = self.pre(x)
        x, _ = self.gru(x.transpose(1, 2))
        x = F.gelu(self.bn(x.transpose(1, 2)))
        return self.pool(x)


class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, out_channels=128, bottleneck_channels=32):
        super().__init__()
        branch_channels = out_channels // 4
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels,
                                    kernel_size=1, bias=False)
        self.conv_k9 = nn.Conv1d(bottleneck_channels, branch_channels,
                                 kernel_size=9, padding=4, bias=False)
        self.conv_k19 = nn.Conv1d(bottleneck_channels, branch_channels,
                                  kernel_size=19, padding=9, bias=False)
        self.conv_k39 = nn.Conv1d(bottleneck_channels, branch_channels,
                                  kernel_size=39, padding=19, bias=False)
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1, bias=False),
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1,
                                  bias=False) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        z = self.bottleneck(x)
        out = torch.cat([
            self.conv_k9(z),
            self.conv_k19(z),
            self.conv_k39(z),
            self.pool_branch(x),
        ], dim=1)
        return F.gelu(self.bn(out) + self.shortcut(x))


class InceptionTimeExtractor1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvBNAct1D(2, 64, kernel_size=7, stride=4, padding=3)
        self.blocks = nn.Sequential(
            InceptionModule1D(64, 128),
            InceptionModule1D(128, 128),
            InceptionModule1D(128, 128),
            InceptionModule1D(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool1d(16)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.pool(x)


def build_feature_extractor(name):
    key = normalize_feature_extractor_name(name)
    if key == 'cnn1d':
        return PlainCNNExtractor1D()
    if key == 'complex_cnn':
        return SingleScaleComplexCNNExtractor1D()
    if key == 'resnet1d':
        return ResNetExtractor1D()
    if key == 'tcn':
        return TCNExtractor1D()
    if key == 'transformer':
        return TransformerExtractor1D()
    if key == 'timenet':
        return TimeNetExtractor1D()
    if key == 'inceptiontime':
        return InceptionTimeExtractor1D()
    raise ValueError(
        f"Unknown feature_extractor '{name}'. "
        f"Choose one of: {', '.join(AVAILABLE_FEATURE_EXTRACTORS)}"
    )

# Cross-attention reconstructs features from sampled local patterns.
class PartSamplingAttention1D(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, parts):
        B, L, C = x.shape
        N = parts.shape[1]

        q = self.q(x).reshape(B, L, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(parts).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(parts).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x_refined = (attn @ v).transpose(1, 2).reshape(B, L, C)
        x_refined = self.proj(x_refined)
        x_refined = self.proj_drop(x_refined)

        return x_refined.transpose(1, 2)

# Adaptive sampling isolates complementary fine-grained RF patterns.
class MPSAPartExtractor1D(nn.Module):
    def __init__(self, dim, num_parts):
        super().__init__()
        self.num_parts = num_parts
        
        self.linear = nn.Linear(dim, num_parts)
        self.activation = nn.GELU()
        
        self.part_pos = nn.Parameter(torch.zeros(1, 16, num_parts))
        nn.init.normal_(self.part_pos, std=0.02)
        
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        B, L, C = x_t.shape
        
        parts_logits = self.linear(x_t)
        parts_logits = self.activation(parts_logits)
        
        pos = F.interpolate(self.part_pos.transpose(1, 2), size=L, mode='linear', align_corners=False)
        pos = pos.transpose(1, 2)
        
        parts_logits = parts_logits + pos
        
        sample_map = self.softmax(parts_logits.transpose(1, 2))
        
        part_features = sample_map @ x_t
        
        return part_features.transpose(1, 2), sample_map

class Encoder(nn.Module):
    def __init__(self, num_parts=3, feature_extractor='ms_complex_se', **kwargs):
        super(Encoder, self).__init__()
        
        self.num_parts = num_parts
        self.feature_extractor_name = normalize_feature_extractor_name(feature_extractor)
        if self.feature_extractor_name not in AVAILABLE_FEATURE_EXTRACTORS:
            raise ValueError(
                f"Unknown feature_extractor '{feature_extractor}'. "
                f"Choose one of: {', '.join(AVAILABLE_FEATURE_EXTRACTORS)}"
            )
        self.feature_extractor = None
        
        # Nine complex multi-scale blocks use channel-wise recalibration.
        self.conv1 = MultiScaleComplexConv(in_channels=1, out_channels=64, stride=2)
        self.bn1 = nn.BatchNorm1d(num_features=128)
        self.se1 = SqueezeExciteBlock(128)
        
        self.conv2 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn2 = nn.BatchNorm1d(num_features=128)
        self.se2 = SqueezeExciteBlock(128)
        
        self.conv3 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn3 = nn.BatchNorm1d(num_features=128)
        self.se3 = SqueezeExciteBlock(128)

        self.conv4 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        self.se4 = SqueezeExciteBlock(128)

        self.conv5 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn5 = nn.BatchNorm1d(num_features=128)
        self.se5 = SqueezeExciteBlock(128)

        self.conv6 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn6 = nn.BatchNorm1d(num_features=128)
        self.se6 = SqueezeExciteBlock(128)

        self.conv7 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn7 = nn.BatchNorm1d(num_features=128)
        self.se7 = SqueezeExciteBlock(128)

        self.conv8 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn8 = nn.BatchNorm1d(num_features=128)
        self.se8 = SqueezeExciteBlock(128)

        self.conv9 = MultiScaleComplexConv(in_channels=64, out_channels=64, stride=2)
        self.bn9 = nn.BatchNorm1d(num_features=128)
        self.se9 = SqueezeExciteBlock(128)

        if self.feature_extractor_name != 'ms_complex_se':
            self.feature_extractor = build_feature_extractor(self.feature_extractor_name)
            original_modules = (
                self.conv1, self.bn1, self.se1,
                self.conv2, self.bn2, self.se2,
                self.conv3, self.bn3, self.se3,
                self.conv4, self.bn4, self.se4,
                self.conv5, self.bn5, self.se5,
                self.conv6, self.bn6, self.se6,
                self.conv7, self.bn7, self.se7,
                self.conv8, self.bn8, self.se8,
                self.conv9, self.bn9, self.se9,
            )
            for module in original_modules:
                for param in module.parameters():
                    param.requires_grad = False

        self.flatten = nn.Flatten()
        
        self.fc = nn.LazyLinear(1024)
        self.fc_refined = nn.LazyLinear(1024)
        self.part_extractor = MPSAPartExtractor1D(dim=128, num_parts=self.num_parts)
        
        self.part_attention = PartSamplingAttention1D(dim=128)

    def forward(self, x):
        x_input = x[:, :, :4800]

        if self.feature_extractor is None:
            x = self.se1(self.bn1(F.relu(self.conv1(x_input))))
            x = self.se2(self.bn2(F.relu(self.conv2(x))))
            x = self.se3(self.bn3(F.relu(self.conv3(x))))
            x = self.se4(self.bn4(F.relu(self.conv4(x))))
            x = self.se5(self.bn5(F.relu(self.conv5(x))))
            x = self.se6(self.bn6(F.relu(self.conv6(x))))
            x = self.se7(self.bn7(F.relu(self.conv7(x))))
            x = self.se8(self.bn8(F.relu(self.conv8(x))))
            x_orig = self.se9(self.bn9(F.relu(self.conv9(x))))
        else:
            x_orig = self.feature_extractor(x_input)
        
        embedding_orig = F.relu(self.fc(self.flatten(x_orig)))
        
        # The auxiliary pattern branch is disabled at inference.
        if not self.training:
            return embedding_orig

        x_detach = x_orig
        part_vectors, maps = self.part_extractor(x_detach)
        x_refined = self.part_attention(x_detach.transpose(1, 2), part_vectors.transpose(1, 2))
        embedding_refined = F.relu(self.fc_refined(self.flatten(x_refined))) 
        
        return embedding_orig, embedding_refined, maps, part_vectors

class PartAwareDINOModel(nn.Module):
    def __init__(self, backbone, projector):
        super(PartAwareDINOModel, self).__init__()
        self.backbone = backbone
        self.projector = projector

    def forward(self, x):
        if not self.training:
            embedding_orig = self.backbone(x)
            proj_orig, logits_orig = self.projector(embedding_orig)
            return proj_orig, logits_orig
        embedding_orig, embedding_refined, maps, part_vectors = self.backbone(x)
        proj_orig, logits_orig, proj_refined, logits_refined = self.projector(embedding_orig, embedding_refined)
        
        return proj_orig, logits_orig, proj_refined, logits_refined, maps, part_vectors
