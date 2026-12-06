import torch
import torch.nn as nn
import math

# RF-aware transforms model phase, polarity, burst loss, and noise.
class Data_augment(nn.Module):
    def __init__(
        self,
        rotate=False,
        flip=False,
        mask=False,
        awgn=False,
        snr_star=10,
        masklen=800
    ):
        super(Data_augment, self).__init__()

        self.rotate = rotate
        self.rotate_angle = [0, 90, 180, 270]

        self.flip = flip

        self.mask = mask
        self.masklen = masklen

        self.awgn = awgn
        self.noise_snr = [snr_star, snr_star+10]

    def rotation_2d(self, x, ang):
        x_aug = torch.zeros_like(x)
        if ang == 0:
            x_aug = x
        elif ang == 90:
            x_aug[0, :] = -x[1, :]
            x_aug[1, :] = x[0, :]
        elif ang == 180:
            x_aug = -x
        elif ang == 270:
            x_aug[0, :] = x[1, :]
            x_aug[1, :] = -x[0, :]
        else:
            print("Wrong input for rotation!")
        return x_aug

    def Rotate(self, x):
        ang = self.rotate_angle[torch.randint(len(self.rotate_angle), (1,)).item()]
        x_rotate = self.rotation_2d(x, ang)
        return x_rotate

    def Flip(self, x):
        mul = [-1, 1]
        I_mul = mul[torch.randint(len(mul), (1,)).item()]
        Q_mul = mul[torch.randint(len(mul), (1,)).item()]
        x_aug = x.clone()
        x_aug[0, :] = I_mul * x[0, :]
        x_aug[1, :] = Q_mul * x[1, :]
        return x_aug

    def Mask(self, x, mask_len1=800, fade_len=50):
        seq_len = x.shape[1]
        mask_len = seq_len // 6
        if seq_len > mask_len:
            start = torch.randint(0, seq_len - mask_len, (1,)).item()
            end = start + mask_len
            x_aug = x.clone()

            fade_len = min(fade_len, mask_len // 2)
            
            # Cosine edges soften masked-segment boundaries.
            window = torch.zeros(mask_len, device=x.device, dtype=x.dtype)

            if fade_len > 0:
                t = torch.linspace(0, math.pi, fade_len, device=x.device, dtype=x.dtype)
                
                fade_down = 0.5 * (1.0 + torch.cos(t))
                fade_up = 0.5 * (1.0 - torch.cos(t))

                window[:fade_len] = fade_down
                window[-fade_len:] = fade_up

            x_aug[:, start:end] = x_aug[:, start:end] * window
            
            return x_aug
            
        return x

    def Awgn(self, x, snr_range):
        snr_val = torch.randint(snr_range[0], snr_range[1], (1,)).item()
        snr = 10 ** (snr_val / 10.0)
        x_awgn = torch.zeros_like(x)
        
        for i in range(x.shape[0]):
            signal = x[i, :]
            xpower = torch.sum(signal**2) / len(signal)
            npower = xpower / snr
            noise = torch.randn(len(signal)) * torch.sqrt(npower)
            x_awgn[i, :] = signal + noise
            
        return x_awgn

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)

        if self.rotate:
            x = self.Rotate(x)
        if self.flip:
            x = self.Flip(x)
        if self.mask:
            x = self.Mask(x, self.masklen)
        if self.awgn:
            x = self.Awgn(x, self.noise_snr)
            
        return x

class SignalTestTransform(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)
        return x


def get_transform(transform_type='signal', snr=10, mask=800):
    if transform_type == 'signal':
        
        train_transform = Data_augment(
            rotate=True,
            flip=True,
            mask=True,
            awgn=True,
            snr_star=snr,
            masklen=mask,
        )

        test_transform = SignalTestTransform()

    else:
        raise NotImplementedError

    return (train_transform, test_transform)
