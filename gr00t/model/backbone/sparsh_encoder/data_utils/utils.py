import torch

def compute_diff(img1, img2, offset=0.0):
    img1 = img1.to(torch.float32)
    img2 = img2.to(torch.float32)
    diff = img1 - img2
    diff = diff + offset
    diff = torch.clamp(diff, 0.0, 1.0)
    # diff = (diff * 255.0).to(torch.uint8)
    return diff



def load_sample(img, img_bg=None):
    # print(f"Loading sample with shape {img.shape}, dtype: {img.dtype}, device: {img.device}")
    # print(f"Image background: {img_bg is not None}, dtype: {img.dtype}")
    B, C, H, W = img.shape
    if img_bg is not None:
        img_bg = img_bg.repeat(1, C // 3, 1, 1)
        img = compute_diff(img, img_bg, offset=0.5)
    
    h, w = H, W
    r = 4/3 # default aspect ratio
    if h/w != r:
        print(f"Resizing image from {h}x{w} to maintain aspect ratio {r}")
        h2, w2 = int(h/r), w
        top = int((h-h2)/2)
        bottom = int((h+h2)/2)
        left = int((w-w2)/2)
        right = int((w+w2)/2)
        img = img[:, :, top:bottom, left:right]
    return img

