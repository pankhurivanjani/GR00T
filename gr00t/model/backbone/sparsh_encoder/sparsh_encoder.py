"""
Sparsh Encoder for tactile image processing.
This implementation provides a minimal interface to use Sparsh encoders
with support for random sample generation and custom image loading.
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import Optional, Union, List, Tuple
import random
import io
import cv2
print("sys path:", sys.path)
from gr00t.model.backbone.sparsh_encoder.data_utils.utils import load_sample
# Add sparsh to the path
sparsh_path = "/hkfs/work/workspace/scratch/vb0283-fastslowtac/GR00T/gr00t/model/backbone/sparsh"
if sparsh_path not in sys.path:
    sys.path.append(sparsh_path)
import glob
import torch.nn.functional as F
from gr00t.model.backbone.sparsh_encoder.tactile_ssl.model.vision_transformer import vit_small, vit_base, vit_large
# from gr00t.model.backbone.sparsh_encoder.tactile_ssl.algorithm.mae import MAEModule
import gr00t.model.backbone.sparsh_encoder.tactile_ssl as tactile_ssl
import sys
sys.modules['tactile_ssl'] = tactile_ssl


class SparshEncoder(nn.Module):
    """
    Sparsh Encoder wrapper for tactile image processing.
    
    This class provides a clean interface to use pretrained Sparsh encoders
    for extracting embeddings from tactile images.
    """
    
    def __init__(
        self,
        model_size: str = "base",
        img_size: Tuple[int, int] = (320, 240), #320, 240
        in_chans: int = 6,
        checkpoint_path: Optional[str] = None,
        encoder_type: str = "mae",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_background_subtraction: bool = True,
        background_frame_dir= None,
        device_ids = None,
    ):
        """
        Initialize Sparsh encoder.
        
        Args:
            model_size: Size of the vision transformer ("small", "base", "large")
            img_size: Input image size (height, width)
            in_chans: Number of input channels (6 for tactile images with temporal dimension)
            checkpoint_path: Path to pretrained checkpoint
            device: Device to load the model on
            use_background_subtraction: Whether to use background subtraction
            background_frame_idx: Index of the background frame (usually 0)
        """
        super().__init__()
        self.is_sparsh = True
        self.model_size = model_size
        self.img_size = img_size
        self.in_chans = in_chans
        self.device = device
        self.use_background_subtraction = use_background_subtraction
        self.background_frame_dir = background_frame_dir
        self.device_ids = device_ids
        self.encoder_type = encoder_type
        
        # Model dimensions based on size
        self.embed_dims = {
            "small": 384,
            "base": 768,
            "large": 1024
        }
        
        self.embed_dim = self.embed_dims[model_size]
        
        # Initialize the vision transformer encoder
        if model_size == "small":
            self.encoder = vit_small(
                img_size=img_size,
                in_chans=in_chans,
                pos_embed_fn="sinusoidal"
            )
        elif model_size == "base":
            self.encoder = vit_base(
                img_size=img_size,
                in_chans=in_chans,
                pos_embed_fn="sinusoidal"
            )
        elif model_size == "large":
            self.encoder = vit_large(
                img_size=img_size,
                in_chans=in_chans,
                pos_embed_fn="sinusoidal"
            )
        else:
            raise ValueError(f"Unsupported model size: {model_size}")
        
        # Move to device
        self.encoder = self.encoder.to(device)
        
        # Load pretrained weights if provided
        if checkpoint_path is not None:
            self.load_encoder(checkpoint_path)
        self.loader = load_sample
        self.map_sensor_to_id = {
            # "left_tactile_image": "D20049",
            # "right_tactile_image": "D20188",
            # Add more mappings as needed. Correct if necessary.
        }
        self.backgrounds = {}
        if self.background_frame_dir is not None:
            self._ensure_backgrounds() 
                
    def load_encoder(self, checkpoint_encoder: str):
        print(f"Loading encoder from {checkpoint_encoder}")
        checkpoint = torch.load(checkpoint_encoder, weights_only=False)
        if "jepa" in self.encoder_type:
            encoder_key = "target_encoder"
        elif "dino" in self.encoder_type:
            encoder_key = "teacher_encoder.backbone"
        else:
            encoder_key = "encoder"
        # get the keys in the checkpoint that contain the encoder
        target_keys = [key for key in checkpoint["model"].keys() if encoder_key in key]
        if 'backbone' in target_keys[0] and 'backbone' not in encoder_key:
            encoder_key = encoder_key + '.backbone'
        # remove the prefix from the keys
        new_keys = [key.replace(f"{encoder_key}.", "") for key in target_keys]
        # create a state_dict  with keys target_keys from the checkpoint
        new_state_dict = {
            new_key: checkpoint["model"][target_key]
            for new_key, target_key in zip(new_keys, target_keys)
        }
        # load the state_dict into the model
        self.encoder.load_state_dict(new_state_dict, strict=False)
        print(f"Loaded encoder from {checkpoint_encoder}")

    def preprocess_device(
        self,
        frames: torch.Tensor,
        sensor_id: Optional[str] = None,
    ) -> torch.Tensor:


        if frames.dim() != 4:
            raise ValueError(
                f"`frames` must be 4-D (B,C,H,W); got shape {tuple(frames.shape)}"
            )
        B, C, H, W = frames.shape
        if C % 3 != 0:
            raise ValueError("Channel dimension must be a multiple of 3 (RGB groups)")
        # self.visualize_frames(frames, title=f"Initial_frames", sensor_id=sensor_id)

        bg_tensor = self.backgrounds.get(sensor_id).to(frames.device) if self.use_background_subtraction else None
        # self.visualize_frames(bg_tensor.unsqueeze(0), title=f"BG", sensor_id=sensor_id)
        if bg_tensor is None:
            print(f"No background found for sensor {sensor_id}, proceeding without background subtraction.")
        n_frames = C // 3
        images = self.loader(frames, bg_tensor)
        # self.visualize_frames(images, title=f"Preprocessed Frames", sensor_id=sensor_id)

        return images
    


    def visualize_frames(self, frames: torch.Tensor, title: str = "Frames", sensor_id: Optional[str] = None):
        """
        Visualize a batch of frames (expects [B, C, H, W], C=3*k).
        Shows up to 4 frames (first RGB group of each).
        """
        import matplotlib.pyplot as plt
        B, C, H, W = frames.shape
        n_rgb = C // 3
        n_show = min(B, 4)
        fig, axs = plt.subplots(1, n_show, figsize=(4 * n_show, 4))
        if n_show == 1:
            axs = [axs]
        for i in range(n_show):
            # Show only the first RGB group for each sample
            img = frames[i, :3].detach().cpu()
            img = img.permute(1, 2, 0).numpy() # [H, W, C]
            # if img.shape[-1] == 3:
            #     img = img[..., [1,2,0]]
            print(f"Visualizing frame {i}: shape {img.shape}, dtype: {img.dtype}")
            img = np.clip(img, 0, 1)
            axs[i].imshow(img)
            axs[i].axis("off")
            axs[i].set_title(f"{title} [{sensor_id}] #{i}")
        plt.tight_layout()
        # Save the figure instead of showing it
        save_dir = "/hkfs/work/workspace/scratch/vb0283-fastslowtac/GR00T/logs/visuals"
        os.makedirs(save_dir, exist_ok=True)
        fname = f"{title.replace(' ', '_')}_{sensor_id or 'unknown'}.png"
        save_path = os.path.join(save_dir, fname)
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved visualization to {save_path}")
        


    @torch.no_grad()
    def forward(self, frames_by_sensor, preprocess: bool = True) -> dict:
        # print(f"[SparshEncoder] Forward pass with {len(frames_by_sensor)} sensors: {list(frames_by_sensor.keys())}")
        preprocessed_batches = []
        sizes = []             # per-sensor batch sizes to split embeddings later
        sensor_order = []      # preserve order for splitting
        # Preprocess per sensor (CPU→GPU only once insidepreprocess)

        for sensor_id, frames in frames_by_sensor.items():
            if sensor_id in self.map_sensor_to_id:
                sensor_id = self.map_sensor_to_id[sensor_id]
            if not torch.is_tensor(frames):
                raise TypeError(f"Frames for '{sensor_id}' must be a torch.Tensor.")
            print("shape of frames and dimension:", frames.shape, frames.dim(), flush=True)
            if frames.dim() != 4:
                frames = frames.view(-1, self.in_chans, *self.img_size)  # [B, C, H, W]
            if frames.dim() != 4 or frames.shape[1] % 3 != 0:
                raise ValueError(
                    f"Frames for '{sensor_id}' must be shape [B, 3*k, H, W]; got {tuple(frames.shape)}"
                )
            # Reuse your in-memory preprocessing path
            if preprocess:
                processed = self.preprocess_device(frames.to(self.device), sensor_id=sensor_id)  # [B, C_out, H_out, W_out] on self.device
            else:
                processed = frames.to(self.device)
            preprocessed_batches.append(processed)
            sizes.append(processed.shape[0])
            sensor_order.append(sensor_id)



        # Concatenate all sensors → single forward is much more efficient
        x = torch.cat(preprocessed_batches, dim=0).to(self.device)  # [sum_B, C_out, H_out, W_out] on device
        self.encoder.eval()
        # Convert x to uint8 image for visualization or debugging (optional)
        # x: [sum_B, C, H, W], float32 in [0,1] or [0,255]
        features = self.encoder.forward_features(x)                    # model-specific dict
        features=features["x_norm_patchtokens"]                  # [sum_B, N_patches, D]
        global_features = features.mean(dim=1)  # [sum_B, D] - global average pooling
        # Split back into per-sensor chunks
        out = {}
        start = 0
        for sensor_id, bsz in zip(sensor_order, sizes):
            out[sensor_id] = global_features[start : start + bsz]
            start += bsz
        return out
    



    def _load_background_image(self, path: str) -> torch.Tensor:
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Could not load background image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # [3,H,W]

    def _ensure_backgrounds(self, load_only: Optional[List[str]] = None):
        """
        Load backgrounds into self.backgrounds.
        - If `load_only` is a list of IDs, only those are loaded.
        - Otherwise, load every *.png/*.jpg/*.jpeg in background_frame_dir.
        """
        if self.background_frame_dir is None:
            raise ValueError("background_frame_dir is not set.")

        wanted = set(load_only) if load_only is not None else None
        patterns = ["*.png", "*.jpg", "*.jpeg"]
        files = []
        for p in patterns:
            files.extend(glob.glob(os.path.join(self.background_frame_dir, p)))

        if not files:
            raise FileNotFoundError(f"No background images found in {self.background_frame_dir}")

        for fp in files:
            stem = os.path.splitext(os.path.basename(fp))[0]
            if wanted is not None and stem not in wanted:
                continue
            if stem not in self.backgrounds:
                self.backgrounds[stem] = self._load_background_image(fp)


    def _representative_rgb(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: [B, 3*k, H, W] -> representative [3, H, W] by mean over batch & time groups.
        """
        if frames.dim() != 4 or frames.shape[1] % 3 != 0:
            raise ValueError(f"`frames` must be [B, 3*k, H, W]; got {tuple(frames.shape)}")
        B, C, H, W = frames.shape
        k = C // 3
        x = frames.view(B, k, 3, H, W).mean(dim=(0, 1))  # [3,H,W]
        return x.clamp(0, 1)

    @torch.no_grad()
    def match_sensors(self, frames_by_name: dict[str, torch.Tensor]) -> dict:
        """
        Match an arbitrary set of tactile inputs to background sensor IDs.
        No unique assignment: each input independently maps to its nearest background.

        Args:
            frames_by_name: {name: frames}, where frames is [B, 3*k, H, W].

        Returns:
            {
            "assignments": { name: sensor_id, ... },
            "distances":   { name: float_mse, ... },
            "ordered_names": [name1, name2, ...],
            "ordered_ids":   [matched_id1, matched_id2, ...],
            }
        """
        # Ensure backgrounds are available (respecting any preset device_ids)
        self._ensure_backgrounds(load_only=self.device_ids)

        if len(self.backgrounds) < 1:
            raise RuntimeError("No backgrounds loaded to perform matching.")
        if len(self.backgrounds) == 1:
            print("⚠️ Only one background found; all inputs will map to the same ID.")

        # Prepare background stack
        bg_ids = list(self.backgrounds.keys())
        bg_tensors = [self.backgrounds[i].to(self.device).float() for i in bg_ids]  # [3,Hb,Wb] in [0,1]

        # Build representative RGB for each input
        names = list(frames_by_name.keys())
        reps: dict[str, torch.Tensor] = {}
        for name in names:
            frames = frames_by_name[name].to(self.device)  # [B, 3*k, H, W]
            if frames.dim() != 4:
                frames = frames.view(-1, frames.shape[-3], *self.img_size)
            if not torch.is_tensor(frames) or frames.dim() != 4 or frames.shape[1] % 3 != 0:
                raise ValueError(f"Input '{name}' must be [B, 3*k, H, W]; got {tuple(frames.shape)}")
            reps[name] = self._representative_rgb(frames).to(self.device)  # [3,H,W], clamped to [0,1]

        # Independent nearest-neighbor assignment (resizes rep to each bg size)
        assignments = {}
        distances = {}
        for name in names:
            rep = reps[name].unsqueeze(0)  # [1,3,H,W]
            best_j = 0
            best_d = None
            for j, bg in enumerate(bg_tensors):
                Hb, Wb = bg.shape[-2], bg.shape[-1]
                rep_resized = F.interpolate(rep, size=(Hb, Wb), mode="bilinear", align_corners=False)[0]
                d = torch.mean((rep_resized - bg) ** 2).item()
                if best_d is None or d < best_d:
                    best_d = d
                    best_j = j
            assignments[name] = bg_ids[best_j]
            distances[name] = float(best_d)

        # Update internal mappings so forward() can accept semantic keys
        self.device_ids = list(dict.fromkeys(assignments.values()))  # preserve order, de-dup
        for name, sid in assignments.items():
            self.map_sensor_to_id[name] = sid

        # Build result (+ legacy convenience keys)
        result = {
            "assignments": assignments,
            "distances": distances,
            "ordered_names": names,
            "ordered_ids": [assignments[n] for n in names],
        }
        # Log summary
        print("[match_sensors] " + " | ".join(
            f"{n} -> {assignments[n]} (dist {distances[n]:.6f})" for n in names
        ))

        return result





if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- Config matching your model ----
    model_size = "small"          # "small" | "base" | "large"
    img_size   = (320, 240)       # (H, W)
    in_chans   = 6                # 2 RGB frames → 6 channels
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Instantiate encoder (no backgrounds for this quick test) ----
    encoder = SparshEncoder(
        model_size=model_size,
        img_size=img_size,
        in_chans=in_chans,
        checkpoint_path="/hkfs/work/workspace/scratch/vb0283-fastslowtac/GR00T/encoder_ckpts/sparsh-mae-base/mae_vitbase.ckpt",                 # or path to your ckpt
        device=device,
        use_background_subtraction=True,     # keep False unless backgrounds are set up
        background_frame_dir="/hkfs/work/workspace/scratch/vb0283-fastslowtac/GR00T/gr00t/model/backbone/sparsh_encoder/tactile_bg",
        #device_ids=["D20049", "D20188"]  # specify your sensor IDs if needed},
        device_ids=["left_tactile", "right_tactile"]  # specify your sensor IDs if needed},

    )

    # (Optional) bypass external loader for the smoke test
    # Remove this once your real `load_sample` is available.
    # encoder.loader = lambda frames, bg: frames.to(encoder.device)

    # ---- Craft dummy inputs for two sensors ----
    H, W = img_size
    batch_left  = 10
    batch_right = 10

    # frames_by_sensor = {
    #     "D20049":  torch.rand(batch_left,  in_chans, H, W),
    #     "D20188": torch.ones(batch_right, in_chans, H, W)/2,
    # }
    frames_by_sensor = {
        "left_tactile":  torch.rand(batch_left,  in_chans, H, W),
        "right_tactile": torch.ones(batch_right, in_chans, H, W)/2,
    }
    # ---- Run forward ----
    with torch.no_grad():
        outputs = encoder(frames_by_sensor)

    # ---- Verify shapes ----
    expected_dim = {"small": 384, "base": 768, "large": 1024}[model_size]
    
    #ls = outputs["D20049"]
    #rs = outputs["D20188"]
    ls = outputs["left_tactile"]
    rs = outputs["right_tactile"]

    assert ls.shape == (batch_left, expected_dim),  f"Left shape {ls.shape} != {(batch_left, expected_dim)}"
    assert rs.shape == (batch_right, expected_dim), f"Right shape {rs.shape} != {(batch_right, expected_dim)}"
    print(f"Left sensor output shape: {ls.shape}")
    print(f"Right sensor output shape: {rs.shape}")
    print("✅ Forward pass OK.")
    print({k: v.shape for k, v in outputs.items()})

    # ---- Quick timing (optional) ----
    import time
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    _ = encoder(frames_by_sensor)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    print(f"Inference time: {(time.time() - t0)*1000:.2f} ms (total for both sensors)")

