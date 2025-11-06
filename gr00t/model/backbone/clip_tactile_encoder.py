import torch
from PIL import Image
from torch import nn
from transformers import CLIPVisionModel, CLIPVisionConfig, AutoImageProcessor
from torchvision import transforms
import cv2, glob, os
from pathlib import Path
from typing import List
from tqdm import tqdm                   
import hydra
from hydra.utils import to_absolute_path
#from dummy_model import DummyModel
import numpy as np

class CLIPTactileEncoder(nn.Module):
    def __init__(self,
                 model_name: str = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K",
                 weights_path: str | None = None,
                 latent_dim: int = 768,
                 use_mlp: bool = True,
                 device: str = 'cuda') -> None:
        super().__init__()
        
        self.device = torch.device(device if
                                    torch.cuda.is_available() else "cpu")
        self.latent_dim = latent_dim
        self.use_mlp = use_mlp
        
        print(f"Using device: {self.device}")
        
        # Initialize CLIP vision model
        if weights_path:
            self.model = CLIPVisionModel.from_pretrained(model_name)
            self._load_weights(weights_path)
            print(f"Loaded weights from: {weights_path}")
        else:
            print("Using randomly initialized CLIP weights")
            cfg = CLIPVisionConfig.from_pretrained(model_name)
            self.model = CLIPVisionModel(cfg)
        
        self.model.to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        
        # Optional MLP layer for dimension reduction/projection
        if self.use_mlp and latent_dim != 768:  # 768 is CLIP's default output dim
            clip_output_dim = self.model.config.hidden_size
            self.fc_layers = nn.Sequential(
                nn.Linear(clip_output_dim, latent_dim)
            ).to(self.device)

    @torch.no_grad()

    @torch.no_grad()
    def forward(self, frames_uint8: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Process tactile images and return embeddings.
        
        Args:
            frames_uint8: (B, L, 3, H, W) or (B, 3, H, W) tensor 
                         - Despite the name, this might be float due to normalization in the pipeline
        """
        # Convert to float32 to avoid BFloat16 issues
        if frames_uint8.dtype == torch.bfloat16:
            frames_uint8 = frames_uint8.float()
            
        batch_size = frames_uint8.shape[0]
        time_series = len(frames_uint8.shape) == 5
        
        if time_series:
            b, l, c, h, w = frames_uint8.shape
            t_steps = l
            frames = frames_uint8.view(b * l, c, h, w).permute(0, 2, 3, 1)  # (B*L, H, W, C)
        else:
            b, c, h, w = frames_uint8.shape
            t_steps = 1
            frames = frames_uint8.permute(0, 2, 3, 1)  # (B, H, W, C)
        
        # Handle different input data ranges
        frames = frames.float()
        
        if frames.dtype == torch.uint8:
            # Data is already uint8 [0, 255] - convert to float [0, 1] for CLIP
            frames = frames.float() / 255.0
        else:
            # Data is float - determine the range and normalize
            min_val = frames.min().item()
            max_val = frames.max().item()
            
            if min_val >= -2.0 and max_val <= 2.0:
                # Likely normalized with ImageNet stats, denormalize first
                # ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3).to(frames.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3).to(frames.device)
                
                # Denormalize
                frames = frames * std + mean
                # Clamp to [0, 1]
                frames = torch.clamp(frames, 0, 1)
            elif min_val >= -1.1 and max_val <= 1.1:
                # Data in [-1, 1] range, convert to [0, 1]
                frames = (frames + 1.0) / 2.0
                frames = torch.clamp(frames, 0, 1)
            elif min_val >= 0 and max_val <= 1:
                # Data already in [0, 1], good to go
                frames = torch.clamp(frames, 0, 1)
            else:
                # Unknown range, normalize to [0, 1]
                print(f"Warning: Unexpected tactile range [{min_val:.6f}, {max_val:.6f}], normalizing...")
                frames = (frames - min_val) / (max_val - min_val)
        
        # Convert to PIL format (0-255 uint8) for CLIP processor
        frames_pil = (frames * 255.0).clamp(0, 255).byte()
        
        # Convert to CPU numpy for processor
        frames_np = frames_pil.cpu().numpy()
        
        # CLIP preprocessing
        pixel_values = self.processor(
            images=list(frames_np),
            return_tensors="pt"
        ).pixel_values.to(self.device)
        
        pixel_values = pixel_values.float()
        
        # Get CLIP embeddings
        outputs = self.model(pixel_values=pixel_values, output_hidden_states=True)
        embeddings = outputs.hidden_states[-1][:, 0]
        
        if self.use_mlp and hasattr(self, 'fc_layers'):
            embeddings = self.fc_layers(embeddings)
        
        if time_series:
            embeddings = embeddings.view(batch_size, t_steps, self.latent_dim)
        
        return embeddings.float()

    # def forward(self, frames_uint8: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    #     """
    #     Process tactile images and return embeddings.
        
    #     Args:
    #         frames_uint8: (B, L, 3, H, W) or (B, 3, H, W) uint8 tensor (0-255 raw DIGIT frames)
            
    #     Returns:
    #         embeddings: (B, L, latent_dim) or (B, latent_dim) tensor
    #     """
    #     # Convert to float32 to avoid BFloat16 issues
    #     if frames_uint8.dtype == torch.bfloat16:
    #         frames_uint8 = frames_uint8.float()
    #     batch_size = frames_uint8.shape[0]
    #     time_series = len(frames_uint8.shape) == 5
        
    #     if time_series:
    #         # Handle time series data: (B, L, 3, H, W)
    #         b, l, c, h, w = frames_uint8.shape
    #         t_steps = l
    #         # Reshape to process all frames at once
    #         frames = frames_uint8.view(b * l, c, h, w).permute(0, 2, 3, 1)  # (B*L, H, W, C)
    #     else:
        #     # Handle single frame data: (B, 3, H, W)
        #     b, c, h, w = frames_uint8.shape
        #     t_steps = 1
        #     frames = frames_uint8.permute(0, 2, 3, 1)  # (B, H, W, C)
        
        # # Ensure float32 for processing
        # frames = frames.float()
        # # Convert to CPU numpy for processor (fastest method)
        # frames = frames.cpu().numpy()
        
        # # CLIP preprocessing: normalization, resize, center-crop
        # pixel_values = self.processor(
        #     images=list(frames),
        #     return_tensors="pt"
        # ).pixel_values.to(self.device)
        
        # # Ensure CLIP model processes in float32
        # pixel_values = pixel_values.float()
        # # another fix pankhuri
        # # Use autocast to handle mixed precision properly
        # # with torch.autocast(device_type='cuda', enabled=False):  # Disable autocast for CLIP
        # #     # Get CLIP embeddings
        # #     outputs = self.model(pixel_values=pixel_values.float(), output_hidden_states=True)
        # #     embeddings = outputs.hidden_states[-1][:, 0]
            
        # #     # Apply MLP if specified
        # #     if self.use_mlp and hasattr(self, 'fc_layers'):
        # #         embeddings = self.fc_layers(embeddings)
        # # Get CLIP embeddings
        # outputs = self.model(pixel_values=pixel_values, output_hidden_states=True)
        # embeddings = outputs.hidden_states[-1][:, 0]  # Take CLS token embeddings
        
        # # Apply MLP if specified
        # if self.use_mlp and hasattr(self, 'fc_layers'):
        #     embeddings = self.fc_layers(embeddings)
        
        # # Reshape back to original batch structure
        # if time_series:
        #     embeddings = embeddings.view(batch_size, t_steps, self.latent_dim)
        
        # return embeddings.float()

    def _load_weights(self, path: str) -> None:
        """Load pretrained weights from checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        
        # Handle Lightning checkpoints
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        
        # Clean up key names
        ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
        
        # Skip VPT-related keys if they exist
        ckpt = {k: v for k, v in ckpt.items() if "VPT" not in k}
        
        # Load weights
        missing, unexpected = self.model.load_state_dict(ckpt, strict=False)
        print(f"Loaded {len(ckpt)-len(unexpected)}/{len(ckpt)} tensors "
              f"(ignored {len(unexpected)} unmatched, {len(missing)} missing)")

# Example usage:
if __name__ == "__main__":
    # Initialize encoder
    encoder = CLIPTactileEncoder(
        model_name="laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K",
        weights_path=None,  # or path to your weights
        latent_dim=128,     # match your ResNet encoder
        use_mlp=True
    )
    
    # Example with single frames: (B, 3, H, W)
    single_frames = torch.randint(0, 255, (4, 3, 224, 224), dtype=torch.uint8)
    embeddings_single = encoder(single_frames)
    print(f"Single frames output shape: {embeddings_single.shape}")  # (4, 128)
    
    # Example with time series: (B, L, 3, H, W)
    time_series_frames = torch.randint(0, 255, (2, 10, 3, 224, 224), dtype=torch.uint8)
    embeddings_series = encoder(time_series_frames)
    print(f"Time series output shape: {embeddings_series.shape}")  # (2, 10, 128)















