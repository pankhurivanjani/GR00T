## Usage
Minimal example:

```python
import torch
from fast_mail.agents.encoders.sparsh_encoder.sparsh_encoder import SparshEncoder

encoder = SparshEncoder(
    model_size="small",                 # "small" | "base" | "large"
    img_size=(320, 240),                 # (H, W)
    in_chans=6,                          # 2 RGB frames → 6 channels
    checkpoint_path="/path/to/mae_vitsmall.ckpt",
    device="cuda",
    use_background_subtraction=True,
    background_frame_dir="/path/to/tactile_bg",
    device_ids=["D20049", "D20188"],   # sensor IDs present in your inputs
)

frames_by_sensor = {
    "D20049": torch.rand(8, 6, 320, 240),   # [B, 3*k, H, W]
    "D20188": torch.rand(8, 6, 320, 240),
}

with torch.no_grad():
    outputs = encoder(frames_by_sensor)

# outputs: { sensor_id: Tensor[B, D] }, D depends on model_size
print({k: v.shape for k, v in outputs.items()})
```

Notes:
- The encoder concatenates all sensors, runs a single forward pass, then splits outputs per sensor.
- Embedding dims: small=384, base=768, large=1024.

## Running the test
The module contains a `__main__` block that runs a quick sanity check with dummy data. Adjust paths in the file if needed.

```
python fast_mail/agents/encoders/sparsh_encoder/sparsh_encoder.py
```

## Background subtraction
- Enable by setting `use_background_subtraction=True` and providing `background_frame_dir` and `device_ids`.
- Each sensor ID must have a `{device_id}.png` in the directory.
- If a background is missing, the encoder logs a message and continues without subtraction for that sensor.

## Debug visualization
- `visualize_frames(frames, title, sensor_id)` saves sample images (first RGB group) to:
  `fast_mail/agents/encoders/sparsh_encoder/visuals/`
- Useful for verifying pre/post-processing.

