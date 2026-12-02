# NAFNet-SCA architecture

NAFNet-SCA is a separate experiment wrapper around the unchanged original NAFNet. Each original NAFBlock output is refined in this order:

```text
NAFBlock output F1
    -> SpatialAttention: F2 = F1 * Ms(F1)
    -> SE ChannelAttention: F3 = F2 * Mc(F2)
    -> next NAFBlock (or stage output)
```

Both attention modules are reused from `src/models/spatial_attention.py` and `src/models/channel_attention.py`. The wrapper applies 36 combined gates over the encoder, middle, and decoder blocks. Original SCA inside each NAFBlock, down/up-sampling, skips, padding, and residual image reconstruction remain intact.

The model initializes from scratch. `load_backbone_state_dict` can copy matching original NAFNet backbone tensors (including NAFBlock internal SCA). The added spatial and channel attention parameters are absent from a baseline checkpoint and retain their independent initialization; this is partial backbone compatibility, not full checkpoint compatibility.

The accompanying test and report use synthetic tensors only. Their visualizations are architecture/internal-feature illustrations, not restored GoPro images or quality evidence. No training or PSNR/SSIM evaluation is part of this stage.
