# Dedicated NAFNet-SCA 30-Epoch Preflight

Status: **PASS (13/13)**

- **PASS** — Saved sequence-level split and expected pair totals: {'train_sequences': 18, 'validation_sequences': 4, 'test_sequences': 11, 'pair_totals': {'train': 1725, 'validation': 378, 'test': 1111}, 'intersections': 0}
- **PASS** — NAFNet-SCA architecture and attention integration: {'width': 32, 'encoder': (1, 1, 1, 28), 'middle': 1, 'decoder': (1, 1, 1, 1), 'nafblocks': 36, 'combined_gates': 36, 'spatial_gates': 36, 'channel_gates': 36, 'order': 'SpatialAttention then ChannelAttention'}
- **PASS** — No incompatible checkpoint will be used; scratch initialization selected: {'compatible_full_sca_checkpoints': [], 'all_weight_files': [{'path': 'results\\training\\nafnet\\best_psnr.pt', 'model_name': 'NAFNet'}, {'path': 'results\\training\\nafnet\\latest.pt', 'model_name': 'NAFNet'}], 'initialization': 'scratch'}
- **PASS** — Independent fresh 30-epoch configuration: {'experiment_root': 'C:\\Users\\Lenovo\\Desktop\\Image project\\results\\training\\experiments\\nafnet_sca_scratch_30ep_20261120_run01', 'epochs': 30, 'counter_start': 1, 'steps_per_epoch': 432, 'total_steps': 12960, 'resume': {'enabled': False, 'source_checkpoint': None, 'optimizer_state': 'fresh', 'scheduler_state': 'fresh'}, 'initialization': {'mode': 'scratch', 'pretrained_checkpoint': None, 'reason': 'No full NAFNet-SCA checkpoint exists. Available .pt files are NAFNet baseline checkpoints only; they are not loaded.'}}
- **PASS** — New experiment output isolation: {'root': 'C:\\Users\\Lenovo\\Desktop\\Image project\\results\\training\\experiments\\nafnet_sca_scratch_30ep_20261120_run01', 'checkpoint_files': 0, 'prior_stage7c_directories_preserved': True}
- **PASS** — Disk capacity: 27.06 GiB free; 3 GiB reserve
- **PASS** — CUDA idle and RTX 4050 available: {'name': 'NVIDIA GeForce RTX 4050 Laptop GPU', 'utilization_percent': 0, 'memory_total_mib': 6141.0, 'memory_used_mib': 0.0, 'temperature_c': 36}
- **PASS** — Train/validation file pair inventory: {'training_pairs': 1725, 'validation_pairs': 378, 'official_test_dataset_constructed': False}
- **PASS** — Decode and transform every training/validation pair: {'training_checked': 1725, 'validation_checked': 378, 'failures': []}
- **PASS** — DataLoader completeness and batch count: {'train_batches': 432, 'train_pairs': 1725, 'expected_final_batch_size': 1, 'drop_last': False, 'validation_batches': 378, 'validation_pairs': 378}
- **PASS** — Configured AdamW and scheduler factory: {'lr': 0.001, 'weight_decay': 0.001, 'betas': (0.9, 0.9), 'fresh_prepared_scheduler_steps': 12960}
- **PASS** — Real GoPro SCA forward/backward smoke test: {'shape': [4, 3, 256, 256], 'loss': -24.520008087158203, 'peak_allocated_bytes': 4407775232, 'peak_reserved_bytes': 4699717632, 'optimizer_step': False}
- **PASS** — CUDA checkpoint resume/RNG restoration: CUDA-mapped checkpoint restored CPU/CUDA/DataLoader RNG, model, optimizer and scheduler; temp checkpoint removed
