# Pi0.5 OCBench standalone SFT protocol

The upstream OCBench reference BC implementation uses a 25-action chunk. This
experiment is not claiming to reproduce that exact upstream BC protocol.

The Pi0.5 base checkpoint used here has a 10-action output head, and the DCRL
loader validates checkpoint parameter shapes. Therefore the Pi0.5-compatible
protocol is:

- `ocbench_lite` task and official release data;
- every eligible official successful training episode (`--episodes 0`);
- deterministic release manifest and seed 42;
- Pi0.5 base checkpoint `gs://openpi-assets/checkpoints/pi05_base`;
- standard LoRA (`--finetune-mode lora --trainable-scope lora_only`), without
  zeroing LoRA-B;
- 10 predicted actions, execute 5, then replan;
- batch size 4, learning rate `5e-5`, 200 warmup steps;
- 120,000 SFT updates, evaluation every 10,000 updates with 20 episodes;
- one first-best checkpoint retained per task;
- W&B project `distill_rl/sft_checkpoint`.

The 10/5 choice is explicitly a Pi0.5 compatibility adaptation, not the
official OCBench 25-action reference setting.
