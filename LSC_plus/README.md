# LSC+

LSC+ is the enhanced semantic judge from the paper. Run it from the repository
root with:

```bash
python -m LSC_plus.train --language Python --output-dir outputs/python/lsc_plus --dtype bfloat16 --resume
```

The entry point fixes the paper configuration: Qwen2.5-0.5B-Instruct,
1,024-token head-tail input, rank-8 LoRA, three epochs, and all attention and
feed-forward projections. Additional command-line options are inherited from
`LSC.membership_lora`.
