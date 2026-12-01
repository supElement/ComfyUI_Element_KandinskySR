# Third-party notices

`modules/transformer.py` reimplements the Kandinsky ImageSR 2.0 baked transformer from
[kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) (MIT, Copyright (c) 2026 kandinskylab)
and the Kandinsky 5 transformer layers from [Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0, Copyright 2025 The Kandinsky Team and The HuggingFace Team).
The tiling in `modules/sr.py` follows the upstream pipeline.

The model weights are downloaded from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT).
`modules/transformer_config.json` is the transformer configuration from that checkpoint.
The bundled VAE comes from `black-forest-labs/FLUX.1-schnell` (Apache-2.0). Neither is redistributed in this repository.

`kandinsky6_vsr/` is the ComfyUI implementation of Kandinsky 6.0 Video SR 2.0 from
[kandinskylab/kandinsky-6-sr](https://github.com/kandinskylab/kandinsky-6-sr) (MIT, Copyright (c) 2026 kandinskylab; the
vendored runtime is Apache-2.0). It is included with adaptations for this extension's nodes and automatic model download.
The full license texts are in `kandinsky6_vsr/LICENSE-MIT` and `kandinsky6_vsr/LICENSE-APACHE`. The video weights are
downloaded from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (MIT).
