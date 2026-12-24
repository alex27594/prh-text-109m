"""Extract the 12 frozen image layers from the pinned WIT split."""
import io
import sys
from pathlib import Path

import pyarrow.parquet as pq
import timm
import torch
from PIL import Image
from safetensors.torch import load_file, save_file


@torch.inference_mode()
def image_layers(data, device):
    dino = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0)
    dino.load_state_dict(load_file(data / "dino/model.safetensors"), strict=True)
    dino.eval().to(device)
    transform = timm.data.create_transform(**timm.data.resolve_data_config(dino.pretrained_cfg, model=dino))
    images = [[] for _ in dino.blocks]
    hooks = [block.register_forward_hook(lambda m, args, y, i=i: images[i].append(y[:, 0].clone()))
             for i, block in enumerate(dino.blocks)]
    texts = []
    for file in sorted((data / "wit/data").glob("train-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=8, columns=["image", "text"]):
            pixels = []
            for row in batch.to_pylist():
                texts.append(row["text"][0])
                with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                    pixels.append(transform(image.convert("RGB")))
            dino(torch.stack(pixels).to(device))
    for hook in hooks:
        hook.remove()
    del dino
    assert len(texts) == 1024 and all(isinstance(s, str) for s in texts)
    image = [torch.cat(parts) for parts in images]
    assert len(image) == 12 and all(x.shape == (1024, 768) for x in image)
    return image, texts


def extract(data, output, device):
    image, _ = image_layers(data, device)
    save_file({"blocks": torch.stack(image).cpu()}, output)


if __name__ == "__main__":
    torch.set_num_threads(4)
    extract(Path(sys.argv[1]), sys.argv[2], "cpu")
