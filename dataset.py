import json
import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


def boxes_to_patch_targets(boxes, grid_size=16):
    """
    Converts normalized [x1, y1, x2, y2] boxes into:
      - mask_target: (256,) float tensor (1 if patch center falls in a box, else 0)
      - box_target:  (256, 4) float tensor of normalized (cx, cy, w, h)
    """
    mask_target = torch.zeros(grid_size * grid_size, dtype=torch.float32)
    box_target = torch.zeros((grid_size * grid_size, 4), dtype=torch.float32)

    for box in boxes:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = max(x2 - x1, 1e-4)
        h = max(y2 - y1, 1e-4)

        for r in range(grid_size):
            for c in range(grid_size):
                px = (c + 0.5) / grid_size
                py = (r + 0.5) / grid_size
                if x1 <= px <= x2 and y1 <= py <= y2:
                    idx = r * grid_size + c
                    mask_target[idx] = 1.0
                    box_target[idx] = torch.tensor([cx, cy, w, h], dtype=torch.float32)

    return mask_target, box_target


class ReferringSegDataset(Dataset):
    """
    Expected annotations.json format:
    [
      {
        "image": "cat_photo.jpg",
        "phrase": "the cat on the left",
        "boxes": [[0.08, 0.22, 0.45, 0.85]]
      }
    ]
    """

    def __init__(
        self,
        json_path: str,
        img_dir: str,
        tokenizer,
        img_size: int = 224,
        grid_size: int = 16,
        max_len: int = 32,
        neg_prob: float = 0.2,
    ):
        with open(json_path, "r") as f:
            self.samples = json.load(f)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.grid_size = grid_size
        self.max_len = max_len
        self.neg_prob = neg_prob
        self.all_phrases = [s["phrase"] for s in self.samples]

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path = os.path.join(self.img_dir, item["image"])
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)

        # Positive pair for contrastive retrieval loss
        pos_enc = self.tokenizer(
            item["phrase"],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        # Sample a negative phrase with probability neg_prob for segmentation rejection
        is_neg = random.random() < self.neg_prob and len(self.all_phrases) > 1
        if is_neg:
            seg_phrase = random.choice(self.all_phrases)
            while seg_phrase == item["phrase"]:
                seg_phrase = random.choice(self.all_phrases)
            boxes = []
        else:
            seg_phrase = item["phrase"]
            boxes = item["boxes"]

        seg_enc = self.tokenizer(
            f"[SEGMENT] {seg_phrase}",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        mask_target, box_target = boxes_to_patch_targets(boxes, self.grid_size)

        return {
            "pixel_values": pixel_values,
            "pos_input_ids": pos_enc["input_ids"].squeeze(0),
            "pos_attention_mask": pos_enc["attention_mask"].squeeze(0),
            "seg_input_ids": seg_enc["input_ids"].squeeze(0),
            "seg_attention_mask": seg_enc["attention_mask"].squeeze(0),
            "mask_target": mask_target,
            "box_target": box_target,
        }
