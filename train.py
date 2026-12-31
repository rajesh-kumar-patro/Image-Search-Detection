import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import generalized_box_iou_loss, box_convert
from transformers import AutoTokenizer

from model import OmniPhraseModel
from dataset import ReferringSegDataset


def compute_seg_and_box_loss(
    patch_logits, box_preds, mask_target, box_target, box_weight=2.0
):
    bce_loss = F.binary_cross_entropy_with_logits(patch_logits, mask_target)

    pos_mask = mask_target > 0.5
    if pos_mask.any():
        pred_pos = box_preds[pos_mask]
        tgt_pos = box_target[pos_mask]
        l1_loss = F.l1_loss(pred_pos, tgt_pos)

        pred_xyxy = box_convert(pred_pos, in_fmt="cxcywh", out_fmt="xyxy")
        tgt_xyxy = box_convert(tgt_pos, in_fmt="cxcywh", out_fmt="xyxy")
        giou_loss = generalized_box_iou_loss(pred_xyxy, tgt_xyxy, reduction="mean")
        box_loss = l1_loss + giou_loss
    else:
        box_loss = torch.tensor(0.0, device=patch_logits.device)

    return bce_loss + box_weight * box_loss


def compute_retrieval_loss(img_emb, txt_emb, logit_scale):
    if img_emb.size(0) < 2:
        return torch.tensor(0.0, device=img_emb.device)
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * (img_emb @ txt_emb.T)
    labels = torch.arange(img_emb.size(0), device=img_emb.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i + loss_t)


def main():
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Training on: {device}")

    tokenizer_name = "microsoft/deberta-v3-small"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    dataset = ReferringSegDataset(
        json_path="data/annotations.json",
        img_dir="data/images",
        tokenizer=tokenizer,
        img_size=224,
        grid_size=16,
        neg_prob=0.2,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    model = OmniPhraseModel(text_encoder_name=tokenizer_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

    epochs = 20
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            pos_ids = batch["pos_input_ids"].to(device)
            pos_mask = batch["pos_attention_mask"].to(device)
            seg_ids = batch["seg_input_ids"].to(device)
            seg_mask = batch["seg_attention_mask"].to(device)
            mask_target = batch["mask_target"].to(device)
            box_target = batch["box_target"].to(device)

            optimizer.zero_grad()

            # 1. Early-fusion segmentation & box prediction
            patch_logits, box_preds = model(pixel_values, seg_ids, seg_mask)
            loss_seg = compute_seg_and_box_loss(
                patch_logits, box_preds, mask_target, box_target
            )

            # 2. Contrastive retrieval embedding alignment
            img_emb = model.encode_image(pixel_values)
            txt_emb = model.encode_text(pos_ids, pos_mask)
            loss_ret = compute_retrieval_loss(img_emb, txt_emb, model.logit_scale)

            loss = loss_seg + 0.5 * loss_ret
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "checkpoints/omni_phrase.pt")
    print("Saved checkpoint to checkpoints/omni_phrase.pt")


if __name__ == "__main__":
    main()
