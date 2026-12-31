import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class OmniPhraseModel(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,          # 224 / 14 = 16 -> 16x16 = 256 patches
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        embed_dim: int = 256,
        text_encoder_name: str = "microsoft/deberta-v3-small",
    ):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2  # 256
        self.embed_dim = embed_dim

        # Image patch embedding: (B, 3, 224, 224) -> (B, 256, d_model)
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.patch_pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, d_model) * 0.02
        )

        # Text token embeddings (reusing pretrained subword embeddings)
        text_backbone = AutoModel.from_pretrained(text_encoder_name)
        text_dim = text_backbone.config.hidden_size
        self.word_embeddings = text_backbone.get_input_embeddings().float()
        self.text_proj = (
            nn.Linear(text_dim, d_model) if text_dim != d_model else nn.Identity()
        )

        # Modality embeddings (0 = image patch, 1 = text token)
        self.modality_embed = nn.Embedding(2, d_model)

        # Shared Early-Fusion Bidirectional Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Head 1: Shared Retrieval Embedding Projection (for Image Search)
        self.embed_head = nn.Linear(d_model, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # ln(1/0.07)

        # Head 2: Patch Segmentation Head (yes/no per patch)
        self.patch_cls_head = nn.Linear(d_model, 1)

        # Head 3: Instance Bounding Box Head (normalized cx, cy, w, h per patch)
        self.box_reg_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
            nn.Sigmoid(),
        )

    def _embed_image_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B = pixel_values.size(0)
        img_tokens = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        img_tokens = img_tokens + self.patch_pos_embed
        img_mod = torch.zeros(
            (B, self.num_patches), dtype=torch.long, device=pixel_values.device
        )
        return img_tokens + self.modality_embed(img_mod)

    def _embed_text_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        txt_tokens = self.text_proj(self.word_embeddings(input_ids))
        txt_mod = torch.ones((B, L), dtype=torch.long, device=input_ids.device)
        return txt_tokens + self.modality_embed(txt_mod)

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encodes an image alone into a normalized embedding vector (B, embed_dim)."""
        img_tokens = self._embed_image_tokens(pixel_values)
        out = self.norm(self.encoder(img_tokens))
        pooled = out.mean(dim=1)
        return F.normalize(self.embed_head(pooled), dim=-1)

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encodes text alone into a normalized embedding vector (B, embed_dim)."""
        txt_tokens = self._embed_text_tokens(input_ids)
        key_padding_mask = attention_mask == 0
        out = self.norm(
            self.encoder(txt_tokens, src_key_padding_mask=key_padding_mask)
        )
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(self.embed_head(pooled), dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        """
        Early-fusion forward pass for phrase grounding / segmentation.
        Returns:
          patch_logits: (B, 256)
          box_preds:    (B, 256, 4) normalized (cx, cy, w, h)
        """
        B = pixel_values.size(0)
        device = pixel_values.device

        img_tokens = self._embed_image_tokens(pixel_values)
        txt_tokens = self._embed_text_tokens(input_ids)
        seq = torch.cat([img_tokens, txt_tokens], dim=1)

        img_pad = torch.zeros((B, self.num_patches), dtype=torch.bool, device=device)
        txt_pad = attention_mask == 0
        key_padding_mask = torch.cat([img_pad, txt_pad], dim=1)

        out = self.norm(self.encoder(seq, src_key_padding_mask=key_padding_mask))
        patch_out = out[:, : self.num_patches, :]

        patch_logits = self.patch_cls_head(patch_out).squeeze(-1)
        box_preds = self.box_reg_head(patch_out)
        return patch_logits, box_preds
