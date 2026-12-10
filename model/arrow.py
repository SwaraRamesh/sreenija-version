import torch 
import torch.nn as nn
from model.encoder import Encoder
from model.query_encoder import QueryEncoder
from model.decoder import QueryDecoder

class ArrowModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.encoder = Encoder(cfg)
        self.query_encoder = QueryEncoder(cfg)
        self.decoder = QueryDecoder(cfg)

    def forward(self, batch):
        scene_tokens, observation_ids = self.encoder(
            batch["images"],
            batch["cam_poses"],
            batch["intrinsics"],
            batch["timestamps"]
        )

        query_tokens = self.query_encoder(
            batch["images"],
            observation_ids,
            batch["query_uv"],
            batch["query_src_idx"],
            batch["query_tgt_idx"],
            batch["query_ref_idx"]
        )

        predictions = self.decoder(
            query_tokens,
            scene_tokens
        )

        return predictions

