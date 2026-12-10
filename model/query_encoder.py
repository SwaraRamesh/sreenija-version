import torch 
import torch.nn as nn 
import math 

def f_features(x, frequency):
    features = [x]
    for i in range(frequency):
        freq = (2.0 ** i) * math.pi
        features.append(torch.sin(freq*x))
        features.append(torch.cos(freq*x))

    return torch.cat(features, dim = -1)

class QueryEncoder(nn.Module):
    def __init__(self, configuration, frequency = 8, crop = 5):
        super().__init__()

        dim = configuration.dim
        self.frequency = frequency
        self.crop = crop

        assert crop > 0 and crop % 2 == 1
        self.uv_mlp = nn.Sequential(
            nn.Linear(2* (1+ 2*frequency), dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.rel_mlp = nn.Sequential(
            nn.Linear(3* dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.rgb_mlp = nn.Sequential(
            nn.Linear(3 * crop * crop, dim),
            nn.GELU(), 
            nn.Linear(dim, dim)
        )

    def extract(self, images, uv, src_index):
        B, N, C, H, W = images.shape
        Q = uv.shape[1]

        u = uv[..., 0].long()
        v = uv[..., 1].long()

        radius = self.crop // 2
        offset = torch.arange(
            -radius, 
            radius + 1, 
            device = images.device
        )
        dy, dx = torch.meshgrid(offset, offset, indexing = "ij")
        x = u.unsqueeze(-1) + dx.flatten()
        y = v.unsqueeze(-1) + dy.flatten()

        x = x.clamp(0, W - 1)
        y = y.clamp(0, H - 1)

        images = images.permute(0, 1, 3, 4, 2)
        batch_index = torch.arange(
            B, 
            device = images.device
        ).view(B, 1, 1)

        crop = images[
            batch_index, 
            src_index.unsqueeze(-1), 
            y, 
            x
        ]
        return crop.reshape(B, Q, -1)

    def forward(self, images, observations_ids, query_uv, query_src_index, query_target_index, query_ref_index):
        B, N, C, H, W = images.shape

        # normalize pixel coordinates 
        scale = query_uv.new_tensor([W, H])
        uv_normalized = (query_uv + 0.5) / scale

        # encode pixel coordinates
        uv_features = f_features(
            uv_normalized, 
            self.frequency
        )

        uv_embedding = self.uv_mlp(uv_features)

        # get observations for identity tokens
        batch_index = torch.arange(
            B, device = images.device,
        ).unsqueeze(1)

        src_id = observations_ids[batch_index, query_src_index]
        target_id = observations_ids[batch_index, query_target_index]
        ref_id = observations_ids[batch_index, query_ref_index]

        # concatenate identity tokens and pass through MLP
        features = torch.cat([src_id, target_id, ref_id], dim= -1)
        rel_embedding = self.rel_mlp(features)

        # encode RGB values
        rgb_features = self.extract(
            images, 
            query_uv, 
            query_src_index
        )

        rgb_embedding = self.rgb_mlp(rgb_features)

        # combine embeddings
        tokens = uv_embedding + rel_embedding + rgb_embedding

        return tokens

if __name__ == "__main__":
    from types import SimpleNamespace
    cfg = SimpleNamespace(dim=256)
    B = 2
    N = 4
    Q = 8
    D = cfg.dim 
    H = 224
    W = 224

    images = torch.rand(B, N, 3, H, W)
    observations_ids = torch.rand(B, N, D)
    query_uv = torch.rand(B, Q, 2) * torch.tensor([W, H])
    query_src_index = torch.randint(0, N, (B, Q))
    query_target_index = torch.randint(0, N, (B, Q))
    query_ref_index = torch.randint(0, N, (B, Q))

    model = QueryEncoder(cfg)
    tokens = model(
        images, 
        observations_ids, 
        query_uv, 
        query_src_index, 
        query_target_index, 
        query_ref_index
    )

    assert tokens.shape == (B, Q, D)
    assert torch.isfinite(tokens).all()

    print("QueryEncoder test passed. Query tokens:", tokens.shape)
