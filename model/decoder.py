import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout = 0.0):
        super().__init__()
        assert dim % heads == 0

        self.heads = heads
        self.heads_dim = dim // heads

        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = dropout

    def forward(self, queries, context):
        B, Q, D = queries.shape
        L = context.shape[1]

        q = self.q_proj(queries).reshape(B, Q, self.heads, self.heads_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(context).reshape(B, L, 2, self.heads, self.heads_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, Q, D))

class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.mlp_norm = nn.LayerNorm(dim)   
        self.cross_attention = CrossAttention(dim, heads, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp)),
            nn.GELU(),
            nn.Linear(int(dim * mlp), dim),
            nn.Dropout(dropout)
        )

    def forward(self, queries, context):
        queries = queries + self.cross_attention(self.query_norm(queries), self.context_norm(context))
        return queries + self.mlp(self.mlp_norm(queries))

class QueryDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D = cfg.dim
        self.layers = nn.ModuleList([
            DecoderBlock(D, cfg.num_heads, cfg.mlp_ratio, cfg.dropout)
            for i in range(cfg.dec_depth)
        ])

        self.norm = nn.LayerNorm(D)

        self.coordinates_head = nn.Linear(D, 3)
        self.displacement_head = nn.Linear(D, 3)
        self.visibility_head = nn.Linear(D, 1)
        self.confidence_head = nn.Linear(D, 1)

    def forward(self, queries, tokens):
        token = tokens.flatten(1, 2)

        for layer in self.layers:
            queries = layer(queries, token)

        queries = self.norm(queries)
        coordinates = self.coordinates_head(queries)
        confidence = 1.0 + F.softplus(self.confidence_head(queries).squeeze(-1))
        visibility = self.visibility_head(queries).squeeze(-1)
        displacement = self.displacement_head(queries)

        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "visibility": visibility,
            "displacement": displacement
        }
        
if __name__ == "__main__":
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        dim = 256,
        num_heads = 8, 
        dec_depth = 4,
        mlp_ratio = 4.0,
        dropout = 0.0, 
    )

    B = 2
    N = 4
    P = 196
    Q = 256
    D = 256

    scene_tokens = torch.rand(B, N, P, D)
    query_tokens = torch.rand(B, Q, D)
    decoder = QueryDecoder(cfg)
    out = decoder(query_tokens, scene_tokens)

    assert out["coordinates"].shape == (B, Q, 3)
    assert out["confidence"].shape == (B, Q)
    assert out["visibility"].shape == (B, Q)
    assert out["displacement"].shape == (B, Q, 3)

    for k, v in out.items():
        assert torch.isfinite(v).all()
        print(k, v.shape)

    loss = sum([v.sum() for v in out.values()])

    loss.backward()

    assert all([p.grad is not None for p in decoder.parameters()])

    decoder.eval()

    with torch.no_grad():
        out_all = decoder(query_tokens, scene_tokens)["coordinates"]
        single = decoder(query_tokens[:, :1], scene_tokens)["coordinates"]
        torch.testing.assert_close(out_all[:, :1], single, rtol=1e-4, atol=1e-5)
        print("backward pass, query, and decoder test passed")

