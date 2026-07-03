import math
import torch
import torch.nn as nn

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention from the original Transformer paper.
    Computes attention weights on query, key, and value vectors.
    """
    
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):
        """
        Forward pass.
        
        Args:
            q: Queries of shape (B, H, T, Dk)
            k: Keys of shape (B, H, S, Dk)
            v: Values of shape (B, H, S, Dk)
            mask: Optional mask tensor
            
        Returns:
            Tuple of (output, attention_weights)
        """
        d_k = q.size(-1)
        
        # Compute raw attention scores: (B, H, T, Dk) x (B, H, Dk, S) -> (B, H, T, S)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        
        # Apply mask if provided (replace 0s in mask with large negative value)
        if mask is not None:
            # Ensure mask is broadcastable to (B, H, T, S)
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, float("-inf"))
            
        # Compute softmax over key/source sequence dimension
        attn = torch.softmax(scores, dim=-1)
        
        # Apply dropout to attention weights
        if self.dropout is not None:
            attn = self.dropout(attn)
            
        # Compute weighted sum of values: (B, H, T, S) x (B, H, S, Dk) -> (B, H, T, Dk)
        output = torch.matmul(attn, v)
        
        return output, attn


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention from the original Transformer paper.
    Projects query, key, and value vectors into multiple heads, 
    applies Scaled Dot-Product Attention in parallel, and merges the results.
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Query, Key, Value, and Output
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        # Scaled dot-product attention module
        self.attn_module = ScaledDotProductAttention(dropout=dropout)
        
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split the last dimension of the input into multiple heads.
        Input shape: (B, S, D)
        Output shape: (B, H, S, Dk)
        """
        batch_size, seq_len, d_model = x.size()
        # View as (B, S, H, Dk) and transpose to (B, H, S, Dk)
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Merge the multiple heads back into a single dimension.
        Input shape: (B, H, S, Dk)
        Output shape: (B, S, D)
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        # Transpose to (B, S, H, Dk), make contiguous, and view as (B, S, D)
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):
        """
        Forward pass.
        
        Args:
            q: Queries of shape (B, T, D)
            k: Keys of shape (B, S, D)
            v: Values of shape (B, S, D)
            mask: Optional mask tensor
            
        Returns:
            Tuple of (output, attention_weights)
        """
        # 1. Linear projections
        q_proj = self.w_q(q)
        k_proj = self.w_k(k)
        v_proj = self.w_v(v)
        
        # 2. Split heads
        q_split = self.split_heads(q_proj)
        k_split = self.split_heads(k_proj)
        v_split = self.split_heads(v_proj)
        
        # 3. Apply Scaled Dot-Product Attention
        out_split, attn = self.attn_module(q_split, k_split, v_split, mask)
        
        # 4. Combine heads
        out_combined = self.combine_heads(out_split)
        
        # 5. Output projection
        output = self.w_o(out_combined)
        
        return output, attn


if __name__ == "__main__":
    # Verification script
    x = torch.randn(2, 10, 256)
    
    mha = MultiHeadAttention(
        d_model=256,
        num_heads=8
    )
    
    out, attn = mha(
        x,
        x,
        x
    )
    
    print(out.shape)
    print(attn.shape)
    
    assert out.shape == (2, 10, 256)
    assert attn.shape == (2, 8, 10, 10)
