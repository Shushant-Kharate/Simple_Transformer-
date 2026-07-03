import torch

def create_padding_mask(
    seq: torch.Tensor,
    pad_id: int
) -> torch.Tensor:
    """
    Create a padding mask for self-attention.
    
    Args:
        seq: Input sequence tensor of shape (B, S)
        pad_id: Padding token ID
        
    Returns:
        Boolean mask tensor of shape (B, 1, 1, S)
    """
    mask = (seq != pad_id)
    # Shape becomes (B, 1, 1, S) to broadcast to (B, H, T, S)
    mask = mask.unsqueeze(1).unsqueeze(2)
    return mask


def create_causal_mask(
    size: int
) -> torch.Tensor:
    """
    Create a causal (look-ahead) mask to prevent decoder from attending to future tokens.
    
    Args:
        size: Sequence length of target sequence
        
    Returns:
        Boolean mask tensor of shape (1, 1, size, size)
    """
    mask = torch.tril(torch.ones(size, size))
    mask = mask.bool()
    # Shape becomes (1, 1, size, size) to broadcast to (B, H, size, size)
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask


def create_decoder_mask(
    tgt: torch.Tensor,
    pad_id: int
) -> torch.Tensor:
    """
    Combine padding mask and causal mask for decoder self-attention.
    
    Args:
        tgt: Target sequence tensor of shape (B, T)
        pad_id: Padding token ID
        
    Returns:
        Boolean mask tensor of shape (B, 1, T, T)
    """
    padding_mask = create_padding_mask(tgt, pad_id)
    causal_mask = create_causal_mask(tgt.size(1)).to(tgt.device)
    
    mask = padding_mask & causal_mask
    return mask


if __name__ == "__main__":
    # Verification script
    print("=" * 60)
    print("MASKING UTILITIES VERIFICATION")
    print("=" * 60)
    
    # 1. Test Padding Mask
    print("\n1. Testing Padding Mask...")
    seq = torch.tensor([
        [1, 5, 6, 2, 0, 0],
        [1, 8, 9, 7, 2, 0]
    ])
    
    mask_p = create_padding_mask(
        seq,
        pad_id=0
    )
    print(f"   Shape: {mask_p.shape}")
    assert mask_p.shape == (2, 1, 1, 6)
    assert mask_p.dtype == torch.bool
    print("   Padding mask assertions passed!")
    
    # 2. Test Causal Mask
    print("\n2. Testing Causal Mask...")
    mask_c = create_causal_mask(5)
    print(f"   Shape: {mask_c.shape}")
    print(f"   Contents:\n{mask_c[0, 0].int()}")
    assert mask_c.shape == (1, 1, 5, 5)
    assert mask_c.dtype == torch.bool
    print("   Causal mask assertions passed!")
    
    # 3. Test Decoder Mask
    print("\n3. Testing Decoder Mask...")
    tgt = torch.tensor([
        [1, 5, 6, 2, 0],
        [1, 7, 8, 9, 2]
    ])
    
    mask_d = create_decoder_mask(
        tgt,
        pad_id=0
    )
    print(f"   Shape: {mask_d.shape}")
    assert mask_d.shape == (2, 1, 5, 5)
    assert mask_d.dtype == torch.bool
    print("   Decoder mask assertions passed!")
    
    print("\n" + "=" * 60)
    print("MASKING UTILITIES VERIFICATION COMPLETE")
    print("=" * 60)
