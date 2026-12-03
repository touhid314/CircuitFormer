
import os
import torch
import torch.nn as nn
from transformers import (
    AutoModel, 
    BertConfig, 
    GPT2Config, 
    GPT2LMHeadModel, 
    EncoderDecoderModel,
    EncoderDecoderConfig
)

def get_phase1_model(vocab_size, dim=768, layers=4, bos_token_id=0, eos_token_id=1, pad_token_id=4):
    """
    Decoder-only model for Phase 1 (Netlist-GPT).
    We use GPT2 architecture but with customized depth.
    Input/Output: Netlist tokens.
    """
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=1024, # Netlists can be long
        n_embd=dim,
        n_layer=layers,
        n_head=12,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        use_cache=True,
        bos_token_id=bos_token_id, 
        eos_token_id=eos_token_id, 
        pad_token_id=pad_token_id,
        add_cross_attention=False # Purely Decoder
    )
    model = GPT2LMHeadModel(config)
    return model

def get_phase2_model(phase1_state_dict=None, vocab_size=None, dim=768, layers=4, bos_token_id=0, eos_token_id=1, pad_token_id=4, encoder_model='sentence-transformers/all-mpnet-base-v2'):
    """
    Encoder-Decoder model for Phase 2.
    Encoder: Configurable (Default: all-mpnet-base-v2)
    Decoder: GPT2 (initialized from Phase 1)
    """
    # Encoder
    print(f"Loading Encoder: {encoder_model}")
    encoder = AutoModel.from_pretrained(encoder_model)
    
    # Decoder Config (Must match Phase 1 config + cross attention)
    decoder_config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=1024,
        n_embd=dim,
        n_layer=layers,
        n_head=12,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        use_cache=True,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        add_cross_attention=True, # Enable Cross Attention
        is_decoder=True
    )
    
    # Instantiate clean decoder
    decoder = GPT2LMHeadModel(decoder_config)
    
    # Load Phase 1 Weights (Warm Start)
    if phase1_state_dict:
        print("Loading Phase 1 weights into Decoder...")
        # Dictionary keys might match exactly for self-attn and FF
        # Cross-attn keys will be missing in state_dict, which is expected.
        missing, unexpected = decoder.load_state_dict(phase1_state_dict, strict=False)
        print(f"Missing keys (Expected cross-attn): {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")
    
    # Create Encoder-Decoder Model
    # We construct it manually to ensure we use our specific instances
    model = EncoderDecoderModel(encoder=encoder, decoder=decoder)
    
    # Important: Set decoder_start_token_id
    model.config.decoder_start_token_id = bos_token_id
    model.config.pad_token_id = pad_token_id
    model.config.vocab_size = encoder.config.vocab_size # Encoder vocab
    
    return model
