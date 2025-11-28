import numpy as np
from scipy.fftpack import dct, idct

def encode_preview(data_sequence, k):
    """
    Compress a 1D sequence using Discrete Cosine Transform (DCT),
    keeping only the top-k low-frequency coefficients.
    
    Args:
        data_sequence (list or np.array): The input data (e.g., speed profile).
        k (int): Number of coefficients to keep.
        
    Returns:
        (bytes, int): Compressed payload (bytes) and number of coefficients (int).
    """
    # Ensure input is numpy array
    arr = np.array(data_sequence, dtype=np.float32)
    n = len(arr)
    
    if k >= n:
        # No compression
        return arr.tobytes(), n
    
    # Apply DCT (Type II, ortho normalization)
    coeffs = dct(arr, type=2, norm='ortho')
    
    # Keep top-k (low frequency are at the beginning)
    compressed_coeffs = coeffs[:k].astype(np.float32)
    
    return compressed_coeffs.tobytes(), k

def decode_preview(payload, original_length):
    """
    Decompress the preview using Inverse DCT.
    
    Args:
        payload (bytes): Compressed coefficient bytes.
        original_length (int): The length of the original sequence (needed for IDCT padding).
        
    Returns:
        np.array: Reconstructed sequence.
    """
    try:
        coeffs = np.frombuffer(payload, dtype=np.float32)
        k = len(coeffs)
        
        if k == original_length:
            return coeffs
            
        # Pad with zeros to restore original length
        padded_coeffs = np.zeros(original_length, dtype=np.float32)
        padded_coeffs[:k] = coeffs
        
        # Apply Inverse DCT
        reconstructed = idct(padded_coeffs, type=2, norm='ortho')
        return reconstructed
        
    except Exception as e:
        print(f"Error decoding preview: {e}")
        return None

def event_trigger_threshold(current_preview, last_sent_preview, epsilon):
    """
    Determine if a new preview should be sent based on the difference 
    from the last sent preview (Event-Triggered Communication).
    
    Args:
        current_preview (np.array): New preview vector.
        last_sent_preview (np.array): Last successfully sent preview.
        epsilon (float): Threshold for L-infinity norm (max absolute difference).
        
    Returns:
        bool: True if update should be sent, False otherwise.
    """
    if last_sent_preview is None:
        return True
        
    if epsilon <= 0.0:
        return True
        
    # L-infinity norm: max absolute difference
    diff = np.abs(np.array(current_preview) - np.array(last_sent_preview))
    max_diff = np.max(diff)
    
    return max_diff > epsilon

