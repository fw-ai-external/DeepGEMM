"""Legacy names use the fork's original kernels and symmetric-buffer layout."""

from .._C import get_block_m_for_mega_moe
from ..mega import (
    SymmBuffer,
    get_symm_buffer_for_mega_moe,
    transform_weights_for_mega_moe,
    fp8_fp4_mega_moe,
    bf16_mega_moe,
)

__all__ = [
    'get_block_m_for_mega_moe',
    'SymmBuffer',
    'get_symm_buffer_for_mega_moe',
    'transform_weights_for_mega_moe',
    'fp8_fp4_mega_moe',
    'bf16_mega_moe',
]
