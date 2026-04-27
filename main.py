import functools

import jax
import jax.numpy as jnp
import numpy as np

LOOKUP = np.arange(10) * 2 + 1


def uint_storing(bits: int):
    if bits <= 8:
        return jnp.uint8
    if bits <= 16:
        return jnp.uint16
    if bits <= 32:
        return jnp.uint32

    assert bits <= 64
    return jnp.uint64


def unpack_bitboard(cols: int, bitboard: jnp.ndarray) -> jnp.ndarray:
    assert len(bitboard.shape) == 1
    return bitboard[:, jnp.newaxis] >> jnp.arange(cols, dtype=bitboard.dtype) & 1


def pack_bitboard(unpacked_bitboard: jnp.ndarray) -> jnp.ndarray:
    assert len(unpacked_bitboard.shape) == 2
    cols = unpacked_bitboard.shape[1]
    dtype = uint_storing(cols)
    return jnp.sum(
        unpacked_bitboard << jnp.arange(cols, dtype=dtype), axis=1, dtype=dtype
    )


def transpose_bitboard(cols: int, bitboard: jnp.ndarray) -> jnp.ndarray:
    """
    Args:
        cols: How many "columns" there are in the bitboard.
        bitboard: Array of shape (rows,), dtype uint of at least cols bits.

    Returns:
        Array of shape (cols,), dtype uint (smallest that fits rows).
    """

    return pack_bitboard(jnp.transpose(unpack_bitboard(cols, bitboard)))


def transpose_bitboard_unrolled(cols: int, bitboard: jnp.ndarray) -> jnp.ndarray:
    """
    Args:
        cols: How many "columns" there are in the bitboard.
        bitboard: Array of shape (rows,), dtype uint of at least cols bits.

    Returns:
        Array of shape (cols,), dtype uint (smallest that fits rows).
    """
    assert len(bitboard.shape) == 1
    rows = bitboard.shape[0]
    new_type = uint_storing(rows)

    zero = new_type(0)

    def new_row_value(new_row_idx: int):
        return sum(
            (((bitboard[i] >> new_row_idx) & 1) << i for i in range(rows)), start=zero
        )

    return jnp.fromfunction(new_row_value, (cols,), dtype=new_type)


def f(i: jax.typing.ArrayLike) -> jax.Array:
    return jax.lax.dynamic_index_in_dim(LOOKUP, i, keepdims=False)


def main():
    lookups = jnp.arange(10)[::-1]
    print(lookups)
    mapped = jax.vmap(f, (0,))
    print(mapped(lookups))

    print()
    print("transpose:")
    bitboard = jnp.array([9, 8, 9, 6], dtype=jnp.uint8)
    print(f"{bitboard = }")
    transpose = jax.jit(functools.partial(transpose_bitboard, 4))
    transposed = transpose(bitboard)
    print(f"{transposed = }")
    print(jax.make_jaxpr(transpose)(bitboard))

    print()
    print("transpose unrolled:")
    transpose = jax.jit(functools.partial(transpose_bitboard_unrolled, 4))
    transposed = transpose(bitboard)
    print(f"{transposed = }")
    print(jax.make_jaxpr(transpose)(bitboard))


if __name__ == "__main__":
    main()
