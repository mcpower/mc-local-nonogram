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
    return (
        jnp.expand_dims(bitboard, axis=-1) >> jnp.arange(cols, dtype=bitboard.dtype) & 1
    )


def pack_bitboard(unpacked_bitboard: jnp.ndarray) -> jnp.ndarray:
    cols = unpacked_bitboard.shape[-1]
    dtype = uint_storing(cols)
    return jnp.sum(
        unpacked_bitboard << jnp.arange(cols, dtype=dtype), axis=-1, dtype=dtype
    )


def clue_from_unpacked(unpacked_bitrow: jnp.ndarray) -> jnp.ndarray:
    assert len(unpacked_bitrow.shape) == 1
    cols = unpacked_bitrow.shape[-1]
    # Contains filler, e.g.
    # bitrow = [0 0 0 0], blanks = [0 1 2 3], raw_clues = [0 0 0 0], raw_clue_idx = [- -], clues = [0 0]
    # bitrow = [1 0 0 1], blanks = [1 2 4 4], raw_clues = [1 0 1 -], raw_clue_idx = [0 2], clues = [1 1]
    # bitrow = [1 1 0 1], blanks = [2 4 4 4], raw_clues = [2 1 - -], raw_clue_idx = [0 1], clues = [2 1]
    blanks = jnp.nonzero(unpacked_bitrow == 0, size=cols, fill_value=cols)[0]
    # Assume that blanks[-1] != cols. Then bitrow is all zeroes, so there won't
    # be any clues anyway.
    raw_clues = blanks - jnp.insert(blanks[:-1] + 1, 0, 0, axis=-1)
    max_clues = (cols + 1) // 2
    raw_clue_idx = jnp.nonzero(
        jax.lax.max(raw_clues, 0), size=max_clues, fill_value=-1
    )[0]
    clues = jnp.where(raw_clue_idx >= 0, raw_clues[raw_clue_idx], 0)
    return clues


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

    bitboard = jnp.array([9, 8, 9, 6], dtype=jnp.uint8)

    print()
    print("transpose:")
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

    print()
    print("clues:")
    get_clues = jax.vmap(
        lambda bitrow: clue_from_unpacked(unpack_bitboard(4, bitrow)), (-1,)
    )
    print(f"{get_clues(bitboard) = }")
    print(f"{get_clues(transposed) = }")


if __name__ == "__main__":
    main()
