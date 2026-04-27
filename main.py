import functools
import timeit

import jax
import jax.numpy as jnp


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
    return clues.astype(uint_storing(cols.bit_length()))


@jax.jit(static_argnums=(0,))
def make_lookup(n: int) -> jnp.ndarray:
    # returns a (2**n, 2**n) LUT such that
    #   lut[packed][known] = new_known
    dtype = uint_storing(n)
    all_packed = jnp.arange(2**n, dtype=dtype)
    all_clues = jax.vmap(
        lambda packed: clue_from_unpacked(unpack_bitboard(n, packed)), (0,)
    )(all_packed)

    def lookup_for_packed(packed: jnp.ndarray) -> jnp.ndarray:
        # returns a (2**n,) LUT such that
        #   lut[known] = new_known
        assert len(packed.shape) == 0
        clue = all_clues[packed]
        matching_clues = jnp.all(all_clues == clue, axis=-1)
        mismatches = all_packed ^ packed

        def lookup_for_known(known: jnp.ndarray) -> jnp.ndarray:
            # returns a (,) value of new_known

            matching_known = (mismatches & known) == 0
            filler = ~jnp.array(0, dtype=dtype)
            match_indices = matching_clues & matching_known
            one_matches = jnp.bitwise_and.reduce(
                jnp.where(match_indices, all_packed, filler)
            )
            zero_matches = jnp.bitwise_and.reduce(
                jnp.where(match_indices, ~all_packed, filler)
            ) & ((1 << n) - 1)
            return one_matches | zero_matches

        return jax.vmap(lookup_for_known, (0,))(all_packed)

    return jax.vmap(lookup_for_packed, (0,))(all_packed)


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


def locally_solve_bitboard(lookup: jnp.ndarray, bitboard: jnp.ndarray) -> jnp.ndarray:
    assert len(bitboard.shape) == 1
    n = bitboard.shape[0]

    transposed_bitboard = transpose_bitboard_unrolled(n, bitboard)

    known = jnp.zeros_like(bitboard)
    # Solve rows, then cols, then rows, etc.
    # Assume we solve 1 square at each step (except for the first, which could
    # be zero).
    # We'd need ceil(n*n / 2) row+col iterations.
    for _ in range((n * n + 1) // 2):
        known = lookup[bitboard, known]
        known = transpose_bitboard_unrolled(n, known)
        known = lookup[transposed_bitboard, known]
        known = transpose_bitboard_unrolled(n, known)

    return known


@jax.jit(static_argnums=(0,))
def locally_solvable_squares(n: int) -> jnp.ndarray:
    lookup = make_lookup(n)
    small_dtype = uint_storing(n)
    big_dtype = uint_storing(n * n)

    all_packed_boards = jnp.arange(2 ** (n * n), dtype=big_dtype)

    def is_locally_solvable(packed_board: jnp.ndarray) -> jnp.ndarray:
        bitboard = (packed_board >> (jnp.arange(n) * n)) & ((1 << n) - 1)
        solved = locally_solve_bitboard(lookup, bitboard.astype(small_dtype))
        return jnp.all(solved == (1 << n) - 1)

    return jnp.sum(jax.vmap(is_locally_solvable, (-1,))(all_packed_boards))


def main():
    bitboard = jnp.array([9, 8, 9, 6], dtype=jnp.uint8)

    print()
    print("transpose:")
    print(f"{bitboard = }")
    transpose = jax.jit(functools.partial(transpose_bitboard, 4))
    transposed = transpose(bitboard)
    print(f"{transposed = }")

    print()
    print("transpose unrolled:")
    transpose = jax.jit(functools.partial(transpose_bitboard_unrolled, 4))
    transposed = transpose(bitboard)
    print(f"{transposed = }")

    print()
    print("clues:")
    get_clues = jax.jit(
        jax.vmap(lambda bitrow: clue_from_unpacked(unpack_bitboard(4, bitrow)), (-1,))
    )
    print(f"{get_clues(bitboard) = }")
    print(f"{get_clues(transposed) = }")

    print()
    print("lookup:")
    print(f"{make_lookup(2) = }")
    print(f"{make_lookup(3) = }")

    lookup = make_lookup(4)
    print("solving the below:")
    print(unpack_bitboard(4, bitboard))
    print("final solve progress:")
    print(unpack_bitboard(4, locally_solve_bitboard(lookup, bitboard)))

    print()
    print("locally solvable squares:")
    start = timeit.default_timer()
    print(f"{locally_solvable_squares(5) = }")
    end = timeit.default_timer()
    print(f"took {end - start} secs")


if __name__ == "__main__":
    main()
