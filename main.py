import jax
import jax.numpy as jnp
import numpy as np

LOOKUP = np.arange(10) * 2 + 1


def f(i: jax.typing.ArrayLike) -> jax.Array:
    return jax.lax.dynamic_index_in_dim(LOOKUP, i, keepdims=False)


def main():
    lookups = jnp.arange(10)[::-1]
    print(lookups)
    mapped = jax.vmap(f, (0,))
    print(mapped(lookups))


if __name__ == "__main__":
    main()
