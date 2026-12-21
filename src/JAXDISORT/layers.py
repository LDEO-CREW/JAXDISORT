"""The layers of the discrete-ordinate forward model of a continuous profile (`docs/RETRIEVAL.md`, section Forward).

The retrieval's r_e(s) is r_e^5-linear between fixed knots in normalized depth s = tau / tau_bot. Every knot is a layer
edge; the edges between them only set how finely the continuous profile is resolved, and the layers' optical
properties are averages over them. A retrieval sets its edges in s at its start and holds them, so its layers move
smoothly with the retrieved tau_bot.
"""
import numpy as np

# Depth resolution of the observing system, the half-mass width of the averaging-kernel rows in thick clouds:
# w(tau) = RES_A + RES_B tau
RES_A, RES_B = 0.35, 0.55


def depth_resolution_edges(s_knots, tau_bot, n_layers):
    """Layer edges in normalized depth: ``n_layers`` layers over the intervals between the knots ``s_knots``
    (ascending, from 0 to 1; every knot an edge), each interval getting at least one and otherwise a share proportional
    to the resolution widths it spans, placed at equal steps of u(tau) = ln(RES_A + RES_B tau), which counts resolution
    widths from the top."""
    s_knots = np.asarray(s_knots, float)
    if n_layers < s_knots.size - 1:
        raise ValueError("fewer layers than knot intervals")
    u = np.log(RES_A + RES_B * tau_bot * s_knots)
    share = n_layers * np.diff(u) / (u[-1] - u[0])
    n = np.maximum(1, np.floor(share).astype(int))
    while n.sum() < n_layers:                                  # Largest remainders first
        n[np.argmax(share - n)] += 1
    while n.sum() > n_layers:
        n[np.argmax(np.where(n > 1, n - share, -np.inf))] -= 1
    inner = [(np.exp(np.linspace(u[i], u[i + 1], m + 1)[1:-1]) - RES_A) / (RES_B * tau_bot) for i, m in enumerate(n)]
    return np.concatenate([np.r_[s_knots[i], inner[i]] for i in range(n.size)] + [s_knots[-1:]])


# The layer counts a retrieval may use (`docs/RETRIEVAL.md`, section Forward): 8, 12, 16, 24, 32, ..., two interleaved
# doubling ladders, so that every count's halving is on the ladder too and the compiled shapes are few
LADDER = tuple(sorted({2 ** a for a in range(3, 21)} | {3 * 2 ** a for a in range(2, 20)}))


def tier(n_layers, error, eps, floor):
    """The smallest count of `LADDER`, at least ``floor``, at which the layering error ``error`` of ``n_layers`` layers
    would meet ``eps`` if it falls as the square of the layers' thickness (`layering_error`)."""
    return next(n for n in LADDER if n >= floor and error * (n_layers / n) ** 2 <= eps)


def halved(s_edges):
    """The edges with every layer split in two at its midpoint."""
    return np.sort(np.concatenate([s_edges, 0.5 * (s_edges[1:] + s_edges[:-1])]))


def gauss_points(n):
    """Gauss-Legendre nodes and weights on [0, 1]: the points of a layer at which its optics are averaged."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def layering_error(y_L, y_2L, Se):
    """Estimated error of the reflectances ``y_L`` of a layering, from those ``y_2L`` with every layer halved, in noise
    units: (4/3) ||Se^(-1/2) (y_L - y_2L)||_2, the Richardson estimate for a second-order discretization. To first
    order it bounds the bias of a well-fitting retrieval with this layering in posterior standard deviations, in every
    direction; a poor fit adds the Jacobian's layering error times the residual (`retrieval_oe.layering_shift`;
    `docs/RETRIEVAL.md`, section Forward)."""
    return 4.0 / 3.0 * float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(Se), np.asarray(y_L) - np.asarray(y_2L))))
