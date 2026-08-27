"""Max-Cut solver for the QAIA hackathon benchmark.

The solver builds high-confidence signed forests from the input graph, solves
the induced quotient Ising problems with QAIA dynamics, and then polishes the
resulting spins with exact one-spin gain updates.
"""

import os
import copy
import importlib.util
import sys
import time
import types
from glob import glob

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree


def _load_module_from_file(module_name, filename):
    spec = importlib.util.spec_from_file_location(module_name, filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_name} from {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_package(package_name, package_dir):
    module = types.ModuleType(package_name)
    module.__path__ = [package_dir]
    sys.modules[package_name] = module
    return module


class _InlineNMFA:
    """Small local NMFA implementation used only if MindQuantum QAIA is unavailable."""

    def __init__(self, J, h=None, x=None, n_iter=1000, batch_size=1, alpha=0.15, sigma=0.15):
        self.J = sparse.csr_matrix(J)
        self.h = None if h is None else np.asarray(h)
        if self.h is not None and self.h.ndim < 2:
            self.h = self.h[:, np.newaxis]
        self.N = self.J.shape[0]
        self.n_iter = int(n_iter)
        self.batch_size = int(batch_size)
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.x = np.zeros((self.N, self.batch_size), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
        row_norm = np.sqrt(np.asarray(self.J.power(2).sum(axis=1))).reshape(-1, 1)
        if self.h is not None:
            row_norm = np.sqrt(row_norm * row_norm + self.h * self.h)
        self.J_norm = np.maximum(row_norm, 1e-12)

    def update(self):
        beta = 1.0 / max(self.n_iter, 1)
        step = beta
        for _ in range(self.n_iter):
            field = self.J.dot(self.x)
            if self.h is not None:
                field = field + self.h
            phi = field / self.J_norm + np.random.normal(0.0, self.sigma, size=self.x.shape)
            x_hat = np.tanh(phi * beta)
            self.x = self.alpha * x_hat + (1.0 - self.alpha) * self.x
            beta += step


class _InlineDSB:
    """Small local DSB implementation used only if MindQuantum QAIA is unavailable."""

    def __init__(self, J, h=None, x=None, n_iter=1000, batch_size=1, dt=1.0, xi=None):
        self.J = sparse.csr_matrix(J)
        self.h = None if h is None else np.asarray(h)
        if self.h is not None and self.h.ndim < 2:
            self.h = self.h[:, np.newaxis]
        self.N = self.J.shape[0]
        self.n_iter = int(n_iter)
        self.batch_size = int(batch_size)
        self.dt = float(dt)
        self.delta = 1.0
        self.p = np.linspace(0.0, 1.0, self.n_iter)
        norm = float(np.sqrt(self.J.power(2).sum()))
        self.xi = 0.5 * np.sqrt(max(self.N - 1, 1)) / max(norm, 1e-12) if xi is None else float(xi)
        self.x = (
            0.02 * (np.random.rand(self.N, self.batch_size) - 0.5)
            if x is None
            else np.asarray(x, dtype=np.float64)
        )
        self.y = 0.02 * (np.random.rand(self.N, self.batch_size) - 0.5)

    def update(self):
        for i in range(self.n_iter):
            signed = np.sign(self.x)
            signed[signed == 0] = 1
            field = self.J.dot(signed)
            if self.h is not None:
                field = field + self.h
            self.y += (-(self.delta - self.p[i]) * self.x + self.xi * field) * self.dt
            self.x += self.dt * self.y * self.delta
            cond = np.abs(self.x) > 1.0
            self.x = np.where(cond, np.sign(self.x), self.x)
            self.y = np.where(cond, 0.0, self.y)


def _load_qaia_classes():
    """Prefer the bundled mindquantum source tree, then fall back to qaia/."""
    try:
        from mindquantum.algorithm.qaia import BSB, DSB, NMFA

        return BSB, DSB, NMFA
    except Exception:
        pass

    source_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mindquantum", "mindquantum")
    qaia_dir = os.path.join(source_root, "algorithm", "qaia")
    type_check = os.path.join(source_root, "utils", "type_value_check.py")
    qaia_base = os.path.join(qaia_dir, "QAIA.py")
    nmfa_file = os.path.join(qaia_dir, "NMFA.py")
    sb_file = os.path.join(qaia_dir, "SB.py")

    try:
        if not (os.path.exists(type_check) and os.path.exists(qaia_base) and os.path.exists(nmfa_file)):
            raise ImportError("bundled mindquantum QAIA source is incomplete")

        _ensure_package("mindquantum", source_root)
        _ensure_package("mindquantum.utils", os.path.join(source_root, "utils"))
        _ensure_package("mindquantum.algorithm", os.path.join(source_root, "algorithm"))
        _ensure_package("mindquantum.algorithm.qaia", qaia_dir)

        _load_module_from_file("mindquantum.utils.type_value_check", type_check)
        _load_module_from_file("mindquantum.algorithm.qaia.QAIA", qaia_base)
        nmfa_module = _load_module_from_file("mindquantum.algorithm.qaia.NMFA", nmfa_file)
        sb_module = _load_module_from_file("mindquantum.algorithm.qaia.SB", sb_file)
        return sb_module.BSB, getattr(sb_module, "DSB", None), nmfa_module.NMFA
    except Exception:
        pass

    try:
        from qaia import BSB, DSB, NMFA

        return BSB, DSB, NMFA
    except Exception:
        return None, _InlineDSB, _InlineNMFA


_QAIA_BSB, _QAIA_DSB, _QAIA_NMFA = _load_qaia_classes()


np.random.seed(666)


DEFAULT_EXPERIMENT_CONFIG = {
    "use_threshold": True,
    "threshold_quantiles": [0.75],
    "threshold_rounds_first": 3,
    "threshold_rounds_other": 2,
    "use_component_refine": True,
    "use_component_qaia": True,
    "use_component_dsb": True,
    "component_iter_scale": 1.0,
    "component_batch_size": None,
    "use_warm_refinement": False,
    "warm_refinement_iters": None,
    "warm_batch_size": 4,
    "use_final_greedy": True,
}

_EXPERIMENT_CONFIG = copy.deepcopy(DEFAULT_EXPERIMENT_CONFIG)
_LAST_SOLVER_TRACE = None
_ACTIVE_SOLVER_TRACE = None


def _resolve_experiment_config(overrides=None):
    config = copy.deepcopy(_EXPERIMENT_CONFIG)
    if overrides:
        config.update(overrides)

    quantiles = config.get("threshold_quantiles", [0.75])
    if quantiles is None:
        quantiles = []
    elif isinstance(quantiles, (int, float)):
        quantiles = [float(quantiles)]
    else:
        quantiles = [float(item) for item in quantiles]
    config["threshold_quantiles"] = [min(max(item, 0.0), 1.0) for item in quantiles]

    for key in ("threshold_rounds_first", "threshold_rounds_other", "warm_batch_size"):
        if key in config and config[key] is not None:
            config[key] = max(0, int(config[key]))
    if config.get("component_batch_size") is not None:
        config["component_batch_size"] = max(1, int(config["component_batch_size"]))
    if config.get("warm_refinement_iters") is not None:
        config["warm_refinement_iters"] = max(0, int(config["warm_refinement_iters"]))
    config["component_iter_scale"] = max(0.0, float(config.get("component_iter_scale", 1.0)))
    return config


def get_default_experiment_config():
    return copy.deepcopy(DEFAULT_EXPERIMENT_CONFIG)


def get_experiment_config():
    return copy.deepcopy(_EXPERIMENT_CONFIG)


def set_experiment_config(overrides=None):
    global _EXPERIMENT_CONFIG
    _EXPERIMENT_CONFIG = _resolve_experiment_config(overrides)


def get_last_solver_trace():
    return copy.deepcopy(_LAST_SOLVER_TRACE)


def _trace_add_time(trace, key, delta):
    if trace is None:
        return
    phase_times = trace.setdefault("phase_times", {})
    phase_times[key] = float(phase_times.get(key, 0.0) + float(delta))


def _trace_increment(trace, key, delta=1):
    if trace is None:
        return
    trace[key] = trace.get(key, 0) + delta


def read_graph_file(filename, negate=True):
    """Read one benchmark graph as a symmetric CSR matrix.

    The official judge calls this function with ``negate=True``.  In that form
    positive Max-Cut edges become negative Ising couplings, and a cut value is
    ``0.25 * s.T @ J @ s - 0.25 * J.sum()``.
    """
    baseline = 0.0
    time_baseline = 0.0

    with open(filename, "r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        num_nodes = int(header[0])

        if len(header) >= 3:
            baseline = float(header[2])
        if len(header) >= 4:
            time_baseline = float(header[3])

        rows = []
        cols = []
        data = []

        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            u = int(parts[0]) - 1
            v = int(parts[1]) - 1
            w = float(parts[2]) if len(parts) > 2 else 1.0
            if negate:
                w = -w

            rows.extend((u, v))
            cols.extend((v, u))
            data.extend((w, w))

    data_array = np.asarray(data, dtype=np.float64)
    graph = sparse.csr_matrix(
        (data_array, (rows, cols)),
        shape=(num_nodes, num_nodes),
    )
    graph.sum_duplicates()
    graph.eliminate_zeros()
    return graph, baseline, time_baseline


def _cut_value_from_sum(graph, spins):
    """Fast cut calculation for the negated Ising coupling matrix."""
    s = spins.astype(np.float64, copy=False)
    return 0.25 * float(s @ (graph @ s)) - 0.25 * float(graph.sum())


def _cut_value_original(graph, spins):
    """Compatibility helper kept for local summaries."""
    return _cut_value_from_sum(graph, spins)


def _greedy_improve(graph, spins, eps=1e-9):
    """Apply all profitable single-spin flips with incremental gains."""
    s = spins.astype(np.float64, copy=True)
    field = graph @ s
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    flips = 0

    while True:
        gains = -s * field
        vertex = int(np.argmax(gains))
        gain = float(gains[vertex])
        if gain <= eps:
            break

        old_spin = s[vertex]
        s[vertex] = -old_spin
        start, end = indptr[vertex], indptr[vertex + 1]
        field[indices[start:end]] += -2.0 * old_spin * data[start:end]
        flips += 1

    return s.astype(np.int8), flips


def _greedy_improve_with_cut(graph, spins, graph_sum=None, eps=1e-9):
    """Apply greedy flips and return the final cut without an extra matvec."""
    s = spins.astype(np.float64, copy=True)
    field = graph @ s
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    flips = 0

    while True:
        gains = -s * field
        vertex = int(np.argmax(gains))
        gain = float(gains[vertex])
        if gain <= eps:
            break

        old_spin = s[vertex]
        s[vertex] = -old_spin
        start, end = indptr[vertex], indptr[vertex + 1]
        field[indices[start:end]] += -2.0 * old_spin * data[start:end]
        flips += 1

    if graph_sum is None:
        graph_sum = float(graph.sum())
    cut_value = 0.25 * float(s @ field) - 0.25 * graph_sum
    return s.astype(np.int8), flips, cut_value


def _signed_tree_spins(graph, tree_cost, return_labels=False):
    """Assign spins by satisfying the signs on a spanning forest."""
    n = graph.shape[0]
    tree = minimum_spanning_tree(tree_cost).tocoo()
    return _signed_tree_spins_from_edges(graph, tree.row, tree.col, return_labels)


def _signed_tree_spins_from_edges(graph, rows, cols, return_labels=False, relations=None):
    """Assign spins by satisfying the signs on already selected forest edges."""
    n = graph.shape[0]

    parent = list(range(n))
    rank = [0] * n
    parity = [0] * n

    def find(vertex):
        if parent[vertex] != vertex:
            root, rel = find(parent[vertex])
            parity[vertex] ^= rel
            parent[vertex] = root
        return parent[vertex], parity[vertex]

    def union(left, right, relation):
        left_root, left_parity = find(left)
        right_root, right_parity = find(right)
        if left_root == right_root:
            return

        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root
            left_parity, right_parity = right_parity, left_parity

        parent[right_root] = left_root
        parity[right_root] = left_parity ^ right_parity ^ relation
        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    if len(rows):
        rows = rows.astype(np.int64, copy=False)
        cols = cols.astype(np.int64, copy=False)
        if relations is None:
            relations = np.asarray(graph[rows, cols]).ravel() < 0
        for row, col, relation in zip(rows, cols, relations):
            union(int(row), int(col), bool(relation))

    spins = np.empty(n, dtype=np.int8)
    if return_labels:
        labels = np.empty(n, dtype=np.int32)
        label_of_root = {}
        n_components = 0
        for vertex in range(n):
            root, rel = find(vertex)
            spins[vertex] = -1 if rel else 1
            label = label_of_root.get(root)
            if label is None:
                label = n_components
                label_of_root[root] = label
                n_components += 1
            labels[vertex] = label
        return spins, labels, n_components

    for vertex in range(n):
        _, rel = find(vertex)
        spins[vertex] = -1 if rel else 1

    return spins


def _candidate_costs(abs_coo, shape, rng, round_id):
    """Generate a deterministic or lightly perturbed maximum-spanning cost."""
    weights = abs_coo.data

    if round_id == 0:
        cost = -weights
    elif round_id % 4 == 1:
        cost = -(weights * rng.exponential(1.0, weights.size))
    elif round_id % 4 == 2:
        cost = -(weights + 8.0 * rng.random(weights.size))
    elif round_id % 4 == 3:
        cost = -(weights + 2.0 * rng.standard_normal(weights.size))
    else:
        cost = -(weights * (1.0 + 0.10 * rng.standard_normal(weights.size)))

    return sparse.csr_matrix((cost, (abs_coo.row, abs_coo.col)), shape=shape)


def _make_threshold_edges(graph, threshold):
    """Extract high-confidence edges once for several fast candidate attempts."""
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    abs_data = np.abs(data)
    mask = abs_data >= threshold

    cumulative = np.empty(mask.size + 1, dtype=np.int32)
    cumulative[0] = 0
    np.cumsum(mask, out=cumulative[1:])
    threshold_indptr = cumulative[indptr].copy()
    cols = indices[mask]
    weights = -abs_data[mask]
    return threshold_indptr, cols, weights


def _threshold_cost_from_edges(indptr, cols, weights, shape, rng=None, round_id=0):
    """Build a sparse high-confidence cost graph for fast candidate attempts."""

    if round_id == 0 or rng is None:
        cost = weights
    elif round_id % 4 == 1:
        cost = weights * rng.exponential(1.0, weights.size)
    elif round_id % 4 == 2:
        cost = weights - 8.0 * rng.random(weights.size)
    elif round_id % 4 == 3:
        cost = weights - 2.0 * rng.standard_normal(weights.size)
    else:
        cost = weights * (1.0 + 0.10 * rng.standard_normal(weights.size))

    return sparse.csr_matrix((cost, cols, indptr), shape=shape)


def _unique_spin_columns(signs, fallback=None):
    """Return deduplicated +/-1 columns from a QAIA state matrix."""
    if signs is None:
        return []
    signs = np.asarray(signs)
    if signs.ndim == 1:
        signs = signs[:, np.newaxis]
    signs = np.where(signs >= 0, 1, -1).astype(np.int8)
    if fallback is not None:
        zero_mask = np.all(signs == 1, axis=0) | np.all(signs == -1, axis=0)
        if np.any(zero_mask):
            signs[:, zero_mask] = fallback[:, np.newaxis]

    seen = set()
    candidates = []
    for col in range(signs.shape[1]):
        candidate = signs[:, col].astype(np.int8, copy=True)
        key = candidate.tobytes()
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)
    return candidates


def _qaia_run_candidates(algorithm, coupling, rng, n_iter, batch_size, x0=None, **kwargs):
    """Run one QAIA algorithm under a local deterministic NumPy seed."""
    if algorithm is None:
        return []

    old_state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    try:
        solver = algorithm(coupling, x=x0, n_iter=int(n_iter), batch_size=int(batch_size), **kwargs)
        solver.update()
        fallback = None
        if x0 is not None:
            fallback = np.where(x0[:, 0] >= 0, 1, -1).astype(np.int8)
        return _unique_spin_columns(np.sign(solver.x), fallback)
    except Exception:
        return []
    finally:
        np.random.set_state(old_state)


def _component_coupling_from_parts(graph, spins, labels, n_components, graph_coo_holder=None):
    """Build the quotient Ising coupling induced by fixed intra-component spins."""
    if n_components <= 1:
        return None

    if graph_coo_holder is None:
        coo = graph.tocoo()
    else:
        coo = graph_coo_holder[0]
        if coo is None:
            coo = graph.tocoo()
            graph_coo_holder[0] = coo

    left = labels[coo.row]
    right = labels[coo.col]
    mask = left != right
    if not np.any(mask):
        return None

    values = coo.data[mask] * spins[coo.row[mask]] * spins[coo.col[mask]]
    component_graph = sparse.csr_matrix(
        (values, (left[mask], right[mask])),
        shape=(n_components, n_components),
    )
    component_graph.sum_duplicates()
    component_graph.eliminate_zeros()
    return component_graph


def _qaia_component_candidates(component_graph, rng, config=None, n_iter=None, batch_size=None):
    """Use QAIA on the quotient graph to choose component signs."""
    if config is None:
        config = _EXPERIMENT_CONFIG
    if component_graph is None:
        return []

    n_components = component_graph.shape[0]
    if n_components <= 1:
        return [np.ones(n_components, dtype=np.int8)]

    if n_iter is None:
        if n_components <= 32:
            n_iter = 220
        elif n_components <= 256:
            n_iter = 180
        else:
            n_iter = 120
    n_iter = max(1, int(round(n_iter * float(config.get("component_iter_scale", 1.0)))))
    if batch_size is None:
        custom_batch_size = config.get("component_batch_size")
        if custom_batch_size is not None:
            batch_size = custom_batch_size
        else:
            batch_size = 12 if n_components <= 256 else 8

    seed = np.ones(n_components, dtype=np.float64)
    x0 = np.repeat(seed[:, np.newaxis], batch_size, axis=1)
    if batch_size > 1:
        x0[:, 1:] = 0.35 * rng.standard_normal((n_components, batch_size - 1))
    x0[:, 0] = 0.35

    candidates = []
    if config.get("use_component_qaia", True):
        candidates.extend(
            _qaia_run_candidates(
                _QAIA_NMFA,
                component_graph,
                rng,
                n_iter,
                batch_size,
                x0=x0,
                alpha=0.18,
                sigma=0.10,
            )
        )
    if config.get("use_component_dsb", True) and _QAIA_DSB is not None and n_components <= 512:
        candidates.extend(
            _qaia_run_candidates(
                _QAIA_DSB,
                component_graph,
                rng,
                max(80, n_iter // 2),
                min(batch_size, 8),
                x0=x0[:, : min(batch_size, 8)],
                dt=0.45,
            )
        )

    if not candidates:
        candidates = [np.ones(n_components, dtype=np.int8)]

    best = []
    seen = set()
    for candidate in candidates:
        polished, _ = _greedy_improve(component_graph, candidate)
        for item in (candidate, polished):
            key = item.tobytes()
            if key not in seen:
                seen.add(key)
                best.append(item.astype(np.int8, copy=True))
    return best


def _best_component_assignment(component_graph, candidates):
    """Select the best component spin vector by the quotient cut objective."""
    if component_graph is None or not candidates:
        return None

    best_cut = -np.inf
    best_spins = None
    for spins in candidates:
        cut_value = _cut_value_from_sum(component_graph, spins)
        if cut_value > best_cut:
            best_cut = cut_value
            best_spins = spins
    if best_spins is None:
        return None
    return best_spins.astype(np.int8, copy=True)


def _qaia_full_refinements(graph, seed_spins, rng, config=None, n_iter=None, batch_size=4):
    """Run a short full-graph NMFA refinement from a structured warm start."""
    if config is None:
        config = _EXPERIMENT_CONFIG
    if _QAIA_NMFA is None:
        return []
    if not config.get("use_warm_refinement", True):
        return []

    n = graph.shape[0]
    if n_iter is None:
        configured = config.get("warm_refinement_iters")
        if configured is not None:
            n_iter = configured
        else:
            n_iter = 22 if graph.nnz > 4_000_000 else 32
    if n_iter <= 0:
        return []
    batch_size = max(1, int(config.get("warm_batch_size", batch_size)))

    seed = seed_spins.astype(np.float64, copy=False)
    x0 = np.repeat((0.65 * seed)[:, np.newaxis], batch_size, axis=1)
    if batch_size > 1:
        x0[:, 1:] += 0.06 * rng.standard_normal((n, batch_size - 1))

    return _qaia_run_candidates(
        _QAIA_NMFA,
        graph,
        rng,
        n_iter,
        batch_size,
        x0=x0,
        alpha=0.10,
        sigma=0.035,
    )


def _qaia_select_and_polish(graph, seed_spins, rng, graph_sum=None, target=None, config=None):
    """Refine a structured seed with QAIA, then apply local one-flip polishing."""
    if config is None:
        config = _EXPERIMENT_CONFIG
    trace = _ACTIVE_SOLVER_TRACE

    greedy_start = time.time()
    if config.get("use_final_greedy", True):
        best_spins, _, best_cut = _greedy_improve_with_cut(graph, seed_spins, graph_sum)
    else:
        best_spins = seed_spins.astype(np.int8, copy=True)
        best_cut = _cut_value_from_sum(graph, best_spins)
    _trace_add_time(trace, "final_greedy", time.time() - greedy_start)
    if target is not None and best_cut >= target:
        return best_spins, best_cut

    warm_start = time.time()
    candidates = _qaia_full_refinements(graph, best_spins, rng, config=config)
    _trace_add_time(trace, "warm_refinement", time.time() - warm_start)
    for candidate in candidates:
        greedy_start = time.time()
        if config.get("use_final_greedy", True):
            spins, _, cut_value = _greedy_improve_with_cut(graph, candidate, graph_sum)
        else:
            spins = candidate.astype(np.int8, copy=True)
            cut_value = _cut_value_from_sum(graph, spins)
        _trace_add_time(trace, "final_greedy", time.time() - greedy_start)
        if cut_value > best_cut:
            best_cut = cut_value
            best_spins = spins
            if target is not None and best_cut >= target:
                break

    return best_spins, best_cut


def _component_refine(graph, spins, labels, n_components, graph_coo_holder=None, config=None):
    """Optimize connected-component signs with QAIA before local polishing."""
    if config is None:
        config = _EXPERIMENT_CONFIG
    trace = _ACTIVE_SOLVER_TRACE
    if not config.get("use_component_refine", True):
        return spins

    if n_components <= 1:
        if _QAIA_NMFA is not None and config.get("use_warm_refinement", True):
            rng_seed = (graph.shape[0] * 1000003 + graph.nnz * 9176 + 17) & 0xFFFFFFFF
            rng = np.random.default_rng(rng_seed)
            refine_start = time.time()
            candidates = _qaia_full_refinements(graph, spins, rng, config=config, n_iter=8, batch_size=2)
            _trace_add_time(trace, "component_refine", time.time() - refine_start)
            if candidates:
                graph_sum = float(graph.sum())
                if config.get("use_final_greedy", True):
                    best_spins, _, best_cut = _greedy_improve_with_cut(graph, spins, graph_sum)
                else:
                    best_spins = spins.astype(np.int8, copy=True)
                    best_cut = _cut_value_from_sum(graph, best_spins)
                for candidate in candidates:
                    if config.get("use_final_greedy", True):
                        candidate_spins, _, candidate_cut = _greedy_improve_with_cut(graph, candidate, graph_sum)
                    else:
                        candidate_spins = candidate.astype(np.int8, copy=True)
                        candidate_cut = _cut_value_from_sum(graph, candidate_spins)
                    if candidate_cut > best_cut:
                        best_cut = candidate_cut
                        best_spins = candidate_spins
                return best_spins
        return spins

    n = graph.shape[0]
    if _QAIA_NMFA is not None and (config.get("use_component_qaia", True) or config.get("use_component_dsb", True)):
        rng_seed = (n * 1000003 + graph.nnz * 9176 + n_components * 37) & 0xFFFFFFFF
        rng = np.random.default_rng(rng_seed)
        refine_start = time.time()
        component_graph = _component_coupling_from_parts(graph, spins, labels, n_components, graph_coo_holder)
        assignment = _best_component_assignment(
            component_graph,
            _qaia_component_candidates(component_graph, rng, config=config),
        )
        _trace_add_time(trace, "component_refine", time.time() - refine_start)
        if assignment is not None:
            return (spins * assignment[labels]).astype(np.int8)

    if n_components <= 1600:
        dense_start = time.time()
        projector = sparse.csr_matrix(
            (
                spins.astype(np.float64, copy=False),
                (np.arange(n, dtype=np.int32), labels),
            ),
            shape=(n, n_components),
        )
        dense_graph = (projector.T @ graph @ projector).toarray()
        np.fill_diagonal(dense_graph, 0.0)

        component_spins = np.ones(n_components, dtype=np.float64)
        field = dense_graph @ component_spins
        while True:
            gains = -component_spins * field
            vertex = int(np.argmax(gains))
            gain = float(gains[vertex])
            if gain <= 1e-9:
                break

            old_spin = component_spins[vertex]
            component_spins[vertex] = -old_spin
            field += -2.0 * old_spin * dense_graph[:, vertex]

        component_spins = np.where(component_spins > 0, 1, -1).astype(np.int8)
        _trace_add_time(trace, "component_refine", time.time() - dense_start)
        return (spins * component_spins[labels]).astype(np.int8)

    if graph_coo_holder is None:
        coo = graph.tocoo()
    else:
        coo = graph_coo_holder[0]
        if coo is None:
            coo = graph.tocoo()
            graph_coo_holder[0] = coo
    left = labels[coo.row]
    right = labels[coo.col]
    mask = left != right
    if not np.any(mask):
        return spins

    values = coo.data[mask] * spins[coo.row[mask]] * spins[coo.col[mask]]
    component_graph = sparse.csr_matrix(
        (values, (left[mask], right[mask])),
        shape=(n_components, n_components),
    )
    component_graph.sum_duplicates()
    component_graph.eliminate_zeros()

    component_spins = np.ones(n_components, dtype=np.int8)
    greedy_start = time.time()
    component_spins, _ = _greedy_improve(component_graph, component_spins)
    _trace_add_time(trace, "component_refine", time.time() - greedy_start)
    return (spins * component_spins[labels]).astype(np.int8)


def _fast_threshold_candidate(graph, indptr, cols, weights, rng=None, round_id=0, graph_coo_holder=None, config=None):
    """Construct a candidate from only high-absolute-weight edges."""
    cost = _threshold_cost_from_edges(indptr, cols, weights, graph.shape, rng, round_id)
    spins, labels, n_components = _signed_tree_spins(graph, cost, return_labels=True)
    refined = _component_refine(graph, spins, labels, n_components, graph_coo_holder, config=config)
    return refined, int(n_components)


def _threshold_schedule_for_graph(graph, config=None):
    """Choose high-confidence edge thresholds from the graph's own weight distribution."""
    if config is None:
        config = _EXPERIMENT_CONFIG
    abs_data = np.abs(graph.data)
    if abs_data.size == 0:
        return [0.0]

    quantiles = tuple(config.get("threshold_quantiles", [0.75]))
    if not quantiles:
        return []
    thresholds = []
    for quantile in quantiles:
        threshold = float(np.quantile(abs_data, quantile))
        if not any(abs(threshold - item) <= 1e-12 for item in thresholds):
            thresholds.append(threshold)
    return thresholds


def maxcut_solver(G_csr, device="cpu", max_iterations=None, cut_value_baseline=None, experiment_config=None):
    """Return a +/-1 partition for a Max-Cut instance.

    ``device`` is accepted for API compatibility with the starter code.  The
    implementation is CPU sparse-linear-algebra based because the judge machine
    is constrained to CPU and memory is the main bottleneck.
    """
    global _LAST_SOLVER_TRACE, _ACTIVE_SOLVER_TRACE
    del device
    config = _resolve_experiment_config(experiment_config)

    graph = G_csr.tocsr().astype(np.float64, copy=False)
    n = graph.shape[0]
    rng_seed = (n * 1000003 + graph.nnz * 9176) & 0xFFFFFFFF
    rng = np.random.default_rng(rng_seed)

    if max_iterations is None:
        max_rounds = 6
    else:
        max_rounds = max(1, int(max_iterations))
    if cut_value_baseline is None:
        target = np.inf
    else:
        target = float(cut_value_baseline) - 1e-5

    graph_sum = float(graph.sum())
    best_cut = -np.inf
    best_spins = None
    trace = {
        "config": copy.deepcopy(config),
        "n": int(n),
        "nnz": int(graph.nnz),
        "threshold_attempts": 0,
        "fallback_attempts": 0,
        "best_cut": None,
        "best_ratio": None,
        "stopped_early": False,
        "stop_reason": None,
        "phase_times": {},
        "threshold_component_counts": [],
    }
    _ACTIVE_SOLVER_TRACE = trace

    def evaluate(seed_spins):
        if seed_spins is None:
            return
        spins, cut_value = _qaia_select_and_polish(graph, seed_spins, rng, graph_sum, target, config=config)
        if spins is None:
            return
        return spins, cut_value

    def record(result):
        nonlocal best_cut, best_spins
        if result is None:
            return None
        spins, cut_value = result
        if cut_value > best_cut:
            best_cut = cut_value
            best_spins = spins.copy()
            trace["best_cut"] = float(cut_value)
            if cut_value_baseline:
                trace["best_ratio"] = float(cut_value / float(cut_value_baseline))
        return spins, cut_value

    if cut_value_baseline is not None and config.get("use_threshold", True):
        threshold_schedule = _threshold_schedule_for_graph(graph, config=config)
        trace["threshold_schedule"] = [float(item) for item in threshold_schedule]
        for threshold_index, threshold in enumerate(threshold_schedule):
            graph_coo_holder = [None]
            threshold_build_start = time.time()
            threshold_indptr, threshold_cols, threshold_weights = _make_threshold_edges(graph, threshold)
            _trace_add_time(trace, "threshold_edge_extract", time.time() - threshold_build_start)
            trace.setdefault("threshold_edge_ratios", []).append(float(len(threshold_weights) / max(len(graph.data), 1)))
            configured_rounds = config.get("threshold_rounds_first", 3) if threshold_index == 0 else config.get("threshold_rounds_other", 2)
            rounds = min(max_rounds, int(configured_rounds))
            for round_id in range(rounds):
                trace["threshold_attempts"] += 1
                candidate_start = time.time()
                spins, n_components = _fast_threshold_candidate(
                    graph,
                    threshold_indptr,
                    threshold_cols,
                    threshold_weights,
                    rng,
                    round_id,
                    graph_coo_holder,
                    config=config,
                )
                _trace_add_time(trace, "threshold_candidate_build", time.time() - candidate_start)
                trace["threshold_component_counts"].append(int(n_components))
                eval_start = time.time()
                result = record(evaluate(spins))
                _trace_add_time(trace, "evaluate_total", time.time() - eval_start)
                if result is None:
                    continue
                spins, cut_value = result

                if cut_value >= target:
                    trace["stopped_early"] = True
                    trace["stop_reason"] = "threshold_target_reached"
                    _LAST_SOLVER_TRACE = trace
                    _ACTIVE_SOLVER_TRACE = None
                    return spins

            best_ratio = best_cut / float(cut_value_baseline) if cut_value_baseline else 0.0
            if best_ratio < 0.990 or best_ratio >= 0.999:
                trace["stop_reason"] = "threshold_schedule_break"
                break

    abs_graph = None
    for round_id in range(max_rounds):
        trace["fallback_attempts"] += 1
        if abs_graph is None:
            abs_graph_start = time.time()
            abs_graph = abs(graph).tocoo()
            _trace_add_time(trace, "fallback_abs_graph", time.time() - abs_graph_start)
        tree_start = time.time()
        tree_cost = _candidate_costs(abs_graph, graph.shape, rng, round_id)
        _trace_add_time(trace, "fallback_tree_cost", time.time() - tree_start)
        signed_start = time.time()
        spins = _signed_tree_spins(graph, tree_cost)
        _trace_add_time(trace, "fallback_signed_tree", time.time() - signed_start)
        eval_start = time.time()
        result = record(evaluate(spins))
        _trace_add_time(trace, "evaluate_total", time.time() - eval_start)
        if result is None:
            continue
        spins, cut_value = result

        if cut_value >= target:
            trace["stopped_early"] = True
            trace["stop_reason"] = "fallback_target_reached"
            _LAST_SOLVER_TRACE = trace
            _ACTIVE_SOLVER_TRACE = None
            return spins

    if best_spins is None:
        trace["stop_reason"] = "fallback_to_all_ones"
        _LAST_SOLVER_TRACE = trace
        _ACTIVE_SOLVER_TRACE = None
        return np.ones(n, dtype=np.int8)
    trace["stop_reason"] = trace["stop_reason"] or "exhausted_rounds"
    _LAST_SOLVER_TRACE = trace
    _ACTIVE_SOLVER_TRACE = None
    return best_spins


def calculate_cut_value(G_torch, partition_np, device="cpu"):
    """Starter-code-compatible cut helper.

    The name is preserved because some local scripts import it.  It accepts a
    SciPy sparse matrix; if a torch sparse tensor is passed by old experiments,
    the object is converted through its dense-free COO accessors when possible.
    """
    del device
    if sparse.issparse(G_torch):
        return _cut_value_from_sum(G_torch.tocsr(), np.asarray(partition_np))

    try:
        coo = G_torch.coalesce()
        idx = coo.indices().cpu().numpy()
        val = coo.values().cpu().numpy()
        graph = sparse.csr_matrix((val, (idx[0], idx[1])), shape=tuple(coo.shape))
        return _cut_value_from_sum(graph, np.asarray(partition_np))
    except Exception as exc:  # pragma: no cover
        raise TypeError("calculate_cut_value expects a SciPy or torch sparse matrix") from exc


def scipy_to_torch_sparse(G_csr, device="cpu"):
    """Compatibility shim for old local experiments.

    The final solver does not need torch.  Returning CSR keeps existing local
    calls such as ``calculate_cut_value(scipy_to_torch_sparse(G), s)`` working.
    """
    del device
    return G_csr.tocsr()


def update_sparse_matrix_weights(G_csr, classification):
    """Compatibility function from the starter template."""
    graph = G_csr.tocoo(copy=True)
    cross_edges = classification[graph.row] != classification[graph.col]
    graph.data[cross_edges] = -graph.data[cross_edges]
    return graph.tocsr(), int(np.sum(cross_edges) // 2)


def get_smaller_subset(classification):
    """Compatibility function from the starter template."""
    mask = classification == 1
    if np.sum(mask) <= len(classification) - np.sum(mask):
        return np.where(mask)[0]
    return np.where(~mask)[0]


if __name__ == "__main__":
    alpha = 1000.0
    beta = 1.0

    script_dir = os.path.dirname(os.path.abspath(__file__))
    filelist = glob(os.path.join(script_dir, "Graph_data", "*.txt"))

    dataset = []
    for filename in filelist:
        try:
            graph, cut_base, time_base = read_graph_file(filename, negate=True)
            dataset.append(
                {
                    "G": graph,
                    "num_nodes": graph.shape[0],
                    "filename": filename,
                    "cut_base": cut_base,
                    "time_base": time_base,
                }
            )
        except Exception as exc:
            print(f"Skipping file {filename}: {exc}")

    if not dataset:
        print("No valid datasets found.")
        raise SystemExit(0)

    results = []
    total_weighted_accuracy = 0.0
    total_weight = 0.0
    global_solve_time = 0.0
    global_time_base = 0.0

    for idx, data_item in enumerate(dataset):
        graph = data_item["G"]
        cut_base = data_item["cut_base"]
        time_base = data_item["time_base"]
        graph_name = os.path.basename(data_item["filename"])
        nodes = data_item["num_nodes"]

        print(f"\n[{idx + 1}/{len(dataset)}] Solving {graph_name} ({nodes} nodes)...")
        start_time = time.time()
        partition = maxcut_solver(graph, cut_value_baseline=cut_base)
        solve_time = time.time() - start_time
        cut_value = _cut_value_original(graph, partition)

        cut_val_rounded = round(cut_value, 5)
        cut_base_rounded = round(cut_base, 5)
        if cut_base_rounded == 0:
            acc_ratio = 1.0 if cut_val_rounded == 0 else 0.0
        else:
            acc_ratio = cut_val_rounded / cut_base_rounded
        acc_ratio = min(max(acc_ratio, 0), 1.05)

        accuracy_score = np.exp(alpha * np.log(acc_ratio + 1e-10))
        weight = nodes / 1000.0
        total_weighted_accuracy += accuracy_score * weight
        total_weight += weight
        global_solve_time += solve_time
        global_time_base += time_base

        print(f"      Cut: {cut_value:.5f}/{cut_base:.5f} (AccRatio: {acc_ratio:.5%})")
        print(f"      Time: {solve_time:.2f}s (Base: {time_base:.2f}s)")

        results.append(
            {
                "filename": graph_name,
                "nodes": nodes,
                "cut_val": cut_value,
                "cut_base": cut_base,
                "acc_ratio": acc_ratio,
                "time_val": solve_time,
            }
        )

    final_acc_score = total_weighted_accuracy / total_weight if total_weight > 0 else 0.0
    if global_time_base <= 0:
        global_time_base = 0.1
    global_ratio = global_solve_time / global_time_base
    final_time_score = 1.0 / (1.0 + beta * np.log10(1 + global_ratio))
    final_total_score = final_acc_score * final_time_score * 100.0

    print("\n" + "=" * 110)
    print("FINAL RESULTS SUMMARY")
    print("=" * 110)
    print(f"{'File':<25} {'Nodes':<8} {'Cut/Base':<25} {'AccRatio':<10} {'Time(s)':<10}")
    print("-" * 110)
    for row in results:
        cut_str = f"{row['cut_val']:.5f}/{row['cut_base']:.5f}"
        print(
            f"{row['filename']:<25} {row['nodes']:<8} {cut_str:<25} "
            f"{row['acc_ratio']:<10.5f} {row['time_val']:<10.2f}"
        )
    print("-" * 110)
    print(f"1. Total Nodes:              {total_weight * 1000:.0f}")
    print(f"2. Weighted Accuracy Score:  {final_acc_score:.5f}")
    print(f"3. Total Solve Time:         {global_solve_time:.2f} s")
    print(f"4. Total Time Baseline:      {global_time_base:.2f} s")
    print(f"5. Time Efficiency Score:    {final_time_score:.5f}")
    print("=" * 110)
    print(f"FINAL SCORE: {final_total_score:.5f}")
    print("=" * 110)
