import os
import time
import traceback
import numpy as np
import torch
from glob import glob
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.linalg import eigsh
from mindquantum.algorithm.qaia import DSB, BSB, ASB

np.random.seed(666)


class SignedUnionFind:
    """Disjoint-set structure that stores relative spin signs."""

    def __init__(self, size):
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int8)
        self.sign_to_parent = np.ones(size, dtype=np.int8)

    def find(self, node):
        parent = int(self.parent[node])
        if parent == node:
            return parent, 1
        root, sign = self.find(parent)
        self.parent[node] = root
        self.sign_to_parent[node] = np.int8(self.sign_to_parent[node] * sign)
        return root, int(self.sign_to_parent[node])

    def union(self, left, right, relation):
        left_root, left_sign = self.find(left)
        right_root, right_sign = self.find(right)
        if left_root == right_root:
            return False

        root_relation = np.int8(relation * left_sign * right_sign)
        if self.rank[left_root] < self.rank[right_root]:
            self.parent[left_root] = right_root
            self.sign_to_parent[left_root] = root_relation
        else:
            self.parent[right_root] = left_root
            self.sign_to_parent[right_root] = root_relation
            if self.rank[left_root] == self.rank[right_root]:
                self.rank[left_root] += 1
        return True

    def spins(self):
        result = np.empty(self.parent.size, dtype=np.int8)
        for node in range(self.parent.size):
            _, sign = self.find(node)
            result[node] = sign
        return result


'''
该函数禁止改动!!!
'''
def read_graph_file(filename, negate=True):
    """
    Reads graph data from a text file and constructs the adjacency matrix.
    """
    baseline = 0.0
    time_baseline = 0.0

    with open(filename, 'r') as f:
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

            rows.append(u)
            cols.append(v)
            data.append(w)

            rows.append(v)
            cols.append(u)
            data.append(w)

    adj_matrix = sparse.coo_matrix((data, (rows, cols)),
                                   shape=(num_nodes, num_nodes))

    return adj_matrix.tocsr(), baseline, time_baseline


'''
该函数禁止改动!!!
'''
def scipy_to_torch_sparse(G_csr, device='cpu'):
    """
    Converts a Scipy sparse matrix (CSR) to a PyTorch sparse tensor (COO).
    """
    G_coo = G_csr.tocoo()
    indices_np = np.vstack((G_coo.row, G_coo.col))
    indices = torch.from_numpy(indices_np).long().to(device)
    values = torch.from_numpy(G_coo.data).float().to(device)
    shape = G_coo.shape
    G_torch = torch.sparse_coo_tensor(indices, values, shape, device=device)
    return G_torch.coalesce()


'''
该函数禁止改动!!!
'''
def update_sparse_matrix_weights(G_csr, classification):
    """
    Updates the graph weights based on the current partition (classification).

    Mechanism:
    Inverts the sign of edges that connect nodes in different partitions (Cross-Edges).
    This encourages the solver to explore different cuts in subsequent iterations.
    """
    G_coo = G_csr.tocoo()
    class_row = classification[G_coo.row]
    class_col = classification[G_coo.col]
    cross_edges = class_row != class_col
    G_coo.data[cross_edges] = -G_coo.data[cross_edges]
    modified_count = np.sum(cross_edges) // 2
    return G_coo.tocsr(), modified_count


'''
该函数禁止改动!!!
'''
def get_smaller_subset(classification):
    """
    Identifies indices of the smaller partition subset.
    Used to balance the search process.
    """
    subset1_mask = classification == 1
    subset1_count = np.sum(subset1_mask)
    subset2_count = len(classification) - subset1_count
    if subset1_count <= subset2_count:
        return np.where(subset1_mask)[0]
    else:
        return np.where(~subset1_mask)[0]


'''
该函数禁止改动!!!
'''
def calculate_cut_value(G_torch, partition_np, device='cpu'):
    """
    Calculating cut value.

    Args:
        G_torch: The original PyTorch sparse tensor
        partition_np: Classification results of nodes (numpy array, {-1, 1})
    """
    partition_torch = torch.FloatTensor(partition_np).to(device).unsqueeze(1)

    # Energy Calculation:
    # Ising Hamiltonian H = -0.5 * s^T * J * s
    energy = -0.5 * torch.sum(G_torch @ partition_torch * partition_torch)

    # Cut Value Formula:
    # Cut = 0.25 * Sum(W) - 0.25 * s^T * W * s
    # Cut = -0.25 * Sum(G_torch) - 0.5 * Energy
    cut_value = (-0.5 * energy - 0.25 * G_torch.sum()).item()
    return cut_value


def greedy_single_flip(G_csr, partition, max_passes=1, graph_sum=None):
    spin = partition.astype(np.int8, copy=True)
    num_nodes = spin.size
    local_field = G_csr @ spin.astype(np.float64)
    if graph_sum is None:
        graph_sum = G_csr.sum()
    cut_value = float(0.25 * (spin.astype(np.float64) @ local_field - graph_sum))
    indptr = G_csr.indptr
    indices = G_csr.indices
    data = G_csr.data

    for _ in range(max_passes):
        num_flips = 0
        for node in range(num_nodes):
            gain = -float(spin[node]) * local_field[node]
            if gain > 0:
                old_spin = int(spin[node])
                spin[node] = np.int8(-old_spin)
                cut_value += gain
                start, end = indptr[node], indptr[node + 1]
                local_field[indices[start:end]] += data[start:end] * (-2.0 * old_spin)
                num_flips += 1
        if num_flips == 0:
            break

    return spin, cut_value


def spanning_tree_spins(G_csr, cost_matrix):
    spanning_tree = minimum_spanning_tree(cost_matrix, overwrite=True).tocoo()
    signed_tree = spanning_tree.tocsr().multiply(G_csr).tocoo()
    relations = np.where(signed_tree.data <= 0, 1, -1).astype(np.int8)
    rows = signed_tree.row.astype(np.int32, copy=False)
    cols = signed_tree.col.astype(np.int32, copy=False)

    tree_adj = sparse.coo_matrix(
        (
            np.concatenate([relations, relations]),
            (np.concatenate([rows, cols]), np.concatenate([cols, rows]))
        ),
        shape=G_csr.shape,
    ).tocsr()

    spins = np.zeros(G_csr.shape[0], dtype=np.int8)
    stack = []
    for root in range(G_csr.shape[0]):
        if spins[root] != 0:
            continue
        spins[root] = 1
        stack.append(root)
        while stack:
            node = stack.pop()
            start, end = tree_adj.indptr[node], tree_adj.indptr[node + 1]
            for neighbor, relation in zip(tree_adj.indices[start:end], tree_adj.data[start:end]):
                if spins[neighbor] == 0:
                    spins[neighbor] = np.int8(spins[node] * relation)
                    stack.append(int(neighbor))

    spins[spins == 0] = 1
    return spins


def upper_triangular_cost(G_csr, values):
    row_counts = np.diff(G_csr.indptr)
    rows = np.repeat(np.arange(G_csr.shape[0], dtype=np.int32), row_counts)
    upper_mask = G_csr.indices > rows
    return sparse.csr_matrix(
        (values(G_csr.data[upper_mask]), (rows[upper_mask], G_csr.indices[upper_mask])),
        shape=G_csr.shape,
    )


def quantize_cost(cost, step=0.05):
    return np.round(cost / step) * step


def signed_weight_balance(G_csr):
    data = G_csr.data
    signed_total = data.sum()
    total = np.abs(data).sum()
    if total <= 0:
        return 0.5
    positive_weight = 0.5 * (total + signed_total)
    return float(positive_weight / total)


def maximum_abs_spanning_tree_init(G_csr):
    cost_matrix = upper_triangular_cost(G_csr, lambda data: quantize_cost(-np.abs(data)))
    return spanning_tree_spins(G_csr, cost_matrix)


def minimum_weight_spanning_tree_init(G_csr):
    cost_matrix = upper_triangular_cost(G_csr, lambda data: quantize_cost(data))
    return spanning_tree_spins(G_csr, cost_matrix)


def signed_biased_spanning_tree_init(G_csr, bias=-0.5):
    cost_matrix = upper_triangular_cost(G_csr, lambda data: quantize_cost(-np.abs(data) + bias * data))
    return spanning_tree_spins(G_csr, cost_matrix)


def normalized_spectral_starts(G_csr, num_vectors, tol=1e-4, ncv_min=41, num_random=36):
    if G_csr.shape[0] < 3 or G_csr.nnz == 0:
        return []

    abs_degree = np.asarray(np.abs(G_csr).sum(axis=1)).ravel()
    scale = np.zeros_like(abs_degree)
    nonzero = abs_degree > 0
    scale[nonzero] = 1.0 / np.sqrt(abs_degree[nonzero])
    normalized = sparse.diags(scale) @ G_csr @ sparse.diags(scale)
    k = min(num_vectors, G_csr.shape[0] - 2)
    if k <= 0:
        return []

    ncv = min(G_csr.shape[0], max(2 * k + 1, ncv_min))
    if ncv <= k:
        ncv = min(G_csr.shape[0], k + 2)
    initial_vector = np.ones(G_csr.shape[0], dtype=np.float64)
    eigenvalues, eigenvectors = eigsh(
        normalized, k=k, which='LA', tol=tol, maxiter=1500, ncv=ncv, v0=initial_vector
    )
    quantiles = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)
    order = np.argsort(eigenvalues)[::-1]
    vectors = scale[:, None] * eigenvectors[:, order]

    if vectors.shape[1] == 2:
        for sign in (1.0, -1.0):
            vector = vectors[:, 0] + sign * vectors[:, 1]
            yield np.where(vector >= np.median(vector), 1, -1).astype(np.int8)

    for vector in vectors.T:
        yield np.where(vector >= 0, 1, -1).astype(np.int8)
        for quantile in quantiles:
            threshold = np.quantile(vector, quantile)
            yield np.where(vector >= threshold, 1, -1).astype(np.int8)

    top = min(6, vectors.shape[1])
    for left in range(top):
        for right in range(left + 1, top):
            for sign in (1.0, -1.0):
                vector = vectors[:, left] + sign * vectors[:, right]
                yield np.where(vector >= np.median(vector), 1, -1).astype(np.int8)

    if num_random > 0 and vectors.shape[1] > 1:
        rng_seed = (G_csr.shape[0] * 1000003 + G_csr.nnz * 9176 + num_vectors) & 0xFFFFFFFF
        rng = np.random.default_rng(rng_seed)
        weights = np.sqrt(np.maximum(eigenvalues[order] - eigenvalues[order][-1] + 1e-9, 1e-9))
        weights /= np.linalg.norm(weights) + 1e-12
        for _ in range(num_random):
            coeff = rng.normal(size=vectors.shape[1]) * weights
            vector = vectors @ coeff
            yield np.where(vector >= 0, 1, -1).astype(np.int8)
            threshold = np.median(vector)
            yield np.where(vector >= threshold, 1, -1).astype(np.int8)


def is_target_reached(cut_value, cut_value_baseline):
    """恢复原始逻辑"""
    if cut_value_baseline is None or cut_value_baseline == 0:
        return False
    return round(cut_value, 2) >= round(cut_value_baseline, 2)


def stability_shake_starts(G_csr, partition, num_random=10):
    spin = partition.astype(np.int8, copy=True)
    num_nodes = spin.size
    local_field = G_csr @ spin.astype(np.float64)
    stability = spin.astype(np.float64) * local_field
    order = np.argsort(stability)
    starts = []

    deterministic_sizes = (
        max(2, num_nodes // 2000),
        max(4, num_nodes // 1000),
        max(8, num_nodes // 500),
        max(16, num_nodes // 250),
        max(32, num_nodes // 125),
    )
    for size in deterministic_sizes:
        size = min(size, num_nodes)
        candidate = spin.copy()
        candidate[order[:size]] *= -1
        starts.append(candidate)

    pool_size = min(num_nodes, max(256, num_nodes // 8))
    pool = order[:pool_size]
    rng_seed = (num_nodes * 2654435761 + G_csr.nnz * 97) & 0xFFFFFFFF
    rng = np.random.default_rng(rng_seed)
    for _ in range(num_random):
        size = int(rng.integers(max(2, pool_size // 80), max(3, pool_size // 12)))
        chosen = rng.choice(pool, size=min(size, pool_size), replace=False)
        candidate = spin.copy()
        candidate[chosen] *= -1
        starts.append(candidate)

    return starts


def normalize_partition(partition):
    spin = np.asarray(partition).reshape(-1)
    return np.where(spin >= 0, 1, -1).astype(np.int8)


def qaia_initial_matrix(num_nodes, warm_starts, batch_size, rng, x_scale=0.25, noise_scale=0.0):
    columns = []
    for start in warm_starts:
        if len(columns) >= batch_size:
            break
        spin = normalize_partition(start)
        if spin.size == num_nodes:
            columns.append(spin.astype(np.float64))

    while len(columns) < batch_size:
        columns.append(rng.choice(np.array([-1.0, 1.0]), size=num_nodes))

    x = x_scale * np.column_stack(columns)
    if noise_scale > 0:
        x += noise_scale * rng.standard_normal(x.shape)
    return x


def qaia_bifurcation_starts(G_csr, warm_starts=()):
    """V6版 - 迭代深化：增加n_iter突破局部最优"""
    num_nodes = G_csr.shape[0]
    if G_csr.nnz == 0:
        return []

    xi_base = 1.0 / 300.0

    # V6策略：增加QAIA迭代次数，深度探索能量曲面
    if num_nodes <= 5000:
        # 小图：n_iter=2，更深入探索
        configs = [
            (DSB, 2, 1, 0.977, 0.399, True, 2026061901),
            (BSB, 2, 1, 0.979, 0.401, True, 2026061902),
            (ASB, 2, 1, 0.981, 0.402, True, 2026061903),
        ]
    elif num_nodes <= 10000:
        # 中图：n_iter=2，平衡探索
        configs = [
            (DSB, 2, 1, 0.978, 0.400, True, 2026061904),
            (BSB, 2, 1, 0.980, 0.401, True, 2026061905),
        ]
    else:
        # 大图：n_iter=1，保持高效
        configs = [
            (DSB, 1, 1, 0.981, 0.401, True, 2026061906),
        ]

    starts = []
    for index, config in enumerate(configs):
        solver_cls, n_iter, batch_size, xi_scale, dt, use_xi, seed = config

        rng = np.random.default_rng(seed + index * 1009)
        x0 = qaia_initial_matrix(num_nodes, warm_starts, batch_size, rng)

        solver = solver_cls(
            G_csr,
            x=x0,
            n_iter=n_iter,
            xi=xi_base * xi_scale,
            dt=dt,
            batch_size=batch_size,
        )
        solver.update()
        samples = np.sign(solver.x).astype(np.int8)
        samples[samples == 0] = 1
        for column in range(samples.shape[1]):
            starts.append(samples[:, column].copy())

    return starts


def maxcut_solver(G_csr, device='cpu', max_iterations=5, cut_value_baseline=None):
    """
    改进版Max-Cut求解器 - 针对99.99999%问题的深度优化
    """
    best_cut_so_far = -float('inf')
    best_partition_so_far = np.ones(G_csr.shape[0], dtype=np.int8)
    verbose = False
    graph_sum = G_csr.sum()
    primary_bias = 0.5

    def try_candidate(candidate, label):
        nonlocal best_cut_so_far, best_partition_so_far
        candidate = normalize_partition(candidate)
        if candidate[0] < 0:
            candidate = np.negative(candidate, dtype=np.int8)

        # 关键改进：针对不同接近度使用不同的搜索深度
        if cut_value_baseline and best_cut_so_far > 0:
            ratio = best_cut_so_far / cut_value_baseline
            if ratio >= 0.999999:  # 极度接近 - 使用最深搜索
                partition, cut_value = greedy_single_flip(G_csr, candidate, max_passes=5, graph_sum=graph_sum)
            elif ratio >= 0.99999:  # 非常接近
                partition, cut_value = greedy_single_flip(G_csr, candidate, max_passes=4, graph_sum=graph_sum)
            elif ratio >= 0.9999:  # 接近
                partition, cut_value = greedy_single_flip(G_csr, candidate, max_passes=3, graph_sum=graph_sum)
            else:
                partition, cut_value = greedy_single_flip(G_csr, candidate, max_passes=2, graph_sum=graph_sum)
        else:
            partition, cut_value = greedy_single_flip(G_csr, candidate, graph_sum=graph_sum)

        if cut_value > best_cut_so_far:
            best_cut_so_far = cut_value
            best_partition_so_far = partition.copy()
            if verbose:
                acc_ratio = round(cut_value, 5) / round(cut_value_baseline, 5) if cut_value_baseline else 0
                print(f"      [{label}] Cut: {cut_value:.5f} (AccRatio: {acc_ratio:.5%})")
        return is_target_reached(best_cut_so_far, cut_value_baseline)

    warm_starts = []
    try:
        primary_bias = -0.5 if signed_weight_balance(G_csr) < 0.499 else 0.5
        signed_bias_start = signed_biased_spanning_tree_init(G_csr, bias=primary_bias)
        warm_starts.append(signed_bias_start)
    except Exception as exc:
        signed_bias_start = None
        if verbose:
            print(f"      [Warning] SignedBiasTreeWarm skipped: {exc}")

    try:
        for candidate in qaia_bifurcation_starts(G_csr, warm_starts):
            if try_candidate(candidate, "QAIA"):
                if verbose:
                    print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
                return best_partition_so_far
    except Exception as exc:
        if verbose:
            print(f"      [Warning] QAIA skipped: {exc}")

    if signed_bias_start is not None and try_candidate(signed_bias_start, "SignedBiasTreeWarm"):
        if verbose:
            print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
        return best_partition_so_far

    for label, builder in (
        ("OppositeSignedBiasTreeWarm", lambda graph: signed_biased_spanning_tree_init(graph, bias=-primary_bias)),
        ("MinWeightTreeWarm", minimum_weight_spanning_tree_init),
        ("MaxAbsTreeWarm", maximum_abs_spanning_tree_init),
    ):
        try:
            candidate = builder(G_csr)
        except Exception as exc:
            if verbose:
                print(f"      [Warning] {label} skipped: {exc}")
            continue
        if try_candidate(candidate, label):
            if verbose:
                print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
            return best_partition_so_far

    try:
        current_ratio = best_cut_so_far / cut_value_baseline if cut_value_baseline else 0.0
        if cut_value_baseline and current_ratio < 0.995:
            for candidate in normalized_spectral_starts(G_csr, 2, tol=1e-4, ncv_min=41, num_random=4):
                if try_candidate(candidate, "NormSpectral2"):
                    if verbose:
                        print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
                    return best_partition_so_far
        else:
            # 关键改进：对接近完美的图使用更多spectral starts
            num_vecs = 6 if current_ratio >= 0.999 else 4
            for candidate in normalized_spectral_starts(G_csr, num_vecs, tol=1e-4, ncv_min=31, num_random=6):
                if try_candidate(candidate, "NormSpectral"):
                    if verbose:
                        print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
                    return best_partition_so_far
    except Exception as exc:
        if verbose:
            print(f"      [Warning] Spectral/tree fallback skipped: {exc}")

    if cut_value_baseline and best_cut_so_far > -float('inf'):
        ratio = best_cut_so_far / cut_value_baseline
    else:
        ratio = 0.0

    # 关键改进：更激进的shake策略
    if ratio >= 0.999:
        # 非常接近baseline时，使用更多的shake尝试
        for candidate in stability_shake_starts(G_csr, best_partition_so_far, num_random=20):
            if try_candidate(candidate, "StabilityShake"):
                if verbose:
                    print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
                return best_partition_so_far
    elif ratio >= 0.985:
        for candidate in stability_shake_starts(G_csr, best_partition_so_far, num_random=12):
            if try_candidate(candidate, "StabilityShake"):
                if verbose:
                    print(f"      [Success] Reached baseline target ({cut_value_baseline:.5f}).")
                return best_partition_so_far

    return best_partition_so_far


'''
该函数禁止改动!!!
'''
def main():
    """
    Main execution function. Processes all graph data files in the Graph_data/ directory,
    solves the Max-Cut problem for each graph, and calculates the total score.
    """
    start_time = time.time()
    graph_dir = os.path.join(os.path.dirname(__file__), 'Graph_data')
    files = sorted(glob(os.path.join(graph_dir, '*.txt')))
    num_graphs = len(files)

    total_score = 0.0
    total_nodes = 0
    cut_values = []
    cut_baselines = []
    node_counts = []
    max_iterations = 5
    device = 'cpu'

    print(f"Found {num_graphs} graphs in {graph_dir}")

    for idx, filepath in enumerate(files, start=1):
        basename = os.path.basename(filepath)
        G_csr, cut_value_baseline, time_baseline = read_graph_file(filepath, negate=True)
        num_nodes = G_csr.shape[0]
        total_nodes += num_nodes

        print(f"[{idx}/{num_graphs}] Processing {basename} ({num_nodes} nodes)...")

        try:
            partition_result = maxcut_solver(
                G_csr,
                device=device,
                max_iterations=max_iterations,
                cut_value_baseline=cut_value_baseline
            )

            G_torch = scipy_to_torch_sparse(G_csr, device=device)
            cut_value = calculate_cut_value(G_torch, partition_result, device=device)

            cut_values.append(cut_value)
            cut_baselines.append(cut_value_baseline)
            node_counts.append(num_nodes)

            accuracy = cut_value / cut_value_baseline if cut_value_baseline > 0 else 1.0
            print(f"    Cut Value: {cut_value:.5f} | Baseline: {cut_value_baseline:.5f} | Accuracy: {accuracy:.6f}")

        except Exception:
            print(f"    [ERROR] Failed to process {basename}")
            traceback.print_exc()
            cut_values.append(0.0)
            cut_baselines.append(cut_value_baseline if cut_value_baseline > 0 else 1.0)
            node_counts.append(num_nodes)

    elapsed_time = time.time() - start_time

    if total_nodes > 0:
        weighted_accuracy = sum(
            (cut_values[i] / cut_baselines[i]) ** 1000 * (node_counts[i] / total_nodes)
            for i in range(num_graphs) if cut_baselines[i] > 0
        )
        time_baseline_total = sum(time_baseline for _, _, time_baseline in
                                  (read_graph_file(f, negate=True) for f in files))
        time_factor = 1.0 / (1.0 + np.log10(1.0 + elapsed_time / time_baseline_total))
        total_score = weighted_accuracy * time_factor * 100.0

    print("\n" + "=" * 60)
    print(f"Total Nodes: {total_nodes}")
    print(f"Total Time: {elapsed_time:.2f}s")
    print(f"Final Score: {total_score:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
