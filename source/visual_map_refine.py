"""Offline residual audit/refinement of a completed image-only map.

Writes an independent candidate cache. Never alters the source map or contacts
an online challenge. Loop removal uses only recorded-image pose constraints.
"""
from __future__ import annotations
import json
import pickle
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from visual_map import VisualMap, compose, wrap


def errors(mapping):
    rows = []
    for i, j, rel, q, kind in mapping.constraints:
        prediction = compose(mapping.poses[i], rel)
        rows.append((float(np.linalg.norm(prediction[:2] - mapping.poses[j, :2])),
                     abs(float(wrap(prediction[2] - mapping.poses[j, 2]))), kind))
    return rows


def statistics(mapping, goal=1090):
    residuals = errors(mapping)
    stats = {}
    for kind in ('temporal', 'loop'):
        values = np.array([r[:2] for r in residuals if r[2] == kind])
        stats[kind + '_count'] = len(values)
        stats[kind + '_error_percentiles_50_90_100'] = np.percentile(values, [50, 90, 100], axis=0).tolist() if len(values) else []
    route = nx.shortest_path(mapping.graph, 0, goal, weight='weight')
    stats['route_nodes'] = len(route)
    stats['route_cost'] = float(nx.path_weight(mapping.graph, route, weight='weight'))
    stats['route_max_hop'] = max(float(np.linalg.norm(mapping.poses[b, :2] - mapping.poses[a, :2])) for a, b in zip(route, route[1:]))
    stats['route'] = route
    return stats


def optimize(mapping, max_nfev=240):
    edges = mapping.constraints
    n = len(mapping.poses)
    a = np.array([e[0] for e in edges]); b = np.array([e[1] for e in edges])
    z = np.array([e[2] for e in edges]); quality = np.array([e[3] for e in edges])
    graph = nx.Graph(); graph.add_nodes_from(range(n)); graph.add_edges_from(zip(a, b))
    anchors = np.array([min(component) for component in nx.connected_components(graph)])
    initial = mapping.poses.copy()
    def residual(flat):
        p = flat.reshape(-1, 3)
        d = p[b, :2] - p[a, :2]
        c, s = np.cos(p[a, 2]), np.sin(p[a, 2])
        predicted = np.column_stack((c*d[:, 0]+s*d[:, 1], -s*d[:, 0]+c*d[:, 1], wrap(p[b, 2]-p[a, 2])))
        error = predicted - z
        error[:, 2] = wrap(error[:, 2])
        error = error / np.array([.02, .02, .05]) * quality[:, None]
        return np.r_[error.ravel(), ((p[anchors]-initial[anchors])*1000).ravel()]
    sparse = lil_matrix((3*len(edges)+3*len(anchors), 3*n), dtype=int)
    for row, (i, j) in enumerate(zip(a, b)):
        sparse[3*row:3*row+3, 3*i:3*i+3] = 1
        sparse[3*row:3*row+3, 3*j:3*j+3] = 1
    for k, i in enumerate(anchors):
        sparse[3*len(edges)+3*k:3*len(edges)+3*k+3, 3*i:3*i+3] = 1
    result = least_squares(residual, mapping.poses.ravel(), jac_sparsity=sparse.tocsr(),
                           loss='soft_l1', f_scale=1.5, max_nfev=max_nfev,
                           ftol=1e-6, xtol=1e-6, gtol=1e-6)
    mapping.poses = result.x.reshape(-1, 3)
    mapping.poses[:, 2] = wrap(mapping.poses[:, 2])
    return {'cost': float(result.cost), 'nfev': int(result.nfev),
            'optimality': float(result.optimality), 'status': int(result.status)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/515b23a3c14a'))
    parser.add_argument('--cache', type=Path, default=Path('cache/515b23a3c14a'))
    parser.add_argument('--output', type=Path, default=Path('cache/515b23a3c14a/refined-v4'))
    args = parser.parse_args()
    started = time.time()
    mapping = VisualMap(args.data, args.cache)
    before = statistics(mapping)
    removed, retained = [], []
    for edge, error in zip(mapping.constraints, errors(mapping)):
        if edge[-1] == 'loop' and (error[0] > .15 or error[1] > .3):
            removed.append({'i': edge[0], 'j': edge[1], 'position_error': error[0], 'yaw_error': error[1]})
        else:
            retained.append(edge)
    mapping.constraints = retained
    print('Refine pruning:', len(removed), 'loops removed,', sum(e[-1] == 'loop' for e in retained), 'retained', flush=True)
    result = optimize(mapping)
    mapping._make_route_graph()
    after = statistics(mapping)
    report = {'before': before, 'after': after, 'optimization': result,
              'removed_loops': removed, 'elapsed_seconds': time.time()-started}
    mapping.diagnostics.update(refinement=report, loops=sum(e[-1] == 'loop' for e in retained),
                               cross_loops=sum(mapping.trajectory[e[0]] != mapping.trajectory[e[1]] for e in retained),
                               optimization_cost=result['cost'], optimization_evaluations=result['nfev'])
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/f'visual_map_v{mapping.VERSION}_s{mapping.stride}.pkl'
    saved = {key: getattr(mapping, key) for key in ('signature', 'features', 'codebook', 'database', 'poses', 'graph', 'constraints', 'diagnostics')}
    destination.write_bytes(pickle.dumps(saved, protocol=5))
    (args.output/'refinement-diagnostics.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Refine complete:', json.dumps({k: v for k, v in report.items() if k != 'removed_loops'}), flush=True)
    print('Candidate:', destination, flush=True)


if __name__ == '__main__':
    main()
