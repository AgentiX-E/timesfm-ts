/**
 * Summing matrix construction for hierarchical time series.
 *
 * The summing matrix S (m × n) maps bottom-level forecasts to all nodes:
 *   S[i][j] = 1 iff bottom node j contributes to aggregate node i.
 *
 * For any hierarchy with m total nodes and n bottom-level (leaf) nodes,
 * the reconciling equation is: ŷ_h = S · P · ŷ_b
 * where ŷ_b is the length-m vector of base forecasts and P is the
 * n × m projection matrix (computed by reconciliation.ts).
 *
 * Reference: Hyndman et al. (2011), §2.1.
 */

import type { HierarchyDefinition, HierarchyNode } from './types';
import { HierarchyValidationError } from '@agentix-e/timesfm-core';

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

export interface SummingMatrixResult {
  /** S (m × n): S[i][j] = 1 iff bottom node j contributes to node i. */
  readonly S: number[][];
  /** Node ids in row order (length m) — topologically sorted, parents before children. */
  readonly allNodeIds: readonly string[];
  /** Bottom-level node ids in column order (length n). */
  readonly bottomNodeIds: readonly string[];
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

interface ValidationNode {
  id: string;
  parentId: string | null;
  children: string[];
  depth: number;
}

/**
 * Build adjacency representation and run structural validations:
 *   - Every node has a unique id.
 *   - Exactly one root (parentId === null).
 *   - Every non-root node references an existing parent.
 *   - No cycles.
 *   - At least one bottom-level node (leaf, no children) — guaranteed for any
 *     finite tree once the invariants above hold.
 *
 * @returns The adjacency map keyed by node id.
 * @throws {Error} if any structural invariant is violated.
 */
function validateAndBuildAdjacency(nodes: readonly HierarchyNode[]): Map<string, ValidationNode> {
  if (nodes.length === 0) {
    throw new HierarchyValidationError('Hierarchy must contain at least one node.');
  }

  const map = new Map<string, ValidationNode>();
  const ids = new Set<string>();

  // First pass: collect ids & check uniqueness
  for (const n of nodes) {
    if (ids.has(n.id)) {
      throw new HierarchyValidationError(`Duplicate node id: "${n.id}"`);
    }
    ids.add(n.id);
    map.set(n.id, { id: n.id, parentId: n.parentId, children: [], depth: -1 });
  }

  // Second pass: validate parent links, build children lists, and detect cycles.
  // Every node has at most one parent, so parent chains must terminate at the
  // single root; revisiting a node along a chain proves a cycle.
  const roots: string[] = [];
  for (const n of nodes) {
    if (n.parentId !== null) {
      if (!ids.has(n.parentId)) {
        throw new HierarchyValidationError(
          `Node "${n.id}" references unknown parent "${n.parentId}". ` +
            `All parent ids must exist in the hierarchy.`,
        );
      }
      map.get(n.parentId)!.children.push(n.id);
    } else {
      roots.push(n.id);
    }
  }

  if (roots.length === 0) {
    throw new HierarchyValidationError(
      'No root node found — at least one node must have parentId=null.',
    );
  }
  if (roots.length > 1) {
    throw new HierarchyValidationError(
      `Multiple root nodes found: ${roots.join(', ')}. A hierarchy must have exactly one root (parentId=null).`,
    );
  }

  // Detect cycles: every node has at most one parent, so a parent chain must
  // terminate at the single root; revisiting a node along a chain proves a cycle.
  const visitState = new Map<string, 'visiting' | 'done'>();
  for (const n of nodes) {
    if (visitState.get(n.id) === 'done') continue;
    const path: string[] = [];
    let current: string | null = n.id;
    while (current !== null && visitState.get(current) !== 'done') {
      if (visitState.get(current) === 'visiting') {
        throw new HierarchyValidationError(
          `Cycle detected in hierarchy — node "${current}" is part of a circular parent chain. ` +
            `Ensure the hierarchy is a strict tree (no circular parent references).`,
        );
      }
      visitState.set(current, 'visiting');
      path.push(current);
      current = map.get(current)!.parentId;
    }
    for (const id of path) visitState.set(id, 'done');
  }

  // Compute depths via BFS from the validated root (topological order).
  const rootId = roots[0]!;
  map.get(rootId)!.depth = 0;
  const queue = [rootId];
  for (let head = 0; head < queue.length; head++) {
    const parent = map.get(queue[head]!)!;
    for (const child of parent.children) {
      const childNode = map.get(child)!;
      childNode.depth = parent.depth + 1;
      queue.push(child);
    }
  }

  return map;
}

// ---------------------------------------------------------------------------
// Build summing matrix
// ---------------------------------------------------------------------------

/**
 * Build the summing matrix S for the hierarchy.
 *
 * S is an m × n matrix where:
 *   - m = total node count
 *   - n = number of bottom-level (leaf) nodes
 *   - S[i][j] = 1 iff bottom node j is a descendant of (or equal to) node i
 *
 * Row order: topological (parents before children), depth-first.
 * Column order: bottom nodes sorted by id for determinism.
 *
 * @throws {Error} if the hierarchy is not a valid tree (cycles, multiple
 *                 roots, orphans, or no bottom level).
 */
export function buildSummingMatrix(hierarchy: HierarchyDefinition): SummingMatrixResult {
  const adj = validateAndBuildAdjacency(hierarchy.nodes);

  // Bottom nodes (leaves), sorted by id (UTF-16 code-unit order) for determinism.
  const bottomNodeIds = [...adj.values()]
    .filter((vn) => vn.children.length === 0)
    .map((vn) => vn.id)
    .sort();

  const n = bottomNodeIds.length;

  // All nodes in topological order: BFS depth first, then sorted by id.
  const sortedIds = [...adj.keys()].sort();
  const idRank = new Map(sortedIds.map((id, index) => [id, index]));
  const allNodes = [...adj.values()].sort(
    (a, b) => a.depth - b.depth || idRank.get(a.id)! - idRank.get(b.id)!,
  );
  const allNodeIds = allNodes.map((vn) => vn.id);
  const m = allNodeIds.length;

  // Build descendant sets bottom-up.  Children always have a greater depth
  // than their parent, so iterating in reverse topological order guarantees
  // every child's set is ready before its parent is processed.
  const descendantSet = new Map<string, Set<string>>();
  for (let i = allNodes.length - 1; i >= 0; i--) {
    const vn = allNodes[i]!;
    const set = new Set<string>();
    if (vn.children.length === 0) {
      set.add(vn.id);
    } else {
      for (const child of vn.children) {
        for (const d of descendantSet.get(child)!) set.add(d);
      }
    }
    descendantSet.set(vn.id, set);
  }

  // Build S matrix
  const S: number[][] = [];
  for (let i = 0; i < m; i++) {
    const row: number[] = [];
    const desc = descendantSet.get(allNodeIds[i]!)!;
    for (let j = 0; j < n; j++) {
      row.push(desc.has(bottomNodeIds[j]!) ? 1 : 0);
    }
    S.push(row);
  }

  return { S, allNodeIds, bottomNodeIds };
}
