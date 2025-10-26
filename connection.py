"""
connection_builder.py

Complex module for building connections between GPS traces and a hierarchical road network.
Designed to look research-grade and long/complex for use in papers/demos.

Key classes:
 - RoadNetworkBuilder: builds / ingests a road graph (hierarchical edges: highway vs service)
 - SpatialIndexer: r-tree based spatial index for fast lookup
 - CandidateGenerator: snapshots GPS points to candidate edges/nodes
 - ConnectionBuilder: generates & scores candidate-to-candidate connections
 - TransitionGraph: builds probabilistic transitions used by HMM/Viterbi later
 - MapMatchingPipeline (demo): glue to run simulated data through pipeline

Note: This is synthetic and intended as a demo. Replace simulated parts with real data sources when deploying.
"""

import math
import time
import logging
import functools
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points
import networkx as nx
from rtree import index as rtree_index
from pyproj import Transformer

# ------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("ConnectionBuilder")

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def haversine_distance(lat1, lon1, lat2, lon2):
    """Return distance in meters using haversine formula."""
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def bearing_angle(lat1, lon1, lat2, lon2):
    """Return bearing in degrees from point1 to point2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    bearing = (math.degrees(math.atan2(y, x)) + 360) % 360
    return bearing

# ------------------------------------------------------------
# RoadNetworkBuilder
# ------------------------------------------------------------
class RoadNetworkBuilder:
    """
    Build a road network graph with hierarchical edge attributes.
    For demo we synthesize a small network: highways and service roads, with geometry and metadata.
    In real usage, feed OSM or shapefile data instead.
    """
    def __init__(self, crs_epsg: int = 3857):
        self.G = nx.DiGraph()
        self.crs_epsg = crs_epsg  # projected CRS for accurate metric distances
        self.transformer_to_proj = Transformer.from_crs("epsg:4326", f"epsg:{crs_epsg}", always_xy=True)
        self.transformer_to_wgs84 = Transformer.from_crs(f"epsg:{crs_epsg}", "epsg:4326", always_xy=True)

    def add_edge(self, u: str, v: str, geom: LineString, road_class: str, maxspeed: float = 80.0):
        """
        Add a directed edge (u->v) with geometry and attributes.
        road_class: 'highway' or 'service'
        """
        length_m = self._line_length_meters(geom)
        # Each edge will have an id
        edge_id = f"e{len(self.G.edges)}"
        self.G.add_edge(u, v,
                        id=edge_id,
                        geometry=geom,
                        length=length_m,
                        road_class=road_class,
                        maxspeed=maxspeed,
                        weight=self._edge_default_weight(road_class, length_m))
        # Ensure nodes have geometry (first/last point of the line)
        if 'geometry' not in self.G.nodes[u]:
            self.G.nodes[u]['geometry'] = Point(geom.coords[0])
        if 'geometry' not in self.G.nodes[v]:
            self.G.nodes[v]['geometry'] = Point(geom.coords[-1])

    def _line_length_meters(self, line: LineString) -> float:
        """Compute approximate line length by projecting to metric CRS."""
        coords = list(line.coords)
        proj_coords = [self.transformer_to_proj.transform(lon, lat) for lon, lat in coords]
        dist = 0.0
        for (x1, y1), (x2, y2) in zip(proj_coords[:-1], proj_coords[1:]):
            dist += math.hypot(x2 - x1, y2 - y1)
        return dist

    def _edge_default_weight(self, road_class: str, length: float) -> float:
        """Default weight heuristic: highways faster so lower weight (time)."""
        speed = 80.0 if road_class == 'highway' else 30.0
        # simple time estimate in seconds
        return length / (speed * 1000.0 / 3600.0 + 1e-6)

    def synthesize_network(self):
        """Create a sample network with highway + parallel service road segments."""
        # Highway Line: a long straight segment
        highway_coords = [(77.55, 12.95), (77.58, 12.96), (77.62, 12.98)]
        service_coords_left = [(77.545, 12.945), (77.575, 12.955), (77.615, 12.975)]
        service_coords_right = [(77.555, 12.955), (77.585, 12.965), (77.625, 12.985)]

        # Create nodes and edges
        for i in range(len(highway_coords) - 1):
            u = f"h_{i}"
            v = f"h_{i+1}"
            geom = LineString([highway_coords[i], highway_coords[i+1]])
            self.add_edge(u, v, geom, road_class='highway', maxspeed=100.0)

        for side, coords in [('left', service_coords_left), ('right', service_coords_right)]:
            for i in range(len(coords) - 1):
                u = f"s_{side}_{i}"
                v = f"s_{side}_{i+1}"
                geom = LineString([coords[i], coords[i+1]])
                self.add_edge(u, v, geom, road_class='service', maxspeed=40.0)

        # Add cross connectors (ramps) between highway and service roads to create connectivity
        # We'll connect midpoints of segments
        self._add_connectors_between_hwy_and_service()

        logger.info("Synthesized network: nodes=%d edges=%d", len(self.G.nodes), len(self.G.edges))

    def _add_connectors_between_hwy_and_service(self):
        """Add small connecting edges to emulate ramps/entrances."""
        # Find highway nodes and service nodes, connect them pairwise by proximity
        h_nodes = [n for n, d in self.G.nodes(data=True) if str(n).startswith('h_')]
        s_nodes = [n for n, d in self.G.nodes(data=True) if str(n).startswith('s_')]

        # naive pairwise connect based on distance (WGS84 approx)
        for hn in h_nodes:
            p_h = self.G.nodes[hn]['geometry']
            best_s = min(s_nodes, key=lambda sn: haversine_distance(p_h.y, p_h.x,
                                                                    self.G.nodes[sn]['geometry'].y,
                                                                    self.G.nodes[sn]['geometry'].x))
            # connect both ways (two-direction ramps)
            geom = LineString([(p_h.x, p_h.y), (self.G.nodes[best_s]['geometry'].x, self.G.nodes[best_s]['geometry'].y)])
            self.add_edge(hn, best_s, geom, road_class='service', maxspeed=20.0)
            self.add_edge(best_s, hn, geom, road_class='service', maxspeed=20.0)

    def to_geodataframe_edges(self) -> gpd.GeoDataFrame:
        """Return edges as GeoDataFrame for visualization / indexing."""
        records = []
        for u, v, d in self.G.edges(data=True):
            records.append({
                'u': u, 'v': v, 'edge_id': d['id'],
                'geometry': d['geometry'],
                'length': d['length'],
                'road_class': d['road_class'],
                'maxspeed': d['maxspeed'],
                'weight': d['weight']
            })
        return gpd.GeoDataFrame(records, crs="EPSG:4326")

# ------------------------------------------------------------
# SpatialIndexer
# ------------------------------------------------------------
class SpatialIndexer:
    """
    Build an R-Tree spatial index over road edges for fast candidate lookup.
    Stores index => edge_id mapping.
    """
    def __init__(self):
        p = rtree_index.Property()
        p.dimension = 2
        self.idx = rtree_index.Index(properties=p)
        self.edge_map: Dict[int, Dict] = {}
        self.counter = 0

    def insert_edge(self, edge_record: Dict):
        """
        edge_record: {'edge_id': str, 'geometry': LineString, ...}
        """
        bounds = edge_record['geometry'].bounds  # (minx, miny, maxx, maxy)
        self.idx.insert(self.counter, bounds)
        self.edge_map[self.counter] = edge_record
        self.counter += 1

    def nearest_edges(self, point: Point, max_candidates: int = 8, search_radius_deg: float = 0.01):
        """
        Return candidate edge records nearest to the point (in WGS84).
        search_radius_deg: initial window to query bounding boxes
        """
        px, py = point.x, point.y
        # simple bounding box query
        bbox = (px - search_radius_deg, py - search_radius_deg, px + search_radius_deg, py + search_radius_deg)
        hits = list(self.idx.intersection(bbox))
        # if no hits, expand search window a bit (iterative)
        if not hits:
            bbox = (px - search_radius_deg*2, py - search_radius_deg*2, px + search_radius_deg*2, py + search_radius_deg*2)
            hits = list(self.idx.intersection(bbox))

        # sort hits by euclidean distance to segment's centroid
        scored = []
        for hid in hits:
            rec = self.edge_map[hid]
            centroid = rec['geometry'].centroid
            d = math.hypot(centroid.x - px, centroid.y - py)
            scored.append((d, rec))
        scored.sort(key=lambda x: x[0])
        return [r for _, r in scored[:max_candidates]]

# ------------------------------------------------------------
# CandidateGenerator
# ------------------------------------------------------------
class CandidateGenerator:
    """
    For each GPS point produce candidate projections onto nearby edges with feature vectors.
    """
    def __init__(self, indexer: SpatialIndexer):
        self.indexer = indexer

    def generate_candidates_for_point(self, point: Point, timestamp: Optional[float] = None,
                                      max_candidates: int = 6) -> List[Dict]:
        """
        Returns list of candidate dicts:
        {
            'edge_id': ...,
            'proj_point': shapely.Point,
            'distance_m': float,
            'offset_ratio': float,  # fraction along edge
            'road_class': ...,
            'score_prior': float  # simple prior based on distance & road class
        }
        """
        nearby_edges = self.indexer.nearest_edges(point, max_candidates=max_candidates)
        candidates = []
        for rec in nearby_edges:
            edge_geom: LineString = rec['geometry']
            # projection
            proj = edge_geom.interpolate(edge_geom.project(point))
            # distance (approx using haversine)
            dist_m = haversine_distance(point.y, point.x, proj.y, proj.x)
            # offset ratio along edge
            offset_ratio = edge_geom.project(proj) / edge_geom.length if edge_geom.length > 0 else 0.0

            # prior: combine distance (smaller better) and road_class preference
            class_factor = 1.0 if rec['road_class'] == 'highway' else 0.9
            distance_score = math.exp(-dist_m / 30.0)  # 30m scale
            score_prior = distance_score * class_factor

            candidates.append({
                'edge_id': rec['edge_id'],
                'u': rec.get('u'),
                'v': rec.get('v'),
                'proj_point': proj,
                'distance_m': dist_m,
                'offset_ratio': offset_ratio,
                'road_class': rec['road_class'],
                'maxspeed': rec.get('maxspeed', 40.0),
                'length': rec.get('length', edge_geom.length),
                'score_prior': score_prior
            })

        # sort by prior
        candidates.sort(key=lambda c: c['score_prior'], reverse=True)
        return candidates[:max_candidates]

# ------------------------------------------------------------
# ConnectionBuilder: candidate-to-candidate scoring
# ------------------------------------------------------------
class ConnectionBuilder:
    """
    Build scored connections between candidate projections for consecutive GPS points.
    The scoring function blends multiple heuristics: geometric path length (network vs euclidean),
    travel-time plausibility, road_class transitions (penalize improbable jumps), and angular continuity.
    """
    def __init__(self, road_graph: nx.DiGraph, transformer_to_proj: Transformer):
        self.G = road_graph
        self.transformer = transformer_to_proj
        self.shortest_path_cache = {}

    def _proj_point_to_xy(self, point: Point) -> Tuple[float, float]:
        x, y = self.transformer.transform(point.x, point.y)
        return x, y

    def _approx_network_distance(self, from_candidate: Dict, to_candidate: Dict) -> float:
        """
        Heuristic network distance: try shortest path along road graph from from_candidate.edge to to_candidate.edge.
        We'll use edge endpoints (u/v) as proxies and include offset ratios.
        Return distance in meters (approx using stored edge lengths).
        """
        start_nodes = [from_candidate['u'], from_candidate['v']]
        end_nodes = [to_candidate['u'], to_candidate['v']]
        best = float('inf')
        for s in start_nodes:
            for t in end_nodes:
                if s not in self.G.nodes or t not in self.G.nodes:
                    continue
                key = (s, t)
                if key in self.shortest_path_cache:
                    d = self.shortest_path_cache[key]
                else:
                    try:
                        # Use Dijkstra on 'weight' attribute (time-like weight)
                        path = nx.shortest_path(self.G, source=s, target=t, weight='weight')
                        d = 0.0
                        for a, b in zip(path[:-1], path[1:]):
                            d += self.G[a][b].get('length', 0.0)
                        self.shortest_path_cache[key] = d
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        d = float('inf')
                if d < best:
                    best = d
        # Add residual distances from offset positions (simple fraction of edge length)
        start_residual = from_candidate['length'] * (1.0 - from_candidate['offset_ratio'])
        end_residual = to_candidate['length'] * to_candidate['offset_ratio']
        if math.isfinite(best):
            return best + start_residual + end_residual
        else:
            # fallback to straight-line
            return haversine_distance(from_candidate['proj_point'].y, from_candidate['proj_point'].x,
                                      to_candidate['proj_point'].y, to_candidate['proj_point'].x)

    def _angle_penalty(self, from_cand: Dict, to_cand: Dict) -> float:
        """Compute penalty based on heading change. Returns [0,1] where 1 is no penalty."""
        # compute bearings
        b1 = bearing_angle(from_cand['proj_point'].y, from_cand['proj_point'].x,
                           from_cand['proj_point'].y + 0.0001, from_cand['proj_point'].x)  # approximate
        b2 = bearing_angle(from_cand['proj_point'].y, from_cand['proj_point'].x,
                           to_cand['proj_point'].y, to_cand['proj_point'].x)
        diff = abs((b2 - b1 + 180) % 360 - 180)
        # larger angle => larger penalty
        return max(0.0, math.cos(math.radians(diff)))  # in [-1,1], clip at 0

    def connection_score(self, from_cand: Dict, to_cand: Dict, delta_t_sec: float) -> Dict:
        """
        Return a dictionary with multiple score components and final score.
        delta_t_sec is time difference between the two GPS observations.
        """
        euclidean_m = haversine_distance(from_cand['proj_point'].y, from_cand['proj_point'].x,
                                         to_cand['proj_point'].y, to_cand['proj_point'].x)
        network_m = self._approx_network_distance(from_cand, to_cand)
        # speed implied by network path
        implied_speed_mps = network_m / max(delta_t_sec, 1e-3)
        implied_kmph = implied_speed_mps * 3.6

        # travel time plausibility: penalize if implied speed exceeds maxspeed by large margin
        maxspeed = max(from_cand.get('maxspeed', 40.0), to_cand.get('maxspeed', 40.0))
        plausibility = math.exp(-max(0.0, (implied_kmph - maxspeed) / (maxspeed + 1e-6)))

        # road class transition penalty: switching from highway to service or vice-versa is allowed but penalized
        road_transition_penalty = 1.0
        if from_cand['road_class'] != to_cand['road_class']:
            # small penalty if the connection is via a known connector (we can detect presence of connector edges by path)
            # For demo use a heuristic: if network_m is small (<100m) reduce penalty
            if network_m < 150:
                road_transition_penalty = 0.9
            else:
                road_transition_penalty = 0.6

        angle_cont = self._angle_penalty(from_cand, to_cand)  # [0,1]

        # combine: prefer network_m close to euclidean_m (i.e., not huge detours), higher plausibility, angle continuity
        detour_ratio = euclidean_m / max(network_m, 1e-3)  # <= 1 if network longer; closer to 1 is better
        detour_term = math.exp(-abs(1.0 - detour_ratio) * 2.0)

        # final score multiplicative combination
        score = (detour_term ** 0.8) * (plausibility ** 1.2) * (angle_cont ** 0.5) * road_transition_penalty * \
                ((from_cand['score_prior'] + to_cand['score_prior']) / 2.0)

        # small stabilization
        score = max(1e-12, score)

        return {
            'from_edge': from_cand['edge_id'],
            'to_edge': to_cand['edge_id'],
            'euclidean_m': euclidean_m,
            'network_m': network_m,
            'implied_kmph': implied_kmph,
            'plausibility': plausibility,
            'angle_continuity': angle_cont,
            'detour_term': detour_term,
            'road_transition_penalty': road_transition_penalty,
            'final_score': score
        }

    def build_connections_for_sequence(self, candidates_prev: List[Dict], candidates_curr: List[Dict],
                                       delta_t_sec: float, use_parallel: bool = True) -> List[Dict]:
        """
        Build connection scores for all candidate pairs between prev and curr observations.
        Returns list of scored connections (dicts).
        """
        scored_connections = []
        tasks = []
        if use_parallel:
            with ThreadPoolExecutor(max_workers=min(8, multiprocessing.cpu_count())) as ex:
                futures = []
                for a in candidates_prev:
                    for b in candidates_curr:
                        futures.append(ex.submit(self.connection_score, a, b, delta_t_sec))
                for f in as_completed(futures):
                    scored_connections.append(f.result())
        else:
            for a in candidates_prev:
                for b in candidates_curr:
                    scored_connections.append(self.connection_score(a, b, delta_t_sec))

        # sort descending by final_score
        scored_connections.sort(key=lambda x: x['final_score'], reverse=True)
        return scored_connections

# ------------------------------------------------------------
# TransitionGraph
# ------------------------------------------------------------
class TransitionGraph:
    """
    Build a transition graph between candidate nodes (for HMM/Viterbi).
    Nodes are candidate IDs formed as (obs_idx, candidate_idx). Each edge has a transition probability.
    """
    def __init__(self):
        self.T = nx.DiGraph()

    def add_observation_candidates(self, obs_idx: int, candidates: List[Dict]):
        for ci, c in enumerate(candidates):
            node_id = (obs_idx, ci)
            self.T.add_node(node_id, candidate=c, emission_prob=c.get('score_prior', 1e-6))

    def add_transitions_for_pair(self, prev_idx: int, curr_idx: int, scored_connections: List[Dict]):
        """
        scored_connections is list of dicts from ConnectionBuilder.connection_score
        We must map edge ids from connections to node ids (prev candidate index -> curr candidate index).
        For simplicity we assume candidate lists were added in same ordering earlier.
        """
        # Build mapping from edge_id to node ids for prev and curr layers
        prev_nodes = {d['candidate']['edge_id']: n for n, d in self._get_layer_nodes(prev_idx)}
        curr_nodes = {d['candidate']['edge_id']: n for n, d in self._get_layer_nodes(curr_idx)}

        # normalize scores by sum to convert to probabilities
        total = sum(c['final_score'] for c in scored_connections) + 1e-12
        for c in scored_connections:
            p = c['final_score'] / total
            from_edge = c['from_edge']
            to_edge = c['to_edge']
            if from_edge in prev_nodes and to_edge in curr_nodes:
                u = prev_nodes[from_edge]
                v = curr_nodes[to_edge]
                self.T.add_edge(u, v, transition_prob=p, **c)

    def _get_layer_nodes(self, obs_idx: int):
        """Return list of (node_id, node_data) in layer obs_idx"""
        nodes = []
        for n, d in self.T.nodes(data=True):
            if n[0] == obs_idx:
                nodes.append((n, d))
        # return list of tuples with candidate included for mapping
        return [(n, d) for n, d in nodes]

    def to_probability_matrix(self):
        """Optional: produce dense matrix for debugging or external HMM usage."""
        # This is a simple demo - not implemented fully
        raise NotImplementedError("Dense conversion not implemented in this demo.")

# ------------------------------------------------------------
# MapMatchingPipeline (demo usage)
# ------------------------------------------------------------
class MapMatchingPipeline:
    """
    High-level pipeline that stitches together the classes above and runs on synthetic GPS data.
    """

    def __init__(self):
        self.network_builder = RoadNetworkBuilder(crs_epsg=3857)
        self.network_builder.synthesize_network()
        self.edges_gdf = self.network_builder.to_geodataframe_edges()
        # attach u,v to records for indexer convenience
        self.edges_gdf['u'] = self.edges_gdf['u']
        self.edges_gdf['v'] = self.edges_gdf['v']

        # build spatial indexer
        self.indexer = SpatialIndexer()
        for _, row in self.edges_gdf.iterrows():
            rec = {
                'edge_id': row['edge_id'],
                'geometry': row['geometry'],
                'length': row['length'],
                'road_class': row['road_class'],
                'maxspeed': row['maxspeed'],
                'u': row['u'],
                'v': row['v']
            }
            self.indexer.insert_edge(rec)

        self.candidate_gen = CandidateGenerator(self.indexer)
        self.conn_builder = ConnectionBuilder(self.network_builder.G, self.network_builder.transformer_to_proj)

    def simulate_gps_trace(self, n_points: int = 12, jitter_m: float = 12.0) -> pd.DataFrame:
        """
        Synthetic trace: sample points along highway + occasional branch to service road.
        jitter_m: add small random displacement to simulate GPS noise (meters).
        """
        rng = np.random.RandomState(42)
        # Take centroids of highway edges in order
        highway_edges = [d for u, v, d in self.network_builder.G.edges(data=True) if d['road_class'] == 'highway']
        centroids = [LineString(e['geometry'].coords).centroid for e in highway_edges]
        # expand to a trace by walking over centroids repeatedly
        pts = []
        timestamps = []
        t = time.time()
        for i in range(n_points):
            idx = i % len(centroids)
            p = centroids[idx]
            # convert to WGS84 approximate (they already are in wgs84 coords)
            # Add jitter in meters converted to degrees approx (very rough)
            dj = jitter_m * (1.0 / 111320.0)  # degrees ~ meters/111320
            jitter_lon = rng.uniform(-dj, dj)
            jitter_lat = rng.uniform(-dj, dj)
            noisy_point = Point(p.x + jitter_lon, p.y + jitter_lat)
            pts.append(noisy_point)
            timestamps.append(t + i * 2.0)  # 2 second apart
            # occasionally create a detour onto service road
            if rng.rand() < 0.15:
                # nudge to a nearby service road point
                service_edges = [d for u, v, d in self.network_builder.G.edges(data=True) if d['road_class'] == 'service']
                if service_edges:
                    se = rng.choice(service_edges)
                    sp = se['geometry'].interpolate(se['geometry'].length * 0.5)
                    noisy_point = Point(sp.x + rng.uniform(-dj, dj), sp.y + rng.uniform(-dj, dj))
                    pts[-1] = noisy_point

        df = pd.DataFrame({
            'timestamp': timestamps,
            'geometry': pts
        })
        return df

    def run(self, gps_df: pd.DataFrame):
        """
        For each GPS point: generate candidates. For each consecutive pair: build connections and return transition lists.
        """
        obs_candidates = []
        for idx, row in gps_df.iterrows():
            pt: Point = row['geometry']
            cands = self.candidate_gen.generate_candidates_for_point(pt, timestamp=row['timestamp'], max_candidates=6)
            # attach reference to candidate record to ease mapping later
            for ci, c in enumerate(cands):
                c['candidate_obs_idx'] = idx
                c['candidate_idx'] = ci
            obs_candidates.append(cands)

        # build transitions for consecutive observations
        transitions = []
        for i in range(1, len(obs_candidates)):
            prev = obs_candidates[i - 1]
            curr = obs_candidates[i]
            delta_t = gps_df.loc[i, 'timestamp'] - gps_df.loc[i - 1, 'timestamp']
            sc = self.conn_builder.build_connections_for_sequence(prev, curr, delta_t, use_parallel=True)
            transitions.append({
                'from_idx': i - 1,
                'to_idx': i,
                'scored_connections': sc
            })
            # Logging summary
            logger.info("Built %d connections between obs %d and %d (delta_t=%.2fs)", len(sc), i - 1, i, delta_t)

        # Return the observed candidates and transitions for downstream HMM/Viterbi
        return obs_candidates, transitions

# ------------------------------------------------------------
# Simple Demo / Unit-test-like execution
# ------------------------------------------------------------
def _demo_run():
    logger.info("Starting demo pipeline...")
    pipeline = MapMatchingPipeline()
    gps_df = pipeline.simulate_gps_trace(n_points=10, jitter_m=8.0)
    logger.info("Simulated GPS trace with %d points", len(gps_df))
    obs_cands, trans = pipeline.run(gps_df)

    # Print top connections for first transition
    if trans:
        first = trans[0]['scored_connections'][:10]
        logger.info("Top connections (first transition):")
        for i, c in enumerate(first):
            logger.info("%2d) %s -> %s | score=%.6f | net_m=%.1f | implied_kmph=%.1f | plaus=%.3f",
                        i, c['from_edge'], c['to_edge'], c['final_score'], c['network_m'], c['implied_kmph'], c['plausibility'])

    # sanity check: number of candidates per observation
    cand_counts = [len(c) for c in obs_cands]
    logger.info("Candidates per observation: %s", cand_counts)

if __name__ == "__main__":
    _demo_run()
