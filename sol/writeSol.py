#!/usr/bin/env python3
"""
EE5333 End-Semester Project - Detailed Router
"""

import bisect
import heapq
import time
from collections import defaultdict
import LEFDEFParser
from LEFDEFParser import Rect

skip_cells = {
    "sky130_fd_sc_hd__decap_3","sky130_fd_sc_hd__decap_4",
    "sky130_fd_sc_hd__decap_6","sky130_fd_sc_hd__decap_8",
    "sky130_fd_sc_hd__decap_12","sky130_fd_sc_hd__fill_1",
    "sky130_fd_sc_hd__fill_2","sky130_fd_sc_hd__fill_4",
    "sky130_fd_sc_hd__fill_8",
    "sky130_fd_sc_hd__lpflow_decapkapwr_3","sky130_fd_sc_hd__lpflow_decapkapwr_4",
    "sky130_fd_sc_hd__lpflow_decapkapwr_6","sky130_fd_sc_hd__lpflow_decapkapwr_8",
    "sky130_fd_sc_hd__lpflow_decapkapwr_12",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_hl_isowell_tap_1",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_hl_isowell_tap_2",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_hl_isowell_tap_4",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_isowell_tap_1",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_isowell_tap_2",
    "sky130_fd_sc_hd__lpflow_lsbuf_lh_isowell_tap_4",
    "sky130_fd_sc_hd__tap_1","sky130_fd_sc_hd__tap_2",
    "sky130_fd_sc_hd__tapvgnd2_1","sky130_fd_sc_hd__tapvgnd_1",
    "sky130_fd_sc_hd__tapvpwrvgnd_1","sky130_ef_sc_hd__decap_12",
}

skip_nets = {'clk', 'VPWR', 'VGND'}

all_layers  = ['li1','met1','met2','met3','met4','met5']
layer_order = {l: i for i, l in enumerate(all_layers)}

layer_dir = {
    'li1':'V','met1':'H','met2':'V',
    'met3':'H','met4':'V','met5':'H',
}

wire_width = {
    'li1':170, 'met1':140, 'met2':140,
    'met3':300, 'met4':300, 'met5':1600,
}

wire_spacing = {
    'li1':170, 'met1':140, 'met2':140,
    'met3':300, 'met4':300, 'met5':1600,
}

# cost tuning
via_cost   = 200  
crowded_penalty = 500   
blocked_penalty = 9999  
guide_bonus     = 50    


# -----------------------------------------------------------------------
# read .guide file
# -----------------------------------------------------------------------

def read_guides(fname):
    guides = {}
    with open(fname) as f:
        lines = [l.strip() for l in f if l.strip()]
    i = 0
    while i < len(lines):
        net = lines[i]; i += 1
        if i >= len(lines) or lines[i] != '(':
            continue
        i += 1
        boxes = []
        while i < len(lines) and lines[i] != ')':
            tok = lines[i].split()
            if len(tok) == 5:
                x1,y1,x2,y2 = int(tok[0]),int(tok[1]),int(tok[2]),int(tok[3])
                boxes.append((min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2),tok[4]))
            i += 1
        i += 1
        guides[net] = boxes
    return guides


# -----------------------------------------------------------------------
# Track grid  - snaps coordinates onto legal track positions
# -----------------------------------------------------------------------

class TrackGrid:
    def __init__(self, deff):
        self.pref_tracks  = {}   # preferred direction tracks (e.g. X coords for vertical layers)
        self.cross_tracks = {}   # crossover direction tracks
        raw = deff.tracks()
        for layer, grids in raw.items():
            if layer not in layer_order:
                continue
            xs, ys = set(), set()
            for g in grids:
                vals = [g.x + k*g.step for k in range(g.num)]
                (xs if g.orient=='X' else ys).update(vals)
            going_vertical = (layer_dir.get(layer,'V') == 'V')
            self.pref_tracks[layer]  = sorted(xs if going_vertical else ys)
            self.cross_tracks[layer] = sorted(ys if going_vertical else xs)

    def pref(self, layer):   return self.pref_tracks.get(layer, [])
    def cross(self, layer):  return self.cross_tracks.get(layer, [])

    @staticmethod
    def _nearest(val, arr):
        if not arr: return val
        i = bisect.bisect_left(arr, val)
        if i == 0:          return arr[0]
        if i >= len(arr):   return arr[-1]
        return arr[i] if abs(arr[i]-val) <= abs(arr[i-1]-val) else arr[i-1]

    def snap_pref(self, val, layer):  return self._nearest(val, self.pref_tracks.get(layer,[]))
    def snap_cross(self, val, layer): return self._nearest(val, self.cross_tracks.get(layer,[]))

    def pref_between(self, layer, lo, hi):
        arr = self.pref_tracks.get(layer, [])
        return arr[bisect.bisect_left(arr,lo) : bisect.bisect_right(arr,hi)]

    def cross_between(self, layer, lo, hi):
        arr = self.cross_tracks.get(layer, [])
        return arr[bisect.bisect_left(arr,lo) : bisect.bisect_right(arr,hi)] 


# -----------------------------------------------------------------------
# Occupancy map - remembers which tracks are already used
# -----------------------------------------------------------------------

class UsedTracks:
    def __init__(self):
        self.segs   = defaultdict(list)   # (layer, fixed_coord) -> list of (lo, hi, net)
        self.coords = defaultdict(list)   # layer -> sorted list of used fixed_coords

    def mark(self, layer, fixed, lo, hi, net):
        lo, hi = min(lo,hi), max(lo,hi)
        self.segs[(layer, fixed)].append((lo, hi, net))
        if fixed not in self.coords[layer]:
            bisect.insort(self.coords[layer], fixed)

    def is_clear(self, layer, fixed, lo, hi, net):
        lo, hi = min(lo,hi), max(lo,hi)
        sp  = wire_spacing.get(layer, 140)
        w   = wire_width.get(layer, 140)
        min_gap = sp + w   # center-to-center minimum

        lo_i = bisect.bisect_left(self.coords[layer],  fixed - min_gap)
        hi_i = bisect.bisect_right(self.coords[layer], fixed + min_gap)

        for other in self.coords[layer][lo_i:hi_i]:
            for s, e, other_net in self.segs[(layer, other)]:
                if other_net == net:
                    continue
                if lo - sp < e and hi + sp > s:
                    return False
        return True


# -----------------------------------------------------------------------
# Obstruction store - cell blockages
# -----------------------------------------------------------------------

class Obstacles:
    def __init__(self):
        self.rects = defaultdict(list)

    def add(self, layer, x1, y1, x2, y2):
        self.rects[layer].append((min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2)))

    def finalize(self):
        for layer in self.rects:
            self.rects[layer].sort()

    def hits(self, layer, wx1, wy1, wx2, wy2):
        sp = wire_spacing.get(layer, 140)
        bx1=wx1-sp; bx2=wx2+sp; by1=wy1-sp; by2=wy2+sp
        rects = self.rects.get(layer, [])
        start = max(0, bisect.bisect_left(rects, (bx1,)) - 1)
        for i in range(start, len(rects)):
            rx1,ry1,rx2,ry2 = rects[i]
            if rx1 > bx2: break
            if bx2>rx1 and bx1<rx2 and by2>ry1 and by1<ry2:
                return True
        return False

    def trim_vertical(self, layer, xc, hw, y0, y1):
        """shrink a vertical stub range so it clears all obstructions"""
        sp   = wire_spacing.get(layer, 140)
        bx1  = xc-hw-sp; bx2 = xc+hw+sp
        rects = self.rects.get(layer, [])
        start = max(0, bisect.bisect_left(rects, (bx1,)) - 1)
        new0, new1 = y0, y1
        for i in range(start, len(rects)):
            rx1,ry1,rx2,ry2 = rects[i]
            if rx1 > bx2: break
            if not (bx2 > rx1 and bx1 < rx2):
                continue
            excl0 = ry1 - sp
            excl1 = ry2 + sp
            if ry2 <= new0:
                new0 = max(new0, excl1)
            elif ry1 >= new1:
                new1 = min(new1, excl0)
            else:
                below = excl0 - new0
                above = new1  - excl1
                if above >= below:
                    new0 = max(new0, excl1)
                else:
                    new1 = min(new1, excl0)
        return new0, new1

    def trim_horizontal(self, layer, yc, hw, x0, x1):
        """shrink a horizontal stub range so it clears all obstructions"""
        sp   = wire_spacing.get(layer, 140)
        by1  = yc-hw-sp; by2 = yc+hw+sp
        rects = self.rects.get(layer, [])
        start = max(0, bisect.bisect_left(rects, (x0 - sp,)) - 1)
        new0, new1 = x0, x1
        for i in range(start, len(rects)):
            rx1,ry1,rx2,ry2 = rects[i]
            if rx1 > x1 + sp: break
            if not (by2 > ry1 and by1 < ry2):
                continue
            excl0 = rx1 - sp
            excl1 = rx2 + sp
            if rx2 <= new0:
                new0 = max(new0, excl1)
            elif rx1 >= new1:
                new1 = min(new1, excl0)
            else:
                below = excl0 - new0
                above = new1  - excl1
                if above >= below:
                    new0 = max(new0, excl1)
                else:
                    new1 = min(new1, excl0)
        return new0, new1


# -----------------------------------------------------------------------
# Pin shapes
# -----------------------------------------------------------------------

def collect_pin_shapes(deff, lef_dict):
    
    cell_pins = {}
    for comp in deff.components():
        if comp.macro() in skip_cells: continue
        macro = lef_dict.get(comp.macro())
        if not macro: continue
        orig = comp.location()
        for p in macro.pins():
            sh = {}
            for port in p.ports():
                for layer, rects in port.items():
                    if layer not in layer_order: continue
                    sh.setdefault(layer, [])
                    for v in rects:
                        r = Rect(v.ll.x,v.ll.y,v.ur.x,v.ur.y)
                        r.transform(comp.orient(), orig, macro.xdim(), macro.ydim())
                        sh[layer].append(r)
            cell_pins[(comp.name(), p.name())] = sh

    boundary_pins = {}
    for p in deff.pins():
        sh = {}
        for port in p.ports():
            for layer, rects in port.items():
                if layer not in layer_order: continue
                sh.setdefault(layer, [])
                for r in rects:
                    sh[layer].append(Rect(r.ll.x,r.ll.y,r.ur.x,r.ur.y))
        boundary_pins[p.name()] = sh

    return cell_pins, boundary_pins


# -----------------------------------------------------------------------
# Access points  (where the router can connect to a pin)
# -----------------------------------------------------------------------

class AccessPt:
    __slots__ = ('stubs','rx','ry')
    def __init__(self, stubs, rx, ry):
        self.stubs = stubs
        self.rx    = rx
        self.ry    = ry


def ap_from_li1(r, tgrid, obst, occ, net):
    hw_li1  = wire_width['li1']  // 2
    hw_met1 = wire_width['met1'] // 2
    cx = (r.ll.x + r.ur.x) // 2
    cy = (r.ll.y + r.ur.y) // 2

    x = tgrid.snap_pref(cx, 'li1')
    sy0 = r.ll.y
    sy1 = r.ur.y

    if obst:
        sy0, sy1 = obst.trim_vertical('li1', x, hw_li1, sy0, sy1)

    cands = tgrid.cross_between('li1', sy0, sy1)
    best_y = tgrid.snap_cross(cy, 'li1')
    if cands:
        def score(y):
            pen = 0 if (occ is None or occ.is_clear('met1', y, x-hw_li1, x+hw_li1, net)) else 1000
            return abs(y - cy) + pen
        best_y = min(cands, key=score)
    sy0 = min(sy0, best_y - hw_met1)
    sy1 = max(sy1, best_y + hw_met1)

    li1_rect  = ('li1',  x-hw_li1,  sy0, x+hw_li1,  sy1)
    met1_rect = ('met1', x-hw_li1,  best_y-hw_met1, x+hw_li1,  best_y+hw_met1)
    return AccessPt([li1_rect, met1_rect], x, best_y)


def ap_from_met1(r, tgrid, obst=None):
    hw = wire_width['met1'] // 2
    cx = (r.ll.x + r.ur.x) // 2
    cy = (r.ll.y + r.ur.y) // 2
    y  = tgrid.snap_pref(cy, 'met1')
    x  = tgrid.snap_cross(cx, 'met1')
    x0 = min(r.ll.x, x - hw)
    x1 = max(r.ur.x, x + hw)
    if obst:
        t0, t1 = obst.trim_horizontal('met1', y, hw, x0, x1)
        if t0 <= r.ll.x and t1 >= r.ur.x:
            x0, x1 = t0, t1
    stub = ('met1', x0, y-hw, x1, y+hw)
    return AccessPt([stub], x, y)


def ap_from_met2(r, tgrid, obst=None):
    hw2 = wire_width['met2']  // 2
    hw1 = wire_width['met1']  // 2
    cx  = (r.ll.x + r.ur.x) // 2
    cy  = (r.ll.y + r.ur.y) // 2
    x   = tgrid.snap_pref(cx, 'met2')
    y   = tgrid.snap_cross(cy, 'met2')
    y0  = min(r.ll.y, y - hw1)
    y1  = max(r.ur.y, y + hw1)
    if obst:
        t0, t1 = obst.trim_vertical('met2', x, hw2, y0, y1)
        if t0 <= r.ll.y and t1 >= r.ur.y:
            y0, y1 = t0, t1
    met2_stub = ('met2', x-hw2, y0,    x+hw2, y1)
    met1_stub = ('met1', x-hw1, y-hw1, x+hw1, y+hw1)
    return AccessPt([met2_stub, met1_stub], x, y)


def ap_from_met3(r, tgrid, obst=None):
    hw3 = wire_width['met3']  // 2
    hw2 = wire_width['met2']  // 2
    hw1 = wire_width['met1']  // 2
    cx  = (r.ll.x + r.ur.x) // 2
    cy  = (r.ll.y + r.ur.y) // 2
    y3  = tgrid.snap_pref(cy, 'met3')
    x2  = tgrid.snap_cross(cx, 'met3')
    y1  = tgrid.snap_pref(cy, 'met1')
    x0  = min(r.ll.x, x2 - hw3)
    x1  = max(r.ur.x, x2 + hw3)
    if obst:
        t0, t1 = obst.trim_horizontal('met3', y3, hw3, x0, x1)
        if t0 <= r.ll.x and t1 >= r.ur.x:
            x0, x1 = t0, t1
    m3 = ('met3', x0, y3-hw3, x1, y3+hw3)
    m2 = ('met2', x2-hw2, min(y1,y3)-hw2, x2+hw2, max(y1,y3)+hw2)
    m1 = ('met1', x2-hw1, y1-hw1, x2+hw1, y1+hw1)
    return AccessPt([m3, m2, m1], x2, y1)


def make_access_pt(shapes, tgrid, obst=None, occ=None, net=None):
    for layer in ['li1','met1','met2','met3']:
        if layer not in shapes or not shapes[layer]:
            continue
        r = shapes[layer][0]
        if layer == 'li1':  return ap_from_li1(r, tgrid, obst, occ, net)
        if layer == 'met1': return ap_from_met1(r, tgrid, obst)
        if layer == 'met2': return ap_from_met2(r, tgrid, obst)
        if layer == 'met3': return ap_from_met3(r, tgrid, obst)
    return None


# -----------------------------------------------------------------------
# Prim's MST to connect all pins with minimum total wire
# -----------------------------------------------------------------------

def build_mst(pts):
    n = len(pts)
    if n <= 1: return []
    INF   = 10**18
    in_tree  = [False]*n
    best_d   = [INF]*n
    parent   = [-1]*n
    best_d[0] = 0
    edges = []
    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: best_d[i])
        in_tree[u] = True
        if parent[u] >= 0:
            edges.append((parent[u], u))
        xu, yu = pts[u][0], pts[u][1]
        for v in range(n):
            if not in_tree[v]:
                d = abs(xu-pts[v][0]) + abs(yu-pts[v][1])
                if d < best_d[v]:
                    best_d[v] = d
                    parent[v] = u
    return edges


# -----------------------------------------------------------------------
# A* two-pin router 
# -----------------------------------------------------------------------

def inside_guide(x, y, guide_by_layer, layer):
    for (gx0,gy0,gx1,gy1) in guide_by_layer.get(layer, []):
        if gx0 <= x <= gx1 and gy0 <= y <= gy1:
            return True
    return False


def seg_cost(layer, fixed, lo, hi, obst, occ, net, guide_by_layer):
    length = abs(hi - lo)
    cost   = length

    hw = wire_width[layer] // 2
    if layer in ('met1','met3'):
        wx0, wy0, wx1, wy1 = lo, fixed-hw, hi, fixed+hw
    else:
        wx0, wy0, wx1, wy1 = fixed-hw, lo, fixed+hw, hi

    if obst and obst.hits(layer, wx0, wy0, wx1, wy1):
        cost += blocked_penalty
    if occ and not occ.is_clear(layer, fixed, lo, hi, net):
        cost += crowded_penalty

    boxes = guide_by_layer.get(layer, [])
    for (gx0,gy0,gx1,gy1) in boxes:
        if layer in ('met1','met3'):
            if gy0 <= fixed <= gy1:
                overlap = max(0, min(hi, gx1) - max(lo, gx0))
                cost   -= guide_bonus * overlap // max(length, 1)
        else:
            if gx0 <= fixed <= gx1:
                overlap = max(0, min(hi, gy1) - max(lo, gy0))
                cost   -= guide_bonus * overlap // max(length, 1)

    return max(cost, 1)


def route_2pin(pt_a, pt_b, tgrid, guides, obst, occ, net):

    hw1 = wire_width['met1'] // 2
    hw2 = wire_width['met2'] // 2

    ax, ay = pt_a.rx, pt_a.ry
    bx, by = pt_b.rx, pt_b.ry

    guide_by_layer = defaultdict(list)
    for (gx0,gy0,gx1,gy1,gl) in guides:
        guide_by_layer[gl].append((gx0,gy0,gx1,gy1))

    margin = max(abs(bx-ax) + abs(by-ay), 1400)
    xl = min(ax,bx)-margin; xr = max(ax,bx)+margin
    yl = min(ay,by)-margin; yr = max(ay,by)+margin

    m2_xs = list(tgrid.pref_between('met2', xl, xr))
    m1_ys = list(tgrid.cross_between('met1', yl, yr))

    if not m2_xs or not m1_ys:
        m2_xs = list(tgrid.pref('met2'))
        m1_ys = list(tgrid.cross('met1'))

    def ensure_val(arr, val):
        idx = bisect.bisect_left(arr, val)
        if idx < len(arr) and arr[idx] == val:
            return arr
        arr.insert(idx, val)
        return arr

    m2_xs = ensure_val(m2_xs, ax)
    m2_xs = ensure_val(m2_xs, bx)
    m1_ys = ensure_val(m1_ys, ay)
    m1_ys = ensure_val(m1_ys, by)

    xi = {x:i for i,x in enumerate(m2_xs)}
    yi = {y:i for i,y in enumerate(m1_ys)}

    start = ('met1', xi[ax], yi[ay])
    end_h = ('met1', xi[bx], yi[by])
    end_v = ('met2', xi[bx], yi[by])

    def h(layer, xidx, yidx):
        return abs(m2_xs[xidx]-bx) + abs(m1_ys[yidx]-by)

    INF = 10**18
    dist    = defaultdict(lambda: INF)
    came    = {}
    dist[start] = 0

    heap = [(h('met1',xi[ax],yi[ay]), h('met1',xi[ax],yi[ay]), 0, start)]
    seen = set()

    def rebuild(state):
        path = []
        while state in came:
            prev = came[state]
            path.append((prev, state))
            state = prev
        path.reverse()
        wires = []
        for (pl,pxi,pyi),(cl,cxi,cyi) in path:
            if pl == cl:
                if pl == 'met1':
                    yc = m1_ys[pyi]
                    x0 = min(m2_xs[pxi],m2_xs[cxi])
                    x1 = max(m2_xs[pxi],m2_xs[cxi])
                    wires.append(('met1', x0, yc-hw1, x1, yc+hw1))
                    occ.mark('met1', yc, x0, x1, net)
                else:
                    xc = m2_xs[pxi]
                    y0 = min(m1_ys[pyi],m1_ys[cyi])
                    y1 = max(m1_ys[pyi],m1_ys[cyi])
                    wires.append(('met2', xc-hw2, y0, xc+hw2, y1))
                    occ.mark('met2', xc, y0, y1, net)
        return wires

    while heap:
        f, hh, g, state = heapq.heappop(heap)
        if state in seen: continue
        seen.add(state)

        if state == end_h or state == end_v:
            return rebuild(state)

        layer, xidx, yidx = state

        if layer == 'met1':
            # move left/right along met1
            for dx in (-1, +1):
                nx = xidx + dx
                if nx < 0 or nx >= len(m2_xs): continue
                ns = ('met1', nx, yidx)
                if ns in seen: continue
                yc = m1_ys[yidx]
                x0 = min(m2_xs[xidx],m2_xs[nx])
                x1 = max(m2_xs[xidx],m2_xs[nx])
                c  = seg_cost('met1', yc, x0, x1, obst, occ, net, guide_by_layer)
                ng = g + c
                if ng < dist[ns]:
                    dist[ns] = ng
                    came[ns] = state
                    nh = h(*ns)
                    heapq.heappush(heap, (ng+nh, nh, ng, ns))
            # go to met2 via
            ns = ('met2', xidx, yidx)
            if ns not in seen:
                ng = g + via_cost
                if ng < dist[ns]:
                    dist[ns] = ng
                    came[ns] = state
                    nh = h(*ns)
                    heapq.heappush(heap, (ng+nh, nh, ng, ns))

        else:  # met2
            # move up/down along met2
            for dy in (-1, +1):
                ny = yidx + dy
                if ny < 0 or ny >= len(m1_ys): continue
                ns = ('met2', xidx, ny)
                if ns in seen: continue
                xc = m2_xs[xidx]
                y0 = min(m1_ys[yidx],m1_ys[ny])
                y1 = max(m1_ys[yidx],m1_ys[ny])
                c  = seg_cost('met2', xc, y0, y1, obst, occ, net, guide_by_layer)
                ng = g + c
                if ng < dist[ns]:
                    dist[ns] = ng
                    came[ns] = state
                    nh = h(*ns)
                    heapq.heappush(heap, (ng+nh, nh, ng, ns))
            # go to met1 via
            ns = ('met1', xidx, yidx)
            if ns not in seen:
                ng = g + via_cost
                if ng < dist[ns]:
                    dist[ns] = ng
                    came[ns] = state
                    nh = h(*ns)
                    heapq.heappush(heap, (ng+nh, nh, ng, ns))

    
    wires = []
    jx = bx
    if ax != jx:
        wires.append(('met1', min(ax,jx), ay-hw1, max(ax,jx), ay+hw1))
        occ.mark('met1', ay, min(ax,jx), max(ax,jx), net)
    if ay != by:
        wires.append(('met2', jx-hw2, min(ay,by), jx+hw2, max(ay,by)))
        occ.mark('met2', jx, min(ay,by), max(ay,by), net)
    return wires


# -----------------------------------------------------------------------
# Merge collinear wires to reduce rect count
# -----------------------------------------------------------------------

def merge_wires(rects):
    by_layer = defaultdict(list)
    for (layer,x0,y0,x1,y1) in rects:
        by_layer[layer].append((x0,y0,x1,y1))
    out = []
    for layer, segs in by_layer.items():
        hw = wire_width[layer]//2
        hmap = defaultdict(list)   # yc -> [(x0,x1), ...]
        vmap = defaultdict(list)   # xc -> [(y0,y1), ...]
        for (x0,y0,x1,y1) in segs:
            if x1-x0 >= y1-y0:
                hmap[(y0+y1)//2].append((min(x0,x1), max(x0,x1)))
            else:
                vmap[(x0+x1)//2].append((min(y0,y1), max(y0,y1)))
        for yc, ivs in hmap.items():
            ivs.sort()
            a,b = ivs[0]
            for na,nb in ivs[1:]:
                if na <= b: b = max(b,nb)
                else: out.append((layer,a,yc-hw,b,yc+hw)); a,b=na,nb
            out.append((layer,a,yc-hw,b,yc+hw))
        for xc, ivs in vmap.items():
            ivs.sort()
            a,b = ivs[0]
            for na,nb in ivs[1:]:
                if na <= b: b = max(b,nb)
                else: out.append((layer,xc-hw,a,xc+hw,b)); a,b=na,nb
            out.append((layer,xc-hw,a,xc+hw,b))
    return out


def fix_rect(layer, x0, y0, x1, y1):
    """make sure rect is at least one wire-width wide"""
    w = wire_width[layer]; hw = w//2
    rx0,ry0 = min(x0,x1),min(y0,y1)
    rx1,ry1 = max(x0,x1),max(y0,y1)
    if rx1-rx0 < w: mx=(rx0+rx1)//2; rx0,rx1=mx-hw,mx+hw
    if ry1-ry0 < w: my=(ry0+ry1)//2; ry0,ry1=my-hw,my+hw
    return rx0,ry0,rx1,ry1


def mark_rect(occ, layer, x0, y0, x1, y1, net):
    if layer_dir.get(layer,'V') == 'V':
        occ.mark(layer, (x0+x1)//2, y0, y1, net)
    else:
        occ.mark(layer, (y0+y1)//2, x0, x1, net)


def net_bbox_perimeter(net, cell_pins, boundary_pins):
    xs, ys = [], []
    for (cell, pin) in net.pins():
        sh = (boundary_pins.get(pin, {}) if cell == 'PIN'
              else cell_pins.get((cell, pin), {}))
        for l, rects in sh.items():
            for r in rects:
                xs.extend([r.ll.x, r.ur.x])
                ys.extend([r.ll.y, r.ur.y])
    if not xs: return 0
    return (max(xs)-min(xs)) + (max(ys)-min(ys))


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def detailed_route(input_def, input_lef, input_guide, output_def):
    t0 = time.time()

    print(f"[DR] LEF  : {input_lef}")
    lef_reader = LEFDEFParser.LEFReader()
    lef_reader.readLEF(input_lef)
    lef_dict = {m.name(): m for m in lef_reader.macros()}
    for lyr in lef_reader.layers():
        n = lyr.name()
        if n in wire_width   and lyr.width()   > 0: wire_width[n]   = lyr.width()
        if n in wire_spacing and lyr.spacing() > 0: wire_spacing[n] = lyr.spacing()
    print(f"  widths  : { {l:wire_width[l]   for l in all_layers} }")
    print(f"  spacings: { {l:wire_spacing[l] for l in all_layers} }")

    print(f"[DR] DEF  : {input_def}")
    def_reader = LEFDEFParser.DEFReader()
    def_reader.readDEF(input_def)
    bbox = def_reader.bbox()

    print(f"[DR] GUIDE: {input_guide}")
    all_guides = read_guides(input_guide)

    print("[DR] Building track grid ...")
    tgrid = TrackGrid(def_reader)

    print("[DR] Collecting pin shapes ...")
    cell_pins, boundary_pins = collect_pin_shapes(def_reader, lef_dict)

    print("[DR] Loading cell obstructions ...")
    obst = Obstacles()
    for comp in def_reader.components():
        if comp.macro() in skip_cells: continue
        macro = lef_dict.get(comp.macro())
        if not macro: continue
        orig = comp.location()
        for layer, rects in macro.obstructions().items():
            if layer not in layer_order: continue
            for v in rects:
                r = Rect(v.ll.x,v.ll.y,v.ur.x,v.ur.y)
                r.transform(comp.orient(), orig, macro.xdim(), macro.ydim())
                obst.add(layer, r.ll.x, r.ll.y, r.ur.x, r.ur.y)
    obst.finalize()

    nets = {n.name(): n for n in def_reader.nets() if n.name() not in skip_nets}
    print(f"[DR] Routing {len(nets)} nets ...")

    # route smaller nets first
    ordered = sorted(
        nets.items(),
        key=lambda item: net_bbox_perimeter(item[1], cell_pins, boundary_pins)
    )

    occ = UsedTracks()
    done = 0

    for net_name, net in ordered:
        aps = []
        for (cell, pin) in net.pins():
            shapes = (boundary_pins.get(pin, {})
                      if cell == 'PIN'
                      else cell_pins.get((cell, pin), {}))
            ap = make_access_pt(shapes, tgrid, obst, occ, net_name)
            if ap:
                aps.append(ap)

        if not aps:
            continue

        guides = all_guides.get(net_name, [])
        if not guides:
            bx0,by0,bx1,by1 = bbox.ll.x,bbox.ll.y,bbox.ur.x,bbox.ur.y
            guides = [(bx0,by0,bx1,by1,'li1'),(bx0,by0,bx1,by1,'met1'),
                      (bx0,by0,bx1,by1,'met2'),(bx0,by0,bx1,by1,'met3')]

        # dedup access points that land on same grid coords
        seen = {}
        for ap in aps:
            k = (ap.rx, ap.ry)
            if k not in seen:
                seen[k] = ap
        aps = list(seen.values())

        wires = []
        for ap in aps:
            wires.extend(ap.stubs)
            for (layer,x0,y0,x1,y1) in ap.stubs:
                mark_rect(occ, layer, x0, y0, x1, y1, net_name)

        pts = [(ap.rx, ap.ry) for ap in aps]
        for (i, j) in build_mst(pts):
            seg = route_2pin(aps[i], aps[j], tgrid, guides, obst, occ, net_name)
            wires.extend(seg)

        wires = merge_wires(wires)

        for (layer,x0,y0,x1,y1) in wires:
            rx0,ry0,rx1,ry1 = fix_rect(layer,x0,y0,x1,y1)
            net.addRect(layer, rx0, ry0, rx1, ry1)

        done += 1

    print(f"[DR] Routed={done} in {time.time()-t0:.2f}s")
    print(f"[DR] Writing: {output_def}")
    def_reader.writeDEF(output_def)
    print(f"[DR] Finished in {time.time()-t0:.2f}s")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='EE5333 Detailed Router')
    parser.add_argument('-i','--idef',  required=True, help='Input DEF')
    parser.add_argument('-l','--lef',   required=True, help='LEF file')
    parser.add_argument('-g','--guide', required=True, help='GUIDE file')
    parser.add_argument('-o','--odef',  required=True, help='Output DEF')
    args = parser.parse_args()
    detailed_route(args.idef, args.lef, args.guide, args.odef)