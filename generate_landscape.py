"""Procedurally create a tea-garden landscape as an OBJ triangle mesh."""
import math
from pathlib import Path

OUT = Path(__file__).with_name('landscape.obj')
MTL = OUT.with_suffix('.mtl')
vertices, faces = [], []

def poly(points, material):
    start = len(vertices) + 1
    vertices.extend(points)
    for i in range(1, len(points)-1):
        faces.append((material, (start, start+i, start+i+1)))

def box(cx, cy, cz, sx, sy, sz, material):
    x0,x1=cx-sx/2,cx+sx/2; y0,y1=cy-sy/2,cy+sy/2; z0,z1=cz-sz/2,cz+sz/2
    p=[(x0,y0,z0),(x1,y0,z0),(x1,y0,z1),(x0,y0,z1), (x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)]
    for idx in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
        poly([p[i] for i in idx],material)

def cylinder(cx, y_bottom, cz, radius, height, mat, sides=12, rtop=None):
    top_radius=radius if rtop is None else rtop
    for k in range(sides):
        a,b=2*math.pi*k/sides,2*math.pi*(k+1)/sides
        poly([(cx+radius*math.cos(a),y_bottom,cz+radius*math.sin(a)),
              (cx+radius*math.cos(b),y_bottom,cz+radius*math.sin(b)),
              (cx+top_radius*math.cos(b),y_bottom+height,cz+top_radius*math.sin(b)),
              (cx+top_radius*math.cos(a),y_bottom+height,cz+top_radius*math.sin(a))],mat)
    poly([(cx+top_radius*math.cos(2*math.pi*k/sides),y_bottom+height,cz+top_radius*math.sin(2*math.pi*k/sides)) for k in range(sides)],mat)

def cone(cx,base_y,cz,radius,height,mat,n=9):
    for k in range(n):
        a,b=2*math.pi*k/n,2*math.pi*(k+1)/n
        poly([(cx+radius*math.cos(a),base_y,cz+radius*math.sin(a)),(cx+radius*math.cos(b),base_y,cz+radius*math.sin(b)),(cx,base_y+height,cz)],mat)

# Courtyard / ground. Y is vertical; origin is at the center of the tea table.
box(0,-0.16,0,18,0.3,18,'grass')
box(0,0.015,0,7.2,0.06,6.6,'stone')
# Decorative tiled pathways on both sides of the table.
for xx in range(-3,4):
    for zz in range(-3,4):
        if abs(xx)>1 or abs(zz)>1:
            box(xx*0.88,0.055,zz*0.8,0.78,0.025,0.69,'tile_light' if (xx+zz)%2 else 'tile_dark')
# Wooden round tea table: legs, pedestal, and thick round top.
cylinder(0,0.08,0,0.32,1.35,'wood_dark')
cylinder(0,0.08,0,0.94,0.12,'wood_dark')
cylinder(0,1.43,0,2.1,0.22,'wood',24)
cylinder(0,1.64,0,2.16,0.075,'wood_light',24)
# Shrubs / trees along the edge of the yard.
for x,z,s in [(-6,-5,1.0),(-3.9,-6.2,.95),(-6,2.8,1.25),(6,-4.8,1.05),(6,3.8,1.1),(3.8,6.4,.85),(-3.5,6.2,.9)]:
    cylinder(x,0,z,0.13*s,0.65*s,'wood_dark',8)
    cone(x,0.35*s,z,0.77*s,1.5*s,'leaf_dark')
    cone(x,0.95*s,z,0.64*s,1.35*s,'leaf')
# Stone lantern at one side.
box(-3.7,0.2,0,0.33,0.4,0.33,'stone')
box(-3.7,0.49,0,0.66,0.2,0.66,'stone')
box(-3.7,0.78,0,0.42,0.42,0.42,'lantern')
box(-3.7,1.06,0,0.78,0.12,0.78,'stone')
cone(-3.7,1.12,0,0.48,0.32,'stone')

with OUT.open('w', encoding='utf-8') as f:
    f.write('# Tea garden: scene geometry\n')
    f.write('mtllib landscape.mtl\n')
    for v in vertices: f.write('v %.6f %.6f %.6f\n'%tuple(v))
    last=None
    for mat,idx in faces:
        if mat!=last: f.write('usemtl %s\n'%mat);last=mat
        f.write('f %d %d %d\n'%idx)
palette = {
    'grass': (85,139,92), 'stone': (178,177,163),
    'tile_light': (209,198,174), 'tile_dark': (175,166,145),
    'wood': (124,82,52), 'wood_dark': (90,57,38),
    'wood_light': (172,113,72), 'leaf': (86,138,84),
    'leaf_dark': (54,99,66), 'lantern': (239,217,154),
}
with MTL.open('w', encoding='utf-8') as file:
    file.write('# Materials for tea garden\n')
    for name, rgb in palette.items():
        r,g,b = (v / 255 for v in rgb)
        file.write(f'newmtl {name}\nKa 0.1 0.1 0.1\nKd {r:.4f} {g:.4f} {b:.4f}\nKs 0.03 0.03 0.03\nNs 5\n\n')
print(f'Created {OUT.name}: {len(vertices)} vertices, {len(faces)} triangles')
