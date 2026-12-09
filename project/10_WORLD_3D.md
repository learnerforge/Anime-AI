# 10 — The 2.5D World

## 10.1 Reframing "3D"

The brief asks to "recreate the environment into 3D space with every detail of fog and dust and real-time factors". Taken literally (full 3D reconstruction of anime), that is unsolvable and unnecessary.

Taken correctly, it is **solved mathematics**:

> A 2.5D world is a stack of textured plates at known relative depths, viewed through a camera with a known path, composited with physically-derived atmosphere.

Anime is *already* 2.5D. Backgrounds are paintings on a plane, characters are cutouts in front, clouds are a layer that moves slower, and camera moves are pan/zoom with parallax. We are not inventing a representation; we are formalising the one the medium uses.

What this buys, concretely: fog that responds to distance, dust that has correct parallax, god-rays that are occluded by the character, focus that follows depth, and a camera that can be re-aimed after the fact without re-rendering a single drawing.

## 10.2 The stage format

```json
{
  "stage_id": "st_classroom_aft",
  "size": [640, 360],
  "focal_px": 620,
  "layers": [
    {
      "id": "fg",
      "rgba": "layers/fg_desk.png",
      "depth": 0.9,
      "depth_kind": "scalar",
      "parallax": 1.0,
      "occludes": ["char", "mid", "bg", "sky"]
    },
    {
      "id": "char",
      "rgba": "layers/char_aoi.png",
      "depth_map": "layers/char_depth.png",
      "depth_kind": "map",
      "depth_range": [1.2, 1.5],
      "parallax": 0.8
    },
    {"id": "mid", "rgba": "layers/mid_desks.png", "depth": 2.4, "parallax": 0.42},
    {"id": "bg",  "rgba": "layers/bg_windows.png", "depth": 5.0, "parallax": 0.2},
    {"id": "sky", "rgba": "layers/sky.png", "depth": 40.0, "parallax": 0.025}
  ],
  "light": {"dir": [-0.4, -0.5, -0.75], "color": [1.0, 0.92, 0.82], "intensity": 1.0},
  "atmosphere": {
    "fog_density": 0.018,
    "fog_color": [0.78, 0.80, 0.86],
    "height_fog": {"falloff": 0.15, "base_y": 0.0},
    "dust": {"count": 120, "size": 0.6, "opacity": 0.25},
    "bloom": {"threshold": 0.85, "strength": 0.35, "radius": 18}
  },
  "grade": {"lut": "warm_dusk_v2", "grain": 0.035, "vignette": 0.12}
}
```

Depths are **relative**, in metres-ish units where the character plane is ~1.35. Only ratios matter.

## 10.3 Camera and parallax

For a camera translating by `T` (in the same units) with focal length `f` (pixels), a point at depth `d` moves on screen by:

```
Δx = f · T_x / d
Δy = f · T_y / d
scale = f / d  (for a zoom, or an actual dolly)
```

From this, everything falls out:

- **Parallax factor** for a layer is `1/d`, normalised so the character plane = 0.8.
- A pan across the frame is a translation `T_x`; near plates move more, far plates barely move.
- A push-in is a change in `f` (or `T_z`), with the same `1/d` scaling.
- A tilt is `T_y`.

Practical implementation:

```python
def warp_layer(rgba, depth, cam, f):
    # depth: scalar or map; cam: (tx, ty, zoom, roll)
    d = depth_map_or_scalar
    sx = 1.0 + cam.zoom * (1.0 / d - 1.0 / D_REF)
    dx = f * cam.tx / d
    dy = f * cam.ty / d
    return affine_warp(rgba, sx, dx, dy, cam.roll)
```

The `1/d − 1/D_ref` form keeps the reference plane fixed, which is what makes the shot feel like a camera move rather than a global zoom.

## 10.4 The disocclusion budget

The one hard constraint on camera moves. When a layer moves, it exposes area behind it that does not exist in the plate.

```
revealed_area ≈ Σ_i |edge_i| · |Δx_i|
```

Rules:

1. Compute the per-frame revealed area. **Hard cap at 8–10% of frame area** (`max_disocclusion` in the shot spec).
2. If exceeded, do one of: reduce pan, add a foreground occluder, cut before the reveal, or let the layer move less than the background (cheat the parallax — anime does this constantly).
3. Fill unavoidable disocclusions with: mirror-extend of the plate edge (best for skies and walls), then a cheap inpaint (LaMa), then **blur + desaturate by 30%** so the eye does not read the fill as detail.

Do not let a generative model inpaint disocclusions per frame. It will produce a different hallucination every frame and the shot will boil at the edges — the exact artefact we are avoiding.

## 10.5 Atmosphere, derived rather than prompted

This section is the direct answer to "fog and dust and real-time factors". None of it is generative.

### Aerial perspective / fog

Beer–Lambert transmission:

```
T(d) = exp(−β · d)
C_out = C_scene · T(d) + C_fog · (1 − T(d))
```

With `β` in `[0.005, 0.06]` you get everything from clear air to heavy mist. Because each layer has a depth, **fog is applied per layer** — a character at `d=1.3` is barely affected while the mountain at `d=40` is 70% fog. That single behaviour is what makes the space read as deep, and no prompt can produce it consistently.

### Height fog

Ground mist is denser near the ground:

```
β(y) = β0 · exp(−(y − y0) / h)
```

Apply as a vertical gradient modulated by `T(d)`. This is how you get the classic "mist over the field at dawn".

### God rays / light shafts

1. Extract a bright mask (luminance > threshold) restricted to sky/light-source layers.
2. Radial blur from the light source position.
3. Multiply by `(1 − T(d))` so shafts fade with distance.
4. Screen-blend, then mask out the character layer so the character occludes the shaft (this is the detail that sells it).

### Bloom

Threshold + multi-scale Gaussian + screen blend, weighted by luminance only. Anime uses bloom aggressively on highlights (eyes, windows, sun). Cap strength so line art does not wash out.

### Dust motes

Particles at 2–3 depth bands, each with:
- size ∝ `1/d`, blur ∝ `|d − focus|`, speed ∝ `1/d`,
- opacity ∝ `(1 − T(d))` so they fade into fog,
- additive blending, low count (60–200), slow drift.

This is the "floating dust in a sunbeam" shot, and it costs less than a millisecond per frame.

### Rain and snow

Layers of streaks at 2–3 depths, each with independent scroll speed and angle. Add a wet-surface sheen by multiplying the ground plate by a vertical gradient. Splash particles only at the ground contact line.

### Depth of field

```
blur_radius(p) = k · |d(p) − d_focus| / d_focus
```

Per-layer disc blur (not a physical lens sim). Anime uses shallow DoF sparingly; use it for backgrounds behind a close-up and for rack focus, which is a powerful emotional tool (`13_DIRECTOR.md`).

### Grain, halation, chromatic aberration

- Grain: film-grain texture, 0.02–0.05, animated per frame at 12 fps.
- Halation: bright areas bleed warm; small radius, low strength.
- Chromatic aberration: 1–2 px channel offset at frame edges only.

These are the "looks like film" cues. They are also the cheapest possible way to unify shots from different generations into one visual style — which is how you make 200 separately rendered shots feel like one film.

## 10.6 Three rendering paths

| Path | Use | Cost | Fidelity |
|---|---|---|---|
| **A. Python/OpenCV compositor** | All shots, default | ~5–20 ms/frame at 640×360 | Exact, deterministic, no GPU |
| **B. Blender (EEVEE)** | Hero shots, volumetrics, complex light | ~1–5 s/frame | Volumetric fog, real shadows |
| **C. Godot 4** | Previs, camera blocking, real-time review | real-time | Good enough to judge timing |

**Start with A.** It is deterministic (same input → same output, which matters for retakes), it runs on CPU while the GPU does something else, and it is debuggable. Blender is for the 5% of shots where volumetric light interacts with geometry.

### Blender import sketch

```python
import bpy
# for each layer, import as an image plane at its depth
for layer in stage["layers"]:
    bpy.ops.import_image.to_plane(files=[{"name": layer["rgba"]}])
    obj = bpy.context.object
    obj.location.z = -layer["depth"]          # camera looks down -Z
    obj.scale = (plane_w, plane_h, 1)
# camera
cam = bpy.data.objects["Camera"]
cam.data.lens = 50
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = stage["light"]["focus_depth"]
# volumetric fog (EEVEE)
bpy.data.worlds["World"].use_nodes = True
bpy.context.scene.eevee.volumetric_end = 60.0
```

Blender's EEVEE volumetrics need the layers as actual geometry with alpha, so convert RGBA to a plane with a Principled BSDF + alpha texture and set blend mode to `HASHED`. Test one shot before doing fifty.

## 10.7 Avoiding the "cardboard cutout" look

A naive layer stack reads as a school play set. Five cheap treatments fix it:

1. **Contact shadows.** A soft dark ellipse or gradient at the character's feet/seat, multiplied into the ground plate. Without it the character floats.
2. **Ambient occlusion at overlaps.** Darken the background plate slightly where a nearer layer's alpha edge is within 8 px. One blur and a multiply.
3. **Edge treatment.** Anime characters have a dark outline; keep it. Never let the alpha edge be a hard cut against a busy background — add a 1 px rim light or a subtle dark fringe.
4. **Hair and cloth deformation.** Do not move the character plate rigidly. Warp hair strands with a small noise-driven mesh so the silhouette breathes.
5. **Atmospheric coupling.** The character must receive the same fog and grade as the background, or it looks pasted. Apply atmosphere to the composite, not only to the plates.

## 10.8 Time of day and weather as parameters, not prompts

| Preset | Fog colour | β | Light dir | Grade |
|---|---|---|---|---|
| Dawn | (0.86, 0.84, 0.90) | 0.030 | low, warm | lifted blacks, cool shadows |
| Noon | (0.80, 0.85, 0.92) | 0.008 | high, neutral | neutral, high contrast |
| Late afternoon | (1.00, 0.86, 0.72) | 0.014 | low right, warm | warm highlights |
| Dusk | (0.82, 0.70, 0.78) | 0.022 | very low, orange | magenta shadows |
| Night | (0.10, 0.12, 0.20) | 0.018 | moon, ambient | crushed blacks, bloom up |
| Rain | (0.62, 0.66, 0.72) | 0.045 | diffuse | desaturated, low contrast |
| Snow | (0.90, 0.92, 0.96) | 0.038 | diffuse | high key, blue shadow |

Because these are numeric, the same scene can be re-lit for a different time of day without regenerating a single drawing. That is a production capability, not a demo trick.

## 10.9 Validation

Before a stage is usable:

| Test | Method | Pass |
|---|---|---|
| Parallax sanity | 20 px pan; do the near layers move more than the far? | yes, by eye and by measurement |
| Disocclusion | render the full camera path; measure revealed area | < 10% |
| Fog monotonicity | measure fog contribution vs depth | strictly increasing |
| Contact | does the character look grounded? | 5/5 reviewers |
| Style unity | two shots from the same stage look like the same film | yes |

## 10.10 What we explicitly do not do

- No full 3D scene reconstruction from a single anime frame.
- No Gaussian splatting of anime (it fights flat shading and produces fuzzy lines).
- No per-frame generative relighting.
- No physical camera simulation beyond a pinhole + disc blur.

Every one of those is a month of work that makes the image worse. The layer stack is the correct abstraction, and it is also what the medium itself uses.
