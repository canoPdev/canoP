# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Visualisation of THIS RUN in canoP studio: the Visualisation tab and its overlays.

The tab holds the toolbar, the 3D view, the legend and the time bar; the overlays are drawn on the
field. Each run directory has its own copy (canoP_view.py, next to canoP_fields.py), made from
tools/trame/run_view/ the first time the run is shown: changing it changes this run only. The
studio reloads it as soon as it is saved: the interface is rebuilt through the open connection and
the view redrawn, without a restart.

`app` is the canop_app module (state, ctrl, results, widgets...), set by the studio when it loads
this file.

Overlay of this template: arrows of the velocity in the plane shown (2D domain, or slice of a 3D
run), sampled on a regular grid ("Vitesse" in the toolbar; show_arrows and arrow_density of the MCP
tools).

To add an overlay: a state default in DEFAULTS, its keys in SAVED_KEYS (kept in canoP_view.json)
and REDRAW_KEYS (the overlays are recomputed when they change), its computation in
update_overlays, its representation in view_tab, and its matplotlib drawing in draw_overlays_mpl
(images of the MCP tools).
"""

import numpy as np
from canop_i18n import tr, tr_js  # texts of the studio in its language (French or English)

app = None

DEFAULTS = {"show_arrows": False, "arrow_density": 25, "arrows": None}
SAVED_KEYS = ("show_arrows", "arrow_density")
REDRAW_KEYS = ("show_arrows", "arrow_density")

# velocity: the first (x, y, z) arrays found in the outputs or canoP_fields.py (twophase7eq: that of
# the gas, Vg), else momentum / density
VELOCITY_NAMES = [("V_x", "V_y", "V_z"), ("v_x", "v_y", "v_z"), ("u_x", "u_y", "u_z"), ("vx", "vy", "vz"),
                  ("velocity_x", "velocity_y", "velocity_z"), ("Vg_x", "Vg_y", "Vg_z"), ("Vl_x", "Vl_y", "Vl_z")]
MOMENTUM_NAMES = [(("mV_x", "mV_y", "mV_z"), "m"), (("rho_vx", "rho_vy", "rho_vz"), "rho"),
                  (("rhoV_x", "rhoV_y", "rhoV_z"), "rho")]

_arrows = {"points": np.zeros((0, 3)), "vectors": np.zeros((0, 3)), "step": 1.0}  # last arrows, for draw_overlays_mpl


# --------------------------------------------------------------------------
# overlays
# --------------------------------------------------------------------------


def _velocity_names(cd):
    """Return (names of the components, name of the density or None) found in the cell data, or None."""
    for names in VELOCITY_NAMES:
        if cd.GetArray(names[0]) is not None and cd.GetArray(names[1]) is not None:
            return names, None
    for names, density in MOMENTUM_NAMES:
        if cd.GetArray(names[0]) is not None and cd.GetArray(names[1]) is not None and cd.GetArray(density):
            return names, density
    return None


def _plane(data):
    """Return (axes of the plane shown, (normal axis, coordinate) or None in 2D), or None for a 3D surface."""
    state = app.state
    bounds = data.GetBounds()
    if bounds[5] - bounds[4] <= 0:
        return (0, 1), None
    if state.view_mode != "slice":
        return None
    axis = "xyz".index(state.slice_axis or "z")
    lo, hi = bounds[2 * axis], bounds[2 * axis + 1]
    return tuple(a for a in range(3) if a != axis), (axis, lo + float(state.slice_pos) * (hi - lo))


def _sample(data, names, density, n_long):
    """Sample the velocity on a regular grid of the plane shown, with n_long points along its longest side.

    Each point takes the value of the cell that contains it. Return (points (n, 3), in-plane vectors
    (n, 3), axes of the plane, grid spacing), or None when no plane is shown.
    """
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkProbeFilter
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    plane = _plane(data)
    if plane is None:
        return None
    dims, normal = plane
    bounds = np.array(data.GetBounds()).reshape(3, 2)
    span = bounds[:, 1] - bounds[:, 0]
    step = max(span[dims[0]], span[dims[1]]) / max(int(n_long), 2)
    axes = [bounds[d, 0] + step * (np.arange(max(int(round(span[d] / step)), 1)) + 0.5) for d in dims]
    grid = np.meshgrid(*axes, indexing="ij")
    pts = np.zeros((grid[0].size, 3))
    pts[:, dims[0]], pts[:, dims[1]] = grid[0].ravel(), grid[1].ravel()
    if normal is not None:
        pts[:, normal[0]] = normal[1]
    else:
        pts[:, 2] = bounds[2, 0]
    points = vtkPoints()
    points.SetData(numpy_to_vtk(pts, deep=1))
    probe_input = vtkPolyData()
    probe_input.SetPoints(points)
    probe = vtkProbeFilter()
    probe.SetInputData(probe_input)
    probe.SetSourceData(data)
    probe.Update()
    out = probe.GetOutput().GetPointData()
    valid = vtk_to_numpy(out.GetArray(probe.GetValidPointMaskArrayName())).astype(bool)
    vec = np.zeros_like(pts)
    for d, name in enumerate(names):
        arr = out.GetArray(name)
        if arr is not None:
            vec[:, d] = vtk_to_numpy(arr)
    if density:
        rho = vtk_to_numpy(out.GetArray(density))
        ok = rho != 0
        vec[ok] /= rho[ok, None]
        valid &= ok
    plane_vec = np.zeros_like(vec)
    plane_vec[:, list(dims)] = vec[:, list(dims)]
    return pts[valid], plane_vec[valid], dims, step


def _arrow_lines(pts, vec, step, dims):
    """Return the vtkPolyData of the arrows (shaft and two strokes of the head), centred on their points.

    The longest arrow is 0.9 grid spacing long. Return None when there is no arrow to draw.
    """
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    norm = np.linalg.norm(vec, axis=1)
    vmax = float(norm.max()) if norm.size else 0.0
    keep = norm > 1e-12 * max(vmax, 1e-300)
    pts, vec, norm = pts[keep], vec[keep], norm[keep]
    if vmax <= 0 or pts.shape[0] == 0:
        return None
    v = vec * (0.9 * step / vmax)
    tail, tip = pts - 0.5 * v, pts + 0.5 * v
    # head: two strokes at +-25 degrees, 30 % of the arrow, in the plane of the arrow
    unit = v / np.linalg.norm(v, axis=1)[:, None]
    normal = np.zeros(3)
    normal[3 - dims[0] - dims[1]] = 1.0  # the axis normal to the plane
    side = np.cross(unit, normal)
    head = 0.3 * np.linalg.norm(v, axis=1)[:, None]
    c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
    left = tip - head * (c * unit + s * side)
    right = tip - head * (c * unit - s * side)
    n = len(pts)
    coords = np.concatenate([tail, tip, left, right])
    i = np.arange(n)
    lines = np.stack([np.full(n, 2), i, i + n, np.full(n, 2), i + n, i + 2 * n, np.full(n, 2), i + n, i + 3 * n],
                     axis=1).ravel()
    points = vtkPoints()
    points.SetData(numpy_to_vtk(coords, deep=1))
    cells = vtkCellArray()
    cells.SetCells(3 * n, numpy_to_vtkIdTypeArray(lines.astype(np.int64), deep=1))
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(cells)
    return poly


def update_overlays(data):
    """Recompute the arrows of the velocity of the current dataset (called by update_view)."""
    state = app.state
    _arrows.update(points=np.zeros((0, 3)), vectors=np.zeros((0, 3)))
    if not state.show_arrows:
        state.arrows = None
        return
    names = _velocity_names(data.GetCellData())
    sample = _sample(data, *names, state.arrow_density or 25) if names else None
    if sample is None:
        state.arrows = None
        return
    pts, vec, dims, step = sample
    poly = _arrow_lines(pts, vec, step, dims)
    _arrows.update(points=pts, vectors=vec, step=step)
    state.arrows = app.serialize_mesh(poly) if poly is not None else None


def draw_overlays_mpl(ax, dims):
    """Draw the arrows on the matplotlib image of the MCP tools."""
    if not app.state.show_arrows or _arrows["points"].shape[0] == 0:
        return
    pts, vec, step = _arrows["points"], _arrows["vectors"], _arrows["step"]
    vmax = float(np.linalg.norm(vec, axis=1).max()) or 1.0
    ax.quiver(pts[:, dims[0]], pts[:, dims[1]], vec[:, dims[0]], vec[:, dims[1]], color="white",
              angles="xy", scale_units="xy", scale=vmax / (0.9 * step), pivot="middle", width=0.002,
              headwidth=4, headlength=4)


# --------------------------------------------------------------------------
# interface
# --------------------------------------------------------------------------


def view_tab():
    """Build the Visualisation tab: toolbar, 3D view, legend and time bar."""
    v3, html, vtkw, ctrl, BLUR = app.v3, app.html, app.vtkw, app.ctrl, app.BLUR
    with html.Div(classes="d-flex flex-column", style="height: 100%"):
        with v3.VToolbar(density="compact", color="surface", classes="px-2 border-b"):
            v3.VSelect(v_model=("field",), items=("fields",), density="compact", hide_details=True,
                       label=tr("Champ"), style="max-width: 200px", classes="mr-2")
            v3.VSelect(v_model=("preset",), items=("presets",), density="compact", hide_details=True,
                       label=tr("Palette"), style="max-width: 210px", classes="mr-2")
            v3.VCheckbox(v_model=("show_edges",), label=tr("Maillage"), density="compact", hide_details=True)
            v3.VCheckbox(v_model=("auto_range",), label=tr("Échelle auto"), density="compact", hide_details=True)
            v3.VCheckbox(v_model=("show_arrows",), label=tr("Vitesse"), density="compact", hide_details=True,
                         title=tr("Flèches de la vitesse dans le plan (domaine 2D ou coupe 3D)"))
            v3.VTextField(v_if="show_arrows", model_value=("arrow_density",),
                          update_modelValue="arrow_density = Math.max(2, Math.min(200, parseInt($event) || 25))",
                          type="number", label=tr("Flèches"), density="compact", hide_details=True,
                          style="max-width: 90px", classes="mr-2", title=tr("Nombre de flèches sur le grand côté"))
            v3.VSelect(v_if="dim === 3", v_model=("view_mode",),
                       items=("[{title: %s, value: 'slice'}, {title: %s, value: 'surface'}]"
                              % (tr_js("Coupe"), tr_js("Surface")),),
                       density="compact", hide_details=True, style="max-width: 130px", classes="mr-2")
            with v3.VBtnToggle(v_if="dim === 3 && view_mode === 'slice'", v_model=("slice_axis",),
                               mandatory=True, density="compact", variant="outlined", divided=True):
                for axis in "xyz":
                    v3.VBtn(axis, value=axis, size="small")
            v3.VSlider(v_if="dim === 3 && view_mode === 'slice'", v_model=("slice_pos",), min=0, max=1,
                       step=0.01, density="compact", hide_details=True, style="max-width: 160px", classes="ml-2")
            v3.VSpacer()
            v3.VBtn(icon="mdi-crop-free", click=ctrl.view_reset_camera, size="small", variant="text")
        with html.Div(classes="flex-grow-1", style="position: relative; min-height: 300px"):
            with vtkw.VtkView(ref="view", background=("[0.13, 0.13, 0.16]",),
                              interactor_settings=("dim === 3 ? interactor_3d : interactor_2d",)) as view:
                ctrl.view_reset_camera = view.reset_camera
                ctrl.view_set_camera = view.set_camera
                with vtkw.VtkGeometryRepresentation(
                    color_map_preset=("preset",),
                    color_data_range=("color_range",),
                    mapper=("{ interpolateScalarsBeforeMapping: false }",),
                ):
                    vtkw.VtkMesh("mesh", state=("mesh",), v_if="mesh")
                with vtkw.VtkGeometryRepresentation(
                    v_if="show_edges && edges",
                    property=("{ color: [0.2, 0.2, 0.2] }",),
                    mapper=("{ scalarVisibility: false, resolveCoincidentTopology: true }",),
                ):
                    vtkw.VtkMesh("edges", state=("edges",))
                with vtkw.VtkGeometryRepresentation(
                    v_if="show_arrows && arrows",
                    property=("{ color: [1, 1, 1], lineWidth: 1.5 }",),
                    mapper=("{ scalarVisibility: false, resolveCoincidentTopology: true }",),
                ):
                    vtkw.VtkMesh("arrows", state=("arrows",))
            with v3.VCard(v_if="has_data", classes="legend pa-2", variant="elevated"):
                html.Div("{{ field }}", classes="text-caption font-weight-bold")
                html.Div(style=("`background: linear-gradient(to right, ${preset_css[preset]}); "
                                "height: 12px; width: 220px; border-radius: 2px`",))
                with html.Div(classes="d-flex justify-space-between text-caption mono", style="width: 220px"):
                    v3.VTextField(model_value=("color_range[0].toPrecision(4)",), density="compact",
                                  variant="plain", hide_details=True, style="max-width: 90px",
                                  blur=(ctrl.set_range, "[$event.target.value, color_range[1]]"),
                                  keyup_enter="$event.target.blur()", **BLUR)
                    v3.VTextField(model_value=("color_range[1].toPrecision(4)",), density="compact",
                                  variant="plain", hide_details=True, style="max-width: 90px",
                                  classes="text-right",
                                  blur=(ctrl.set_range, "[color_range[0], $event.target.value]"),
                                  keyup_enter="$event.target.blur()", **BLUR)
            v3.VAlert(
                tr("Aucun résultat pour ce run : lancez-le depuis l'onglet Run ou la campagne."),
                v_if="!has_data", type="info", variant="tonal", classes="ma-4",
                style="position: absolute; top: 0; left: 0; right: 0",
            )
        with v3.VToolbar(density="compact", color="surface", classes="px-2 border-t"):
            v3.VBtn(icon=("anim_playing ? 'mdi-pause' : 'mdi-play'",), click="anim_playing = !anim_playing",
                    size="small", variant="text", disabled=("time_values.length < 2",),
                    title=tr("Lire les pas de temps"))
            v3.VSlider(v_model=("time_index",), min=0, max=("Math.max(time_values.length - 1, 0)",), step=1,
                       density="compact", hide_details=True, classes="mx-2",
                       disabled=("time_values.length < 2",))
            html.Span("{{ time_label }}", classes="text-caption mono mr-3", style="min-width: 170px")
            v3.VSelect(v_model=("anim_fps",), items=("[2, 4, 8, 12, 20]",), label=tr("images/s"), density="compact",
                       hide_details=True, style="max-width: 100px", classes="mr-2")
            v3.VCheckbox(v_model=("follow",), label=tr("Suivre le run"), density="compact", hide_details=True)
            html.Span(tr("{{ n_cells }} cellules"), v_if="has_data", classes="text-caption ml-2")
