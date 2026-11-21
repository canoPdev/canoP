# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Visualisation of THIS RUN in canoP studio: interface of the Visualisation
tab (toolbar, 3D view, legend, time bar) and the overlays drawn on the field.

Each run directory has its own copy (canoP_view.py, next to canoP_fields.py),
made from tools/trame/run_view/ the first time the run is shown: changing it
changes this run only. The studio reloads it as soon as it is saved (interface
rebuilt through the open connection, view redrawn, no restart).

`app` is the canop_app module (state, ctrl, results, widgets...), set by the
studio when it loads this file.

To add an overlay: a state default in DEFAULTS, its keys in SAVED_KEYS (kept
in canoP_view.json) and REDRAW_KEYS (recompute the overlays when they change),
its computation in update_overlays, its representation in view_tab, and its
matplotlib drawing in draw_overlays_mpl (images of the MCP tools).
"""

app = None

DEFAULTS = {}
SAVED_KEYS = ()
REDRAW_KEYS = ()


# --------------------------------------------------------------------------
# overlays
# --------------------------------------------------------------------------


def update_overlays(data):
    """Recompute the overlays of the current dataset (called by update_view).
    None in this template."""


def draw_overlays_mpl(ax, dims):
    """Draw the overlays on the matplotlib image of the MCP tools. None in
    this template."""


# --------------------------------------------------------------------------
# interface
# --------------------------------------------------------------------------


def view_tab():
    v3, html, vtkw, ctrl, BLUR = app.v3, app.html, app.vtkw, app.ctrl, app.BLUR
    with html.Div(classes="d-flex flex-column", style="height: 100%"):
        with v3.VToolbar(density="compact", color="surface", classes="px-2 border-b"):
            v3.VSelect(v_model=("field",), items=("fields",), density="compact", hide_details=True,
                       label="Champ", style="max-width: 200px", classes="mr-2")
            v3.VSelect(v_model=("preset",), items=("presets",), density="compact", hide_details=True,
                       label="Palette", style="max-width: 210px", classes="mr-2")
            v3.VCheckbox(v_model=("show_edges",), label="Maillage", density="compact", hide_details=True)
            v3.VCheckbox(v_model=("auto_range",),label="Échelle auto", density="compact", hide_details=True)
            v3.VSelect(v_if="dim === 3", v_model=("view_mode",),
                       items=("[{title: 'Coupe', value: 'slice'}, {title: 'Surface', value: 'surface'}]",),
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
                "Aucun résultat pour ce run : lancez-le depuis l'onglet Run ou la campagne.",
                v_if="!has_data", type="info", variant="tonal", classes="ma-4",
                style="position: absolute; top: 0; left: 0; right: 0",
            )
        with v3.VToolbar(density="compact", color="surface", classes="px-2 border-t"):
            v3.VBtn(icon=("anim_playing ? 'mdi-pause' : 'mdi-play'",), click="anim_playing = !anim_playing",
                    size="small", variant="text", disabled=("time_values.length < 2",),
                    title="Lire les pas de temps")
            v3.VSlider(v_model=("time_index",), min=0, max=("Math.max(time_values.length - 1, 0)",), step=1,
                       density="compact", hide_details=True, classes="mx-2",
                       disabled=("time_values.length < 2",))
            html.Span("{{ time_label }}", classes="text-caption mono mr-3", style="min-width: 170px")
            v3.VSelect(v_model=("anim_fps",), items=("[2, 4, 8, 12, 20]",), label="images/s", density="compact",
                       hide_details=True, style="max-width: 100px", classes="mr-2")
            v3.VCheckbox(v_model=("follow",), label="Suivre le run", density="compact", hide_details=True)
            html.Span("{{ n_cells }} cellules", v_if="has_data", classes="text-caption ml-2")
