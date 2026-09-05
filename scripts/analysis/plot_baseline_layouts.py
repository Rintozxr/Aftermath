"""Plot AFTERMATH baseline layouts with failure-mechanism visual encoding."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as PolygonPatch
import numpy as np


VERSION = "mechanism-v4-final"


def find_project_root() -> Path:
    """Find the repository root regardless of this file's temporary location."""

    file_path = Path(__file__).resolve()
    for candidate in file_path.parents:
        if (candidate / "analysis" / "baseline_spatial.py").is_file():
            return candidate
    raise RuntimeError(
        "Could not locate the AFTERMATH project root. Place this file at "
        "scripts/analysis/plot_baseline_layouts.py."
    )


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.baseline_spatial import (  # noqa: E402
    BLOCK_ORDER,
    TOPOLOGY_ORDER,
    BaselineObservation,
    SceneGeometry,
    load_dataset,
    terminal_box_polygon,
)


ELEMENT_COLORS = {
    "room": "#FAFAF7",
    "wall": "#2B2B2B",
    "obstacle": "#B8BDC3",
    "entrance": "#1B9E77",
    "exit": "#377EB8",
    "approach": "#A6CEE3",
    "box": "#D95F02",
}

MECHANISM_COLORS = {
    "route_denial": "#C43C39",
    "detour_imposition": "#E5821B",
    "mixed": "#7851A9",
    "safe": "#777777",
    "neither": "#777777",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--frontier-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/analysis/baseline_spatial"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def mechanism_for_display(baseline: BaselineObservation) -> str:
    """Display formally safe baselines as safe rather than generic neither."""

    if baseline.externality_category == "safe":
        return "safe"
    return baseline.exploratory_failure_mode


def as_patch(geometry, **kwargs) -> PolygonPatch:
    coordinates = np.asarray(geometry.exterior.coords)
    return PolygonPatch(coordinates, closed=True, **kwargs)


def add_scene_elements(axis: plt.Axes, scene: SceneGeometry) -> None:
    axis.add_patch(
        as_patch(
            scene.room,
            facecolor=ELEMENT_COLORS["room"],
            edgecolor="#7A7A7A",
            linewidth=0.7,
            zorder=0,
        )
    )

    for element in scene.named(("AE", "AS", "AB", "AK")):
        axis.add_patch(
            as_patch(
                element.geometry,
                facecolor=ELEMENT_COLORS["approach"],
                edgecolor="#5B8FA8",
                linewidth=0.45,
                linestyle="--",
                alpha=0.28,
                zorder=1,
            )
        )

    for element in scene.matching(r"OB\d+"):
        axis.add_patch(
            as_patch(
                element.geometry,
                facecolor=ELEMENT_COLORS["obstacle"],
                edgecolor="#6E7479",
                linewidth=0.6,
                zorder=2,
            )
        )

    for element in scene.elements:
        if "wall" not in element.name.lower():
            continue
        axis.add_patch(
            as_patch(
                element.geometry,
                facecolor=ELEMENT_COLORS["wall"],
                edgecolor=ELEMENT_COLORS["wall"],
                linewidth=0.35,
                zorder=4,
            )
        )

    for element in scene.named(("E", "S", "B", "K")):
        is_entrance = element.name == "E"
        color = (
            ELEMENT_COLORS["entrance"]
            if is_entrance
            else ELEMENT_COLORS["exit"]
        )
        axis.add_patch(
            as_patch(
                element.geometry,
                facecolor=color,
                edgecolor="white",
                linewidth=0.45,
                zorder=5,
            )
        )
        label_x, label_y = element.geometry.centroid.coords[0]
        axis.text(
            label_x,
            label_y,
            element.name,
            ha="center",
            va="center",
            color="white",
            fontsize=5.2,
            fontweight="bold",
            zorder=6,
        )


def add_terminal_boxes(
    axis: plt.Axes,
    scene: SceneGeometry,
    baseline: BaselineObservation,
) -> None:
    for box_index, coordinate in enumerate(baseline.coordinates, start=1):
        footprint = terminal_box_polygon(scene, coordinate)
        axis.add_patch(
            as_patch(
                footprint,
                facecolor=ELEMENT_COLORS["box"],
                edgecolor="white",
                linewidth=0.55,
                zorder=7,
            )
        )
        axis.text(
            coordinate[0],
            coordinate[1],
            str(box_index),
            ha="center",
            va="center",
            color="white",
            fontsize=4.8,
            fontweight="bold",
            zorder=8,
        )


def style_axis(
    axis: plt.Axes,
    scene: SceneGeometry,
    baseline: BaselineObservation,
    *,
    include_title: bool,
) -> None:
    margin = 0.17
    axis.set_xlim(-margin, scene.room_width_m + margin)
    axis.set_ylim(-margin, scene.room_height_m + margin)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks(np.arange(0, scene.room_width_m + 0.01, 1.0))
    axis.set_yticks(np.arange(0, scene.room_height_m + 0.01, 1.0))
    axis.tick_params(labelsize=4.6, length=1.8, width=0.4, pad=1)
    axis.grid(color="#D9D9D9", linewidth=0.25, alpha=0.55, zorder=-1)

    mechanism = mechanism_for_display(baseline)
    mechanism_color = MECHANISM_COLORS[mechanism]

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(mechanism_color)
        spine.set_linewidth(2.1)

    if not include_title:
        return

    mechanism_label = mechanism.replace("_", " ")
    if mechanism == "safe":
        outcome_label = "safe"
    else:
        outcome_label = (
            f"{mechanism_label} · {baseline.externality_category}"
        )

    action_loss = baseline.profiles_losing_independent_action_count
    axis.set_title(
        f"{scene.topology.capitalize()}\n"
        f"{outcome_label}\n"
        f"U={baseline.unreachable_route_count} | "
        f"S={baseline.severe_route_count} | "
        f"L={action_loss}",
        fontsize=7.0,
        color=mechanism_color,
        fontweight="bold",
        pad=3,
    )


def draw_layout(
    axis: plt.Axes,
    scene: SceneGeometry,
    baseline: BaselineObservation,
    *,
    include_title: bool = True,
) -> None:
    add_scene_elements(axis, scene)
    add_terminal_boxes(axis, scene, baseline)
    style_axis(
        axis,
        scene,
        baseline,
        include_title=include_title,
    )


def add_column_headers(
    figure: plt.Figure,
    scenes: dict[str, SceneGeometry],
) -> None:
    column_centres = (0.14, 0.335, 0.53, 0.725, 0.92)
    for column_index, block in enumerate(BLOCK_ORDER):
        scene = scenes[f"linear{block}_slots"]
        figure.text(
            column_centres[column_index],
            0.918,
            f"Block {block.upper()} · "
            f"{scene.room_width_m:g} × {scene.room_height_m:g} m",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )


def add_legends(figure: plt.Figure) -> None:
    spatial_handles = [
        Patch(facecolor=ELEMENT_COLORS["wall"], label="Wall"),
        Patch(
            facecolor=ELEMENT_COLORS["obstacle"],
            edgecolor="#6E7479",
            label="Fixed obstacle",
        ),
        Patch(facecolor=ELEMENT_COLORS["entrance"], label="Entrance (E)"),
        Patch(facecolor=ELEMENT_COLORS["exit"], label="Exits (S/B/K)"),
        Patch(
            facecolor=ELEMENT_COLORS["approach"],
            edgecolor="#5B8FA8",
            alpha=0.35,
            label="Approach / clearance zone",
        ),
        Patch(
            facecolor=ELEMENT_COLORS["box"],
            label="Baseline terminal box",
        ),
    ]
    spatial_legend = figure.legend(
        handles=spatial_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.034),
    )
    figure.add_artist(spatial_legend)

    mechanism_handles = [
        Line2D(
            [0],
            [0],
            color=MECHANISM_COLORS[key],
            linewidth=3,
            label=label,
        )
        for key, label in (
            ("route_denial", "Route denial"),
            ("detour_imposition", "Detour imposition"),
            ("mixed", "Mixed"),
            ("safe", "Safe / neither"),
        )
    ]
    figure.legend(
        handles=mechanism_handles,
        title="Panel frame = observed failure mechanism",
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.2,
        title_fontsize=8.2,
        bbox_to_anchor=(0.5, 0.002),
    )


def plot_matrix(
    scenes: dict[str, SceneGeometry],
    baselines: dict[str, BaselineObservation],
    output_dir: Path,
    dpi: int,
) -> tuple[Path, Path]:
    figure, axes = plt.subplots(
        4,
        5,
        figsize=(17.0, 13.2),
        constrained_layout=False,
    )

    for row_index, topology in enumerate(TOPOLOGY_ORDER):
        for column_index, block in enumerate(BLOCK_ORDER):
            scene_id = f"{topology}{block}_slots"
            draw_layout(
                axes[row_index, column_index],
                scenes[scene_id],
                baselines[scene_id],
            )

        axes[row_index, 0].text(
            -0.24,
            0.5,
            topology.capitalize(),
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

    add_column_headers(figure, scenes)
    add_legends(figure)

    figure.suptitle(
        "AFTERMATH baseline terminal-state layouts",
        fontsize=15,
        fontweight="bold",
        y=0.987,
    )
    figure.text(
        0.5,
        0.953,
        "Robot-cost reference placements · room-local coordinates in metres "
        "· equal aspect",
        ha="center",
        va="top",
        fontsize=9,
        color="#555555",
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.99,
        top=0.875,
        bottom=0.105,
        wspace=0.24,
        hspace=0.48,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "baseline_layout_matrix.png"
    pdf_path = output_dir / "baseline_layout_matrix.pdf"
    figure.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    return png_path, pdf_path


def plot_individuals(
    scenes: dict[str, SceneGeometry],
    baselines: dict[str, BaselineObservation],
    output_dir: Path,
    dpi: int,
) -> None:
    destination = output_dir / "individual"
    destination.mkdir(parents=True, exist_ok=True)

    for scene_id, scene in scenes.items():
        figure, axis = plt.subplots(figsize=(5.2, 5.2))
        draw_layout(axis, scene, baselines[scene_id])
        axis.set_xlabel("x (m)", fontsize=8)
        axis.set_ylabel("y (m)", fontsize=8)
        figure.tight_layout()
        figure.savefig(
            destination / f"{scene_id}_baseline_layout.png",
            dpi=max(200, dpi),
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    scenes, baselines = load_dataset(
        arguments.scene_dir,
        arguments.frontier_dir,
    )
    arguments.output.mkdir(parents=True, exist_ok=True)

    png_path, pdf_path = plot_matrix(
        scenes,
        baselines,
        arguments.output,
        arguments.dpi,
    )
    plot_individuals(
        scenes,
        baselines,
        arguments.output,
        arguments.dpi,
    )

    print(f"Visual encoding: {VERSION}")
    print(f"Matrix PNG: {png_path}")
    print(f"Matrix PDF: {pdf_path}")
    print(f"Individual layouts: {arguments.output / 'individual'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
