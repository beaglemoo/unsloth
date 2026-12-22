"""Create local Pixal3D presets from the pinned ComfyUI workflow package."""

import argparse
import json
from pathlib import Path


def preset(graph, multi):
    nodes = {node["id"]: node for node in graph["nodes"]}
    edits = {
        94: ("Trellis2UpsampleStage", [1024]),
        241: ("RemeshMesh", [192]),
        186: ("DecimateMesh", [50000]),
        288: ("PrimitiveInt", [1024]),
        233: ("BakeAmbientOcclusion", [512, 8]),
        224: ("BakeNormalMapFromMesh", [1024]),
        372 if multi else 322: ("Save3DAdvanced", ["3d/Pixal3D-" + ("multi" if multi else "axe")]),
    }
    for key, (expected, values) in edits.items():
        node = nodes[key]
        if node["type"] != expected:
            raise ValueError(f"Template changed at node {key}, expected {expected}")
        node["widgets_values"][: len(values)] = values
    if not multi:
        # Collapse the alternate TRELLIS.2 path so validation needs only Pixal3D.
        bypass = {314: (298, 0), 315: (298, 1), 318: (319, 0)}
        remove = {40, 299, 316, 317, *bypass}
        graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in remove]
        graph["links"] = [link for link in graph["links"] if link[3] not in remove]
        for node in graph["nodes"]:
            for output in node.get("outputs", []):
                output["links"] = []
        for link in graph["links"]:
            if link[1] in bypass:
                link[1:3] = bypass[link[1]]
            nodes[link[1]]["outputs"][link[2]]["links"].append(link[0])
        nodes[313]["widgets_values"][0] = (
            "Pixal3D single image. Load a photo of one object in node 122."
        )
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("templates", type = Path)
    parser.add_argument("destination", type = Path)
    args = parser.parse_args()
    args.destination.mkdir(parents = True, exist_ok = True)
    for multi, source, name in [
        (False, "trellis2_image_to_model", "Single Image"),
        (True, "multi_views", "Four Views"),
    ]:
        path = args.templates / f"3d_pixal3d_{source}.json"
        workflow = preset(json.loads(path.read_text(encoding = "utf-8")), multi)
        target = args.destination / f"Pixal3D - {name} (Mac).json"
        if target.exists():
            if json.loads(target.read_text(encoding = "utf-8")) == workflow:
                continue
            raise SystemExit(
                f"Keeping existing changes in {target}. Choose a new destination to regenerate."
            )
        with target.open("x", encoding = "utf-8") as out:
            json.dump(workflow, out, indent = 2)
