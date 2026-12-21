"""Static checks for checked-in ComfyUI workflows.

No GPU/ComfyUI runtime is needed to catch stale node IDs, broken graph links
or deprecated ten-slot LoRA serialization.
"""
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1] / "workflows"
FILES = sorted(ROOT.glob("*.json"))
RETIRED_TYPES = {
    "CcCKrea2VisualReference",
    "CcCKrea2VisionReference",
    "CcCKrea2AttentionRegion",
    "CcCKrea2ReferenceCache",
}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_workflow_graph_contract(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in data["nodes"]}
    links = {link[0]: link for link in data["links"]}

    for node in nodes.values():
        assert node["type"] not in RETIRED_TYPES, (path, node["type"])
        if node["type"] in {"CcCKrea2LoRAStack", "CcCKrea2LoRALoader"}:
            assert len(node.get("widgets_values", ())) == 15, (path, node["id"])
        if node["type"] == "CcCKrea2EditPromptCreator":
            assert len(node.get("widgets_values", ())) == 7, (path, node["id"])
            assert not any(socket["name"] == "reference_edit_image" for socket in node.get("inputs", ()))
        if node["type"] == "CcCKrea2Latent":
            values = node.get("widgets_values", ())
            assert len(values) == 13, (path, node["id"])
            assert values[3] in ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
            assert "preset_size" not in node.get("widgets_values_named", {})
            assert "geometry_policy" not in node.get("widgets_values_named", {})
        if node["type"] == "CcCKrea2TextToImage":
            values = node.get("widgets_values", ())
            assert len(values) == 8, (path, node["id"])
            assert values[2] in ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
        if node["type"] == "CcCKrea2Edit":
            # Edit exposes prompt, apply-patch and isolate-references (no legacy K/V toggle).
            assert len(node.get("widgets_values", ())) == 3, (path, node["id"])
        if node["type"] == "CcCKrea2Reference":
            assert len(node.get("widgets_values", ())) == 16, (path, node["id"])
        for index, socket in enumerate(node.get("inputs", ())):
            link_id = socket.get("link")
            if link_id is not None:
                assert link_id in links, (path, node["id"], socket)
                assert links[link_id][3:5] == [node["id"], index], (path, node["id"], socket)
        for index, socket in enumerate(node.get("outputs", ())):
            for link_id in socket.get("links") or ():
                assert link_id in links, (path, node["id"], link_id)
                assert links[link_id][1:3] == [node["id"], index], (path, node["id"], link_id)
    for link in links.values():
        _, src, output, dst, input_index, _ = link
        assert src in nodes and dst in nodes, (path, link)
        assert output < len(nodes[src].get("outputs", ())), (path, link)
        assert input_index < len(nodes[dst].get("inputs", ())), (path, link)

def test_workflow_directory_has_all_eleven_numbered_examples():
    names = [p.name for p in FILES]
    assert len(names) == 11
    assert [name[:2] for name in names] == [f"{i:02d}" for i in range(1, 12)]


# Repository examples must never include filenames copied from a user's
# ComfyUI workspace. Only these explicitly generic dummy names are allowed.
DUMMY_IMAGE_FILENAMES = {
    "scene.jpg",
    "subject.jpg",
    "source.jpg",
    "outfit.jpg",
    "inspiration.jpg",
    "environment_2.jpg",
    "props_lighting.jpg",
}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_workflow_load_images_use_only_dummy_filenames(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for node in data["nodes"]:
        if node["type"] != "LoadImage":
            continue
        values = node.get("widgets_values", [])
        assert values, (path, node["id"], "Missing dummy image filename")
        assert values[0] in DUMMY_IMAGE_FILENAMES, (
            path, node["id"], "Unexpected real image filename", values[0],
        )
        named = node.get("widgets_values_named", {})
        if "image" in named:
            assert named["image"] == values[0], (
                path, node["id"], "Named image must match dummy value",
            )
