from types import SimpleNamespace

from celluniverse_napari_app.editor.frame_information import frame_information


def cell(node, parent="", category="mature", pair="", label=""):
    return SimpleNamespace(source_node_id=node, source_parent_id=parent, category=category,
                           pair_id=pair, object_category=label)


def test_two_daughters_count_once_and_abnormal_is_separate():
    mother = cell("A")
    daughters = [cell("B", "A", "split", "pair"), cell("C", "A", "split", "pair")]
    abnormal = cell("D", label="Abnormal Spheroid")
    assert frame_information("Pos3", 4, daughters + [abnormal], [mother]) == (
        "Pos3 · Frame 4 · 2 cells · 1 division · 1 abnormal spheroid")
    assert frame_information("Pos3", 5, [cell("B", "A"), cell("C", "A")], daughters) == "Pos3 · Frame 5 · 2 cells"
