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


def test_initializer_tab_title_identifies_numeric_sequences_and_gallery_names():
    from pathlib import Path
    from types import SimpleNamespace
    from celluniverse_napari_app.editor.frame_information import initializer_tab_title

    for sequence in ("01", "02"):
        source = Path("/datasets/C.elegans embryo") / sequence
        image = source / "t001.tif"
        assert initializer_tab_title(SimpleNamespace(), image, source) == f"C.elegans embryo · {sequence}"
        assert initializer_tab_title(SimpleNamespace(_tab_gallery_title="C. elegans"),
                                     image, source) == f"C. elegans · {sequence}"
