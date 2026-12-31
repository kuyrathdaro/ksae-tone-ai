import json

import pytest

from pleng_chords.chords import label_to_id
from pleng_chords.data import read_lab
from pleng_chords.guitarset import convert

LEAD_SHEET = [(0.0, 2.5, "D#:maj"), (2.5, 2.5, "G:hdim7"), (5.0, 2.5, "C:min")]


def write_jams(path, chords=LEAD_SHEET):
    def chord(rows):
        data = [
            {"time": time, "duration": duration, "value": value, "confidence": None}
            for time, duration, value in rows
        ]
        return {"namespace": "chord", "data": data}

    path.parent.mkdir(parents=True, exist_ok=True)
    # Pitch contours store columns instead of rows, and the played chords come second.
    contour = {"namespace": "pitch_contour", "data": {"time": [], "value": []}}
    played = chord([(0.0, 7.5, "D#:maj(9)/5")])
    path.write_text(json.dumps({"annotations": [contour, chord(chords), played]}))


def test_convert_writes_lead_sheet_chords_named_after_the_audio(tmp_path):
    write_jams(tmp_path / "annotation/00_BN1-129-Eb_comp.jams")
    write_jams(tmp_path / "annotation/00_BN1-129-Eb_solo.jams")
    (lab,) = convert(tmp_path / "annotation", tmp_path / "labels")
    assert lab.name == "00_BN1-129-Eb_comp_mic.lab"
    assert read_lab(lab) == [
        (start, start + length, label_to_id(label)) for start, length, label in LEAD_SHEET
    ]
    (lab,) = convert(tmp_path / "annotation", tmp_path / "labels", audio="mix")
    assert lab.name == "00_BN1-129-Eb_comp_mix.lab"


@pytest.mark.parametrize("chords", [[], [(0.0, 1.0, "Cm")]])
def test_bad_annotations_are_named_and_nothing_is_written(tmp_path, chords):
    write_jams(tmp_path / "annotation/00_Funk1-97-C_comp.jams")
    write_jams(tmp_path / "annotation/01_Funk1-97-C_comp.jams", chords)
    with pytest.raises(ValueError, match="01_Funk1-97-C_comp.jams"):
        convert(tmp_path / "annotation", tmp_path / "labels")
    assert not (tmp_path / "labels").exists()


def test_a_folder_without_guitarset_files_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No GuitarSet"):
        convert(tmp_path, tmp_path / "labels")
