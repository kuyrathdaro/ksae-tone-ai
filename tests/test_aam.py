import pytest

from ksae_tone.aam import convert, normalize_chord_label, read_arff_chords
from ksae_tone.chords import format_chord, parse_chord
from ksae_tone.data import read_lab

SAMPLE_BEATINFO = """% AAM beatinfo annotation
@relation beatinfo

@attribute time numeric
@attribute beat numeric
@attribute chord string

@data
0.50,1,'C:maj'
1.00,2,'C:maj'
1.50,3,'G/B'
2.00,4,'A:min7'
2.50,1,'BASS NOTE EXCEPTION'
3.00,2,'Fmaj7'
"""


@pytest.mark.parametrize(
    ("raw", "expected_rich"),
    [
        ("N", "N"),
        ("BASS NOTE EXCEPTION", "N"),
        ("?", "N"),
        ("N.C.", "N"),
        ("C:maj", "C"),
        ("G:maj/3", "G/B"),
        ("G:maj/B", "G/B"),
        ("G/B", "G/B"),
        ("Am", "Am"),
        ("F#m7", "F#m7"),
        ("Am7/G", "Am7/G"),
        ("Cmaj7", "Cmaj7"),
        ("Gsus4", "Gsus4"),
        ("Gm7b5", "Gm7b5"),
    ],
)
def test_normalize_chord_label(raw, expected_rich):
    harte = normalize_chord_label(raw)
    assert format_chord(*parse_chord(harte), mode="rich") == expected_rich


def test_read_arff_chords_merges_beats_and_adds_leading_n(tmp_path):
    arff = tmp_path / "0001_beatinfo.arff"
    arff.write_text(SAMPLE_BEATINFO, encoding="utf-8")
    segments = read_arff_chords(arff)
    assert segments == [
        (0.0, 0.5, "N"),
        (0.5, 1.5, "C:maj"),
        (1.5, 2.0, "G:maj/3"),
        (2.0, 2.5, "A:min7"),
        (2.5, 3.0, "N"),
        (3.0, 3.5, "F:maj7"),
    ]


def test_convert_writes_mix_lab_files_and_is_atomic_on_error(tmp_path):
    (tmp_path / "ann/0001_beatinfo.arff").parent.mkdir(parents=True)
    (tmp_path / "ann/0001_beatinfo.arff").write_text(SAMPLE_BEATINFO, encoding="utf-8")
    (lab,) = convert(tmp_path / "ann", tmp_path / "labels")
    assert lab.name == "0001_mix.lab"
    parsed = read_lab(lab)
    assert format_chord(*parsed[2][2], mode="rich") == "G/B"

    # Bad file prevents writing any output.
    (tmp_path / "bad_ann").mkdir()
    (tmp_path / "bad_ann/0001_beatinfo.arff").write_text(SAMPLE_BEATINFO, encoding="utf-8")
    (tmp_path / "bad_ann/0002_beatinfo.arff").write_text(
        "@attribute time numeric\n@attribute chord string\n@data\n0.0,NOT_A_CHORD\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="0002_beatinfo.arff"):
        convert(tmp_path / "bad_ann", tmp_path / "bad_out")
    assert not (tmp_path / "bad_out").exists()


def test_empty_folder_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No AAM"):
        convert(tmp_path, tmp_path / "labels")
