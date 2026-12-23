import pytest

from fakejob.external import evaluate

HEADER = "text,label,source,collected_on\n"


def test_evaluates_a_labelled_file(tmp_path):
    path = tmp_path / "postings.csv"
    path.write_text(
        HEADER + "Pay Rs. 999 registration fee.,1,x,2026-01-01\nWe never charge a fee.,0,x,2026-01-01\n"
    )
    result = evaluate(str(path))
    assert result["verdict_high"]["precision"] == 1.0
    assert result["verdict_high"]["recall"] == 1.0


@pytest.mark.parametrize(
    "content", [HEADER, "text,label\nhi,1\n", HEADER + "hi,maybe,x,y\n", HEADER + "hi,1,x,y\nhi,1,x,y\n"]
)
def test_rejects_bad_files(tmp_path, content):
    path = tmp_path / "postings.csv"
    path.write_text(content)
    with pytest.raises(SystemExit):
        evaluate(str(path))
