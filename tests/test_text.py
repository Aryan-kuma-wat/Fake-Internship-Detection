from fakejob.text import ngrams, tokenise


def test_links_contacts_and_money_become_placeholders():
    text = "Mail hr@corp.com, see https://corp.com/jobs, call +91 98765 43210, pay Rs. 1,500 or $20"
    tokens = tokenise(text)
    for placeholder, count in {"xxemail": 1, "xxurl": 1, "xxphone": 1, "xxmoney": 2}.items():
        assert tokens.count(placeholder) == count


def test_dataset_placeholders_match_real_links():
    assert tokenise("#URL_0a1b2c#") == tokenise("https://example.com")


def test_html_is_removed():
    assert tokenise("<p class='x'>Python</p>") == ["python"]


def test_ngrams():
    assert ngrams(["a", "b", "c"]) == ["a", "b", "c", "a b", "b c"]
    assert ngrams([]) == []
