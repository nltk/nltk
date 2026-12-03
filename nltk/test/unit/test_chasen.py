from nltk.corpus.reader.chasen import ChasenCorpusReader


def test_pos_only_keeps_sentence_boundaries_and_legacy_tags(tmp_path):
    rows = [
        "出る\tデル\t出る\t動詞-自立\t一段\t基本形",
        "猫\tネコ\t猫\t名詞-一般",
    ]
    (tmp_path / "sample.chasen").write_text("\n".join([*rows, "EOS", ""]), "utf-8")
    reader = ChasenCorpusReader(
        str(tmp_path), ["sample.chasen"], sent_splitter=lambda w: w[1].endswith("基本形")
    )
    expected = [("出る", "動詞-自立"), ("猫", "名詞-一般")]
    assert list(reader.tagged_words(pos_only=True)) == expected
    assert list(reader.tagged_sents(pos_only=True)) == [[word] for word in expected]
    assert list(reader.tagged_paras(pos_only=True)) == [[[word] for word in expected]]
    assert list(reader.tagged_words()) == [tuple(row.split("\t", 1)) for row in rows]
