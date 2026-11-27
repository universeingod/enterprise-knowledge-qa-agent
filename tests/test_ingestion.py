from kb_agent.ingestion import split_chunks, parse_file

def test_split_long_text():
    text = "这是一段用于测试切分的一段话。" * 50
    chunks = split_chunks(text)
    assert len(chunks) > 1

def test_split_short_text():
    text = "短文本"
    chunks = split_chunks(text)
    assert len(chunks) == 1

def test_parse_md():
    result = parse_file("data/docs/报销制度.md")
    assert len(result) == 1
    page_num, text = result[0]
    assert page_num == 1
    assert "差旅费" in text
    