"""Contracts for the split Hugo blog. No network or newsletter account required."""
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def blog(tmp_path_factory):
    out = tmp_path_factory.mktemp("blog")
    subprocess.run(["hugo", "--config", "hugo-blog.toml", "--destination", str(out),
                    "--panicOnWarning"], cwd=ROOT, check=True, capture_output=True, text=True)
    return out


def test_feed_matches_published_archive(blog):
    channel = ET.parse(blog / "index.xml").find("channel")
    items = channel.findall("item")
    assert items and channel.findtext("link") == "https://blog.eleuther.ai/"
    links = [item.findtext("link") for item in items]
    assert len(set(links)) == len(items)
    for item in items:
        assert item.findtext("guid") == item.findtext("link")
        assert item.findtext("pubDate") and item.findtext("title")
        path = urlsplit(item.findtext("link")).path.strip("/")
        post = (blog / path / "index.html").read_text()
        assert 'data-post-body' in post and 'data-alert="email"' in post
        assert 'href="/index.xml"' in post
        assert 'data-host="blog.eleuther.ai"' in post
        for tag in item.findall("category"):
            assert f'data-topic="{tag.text}"' in post
    assert len(items) == sum('data-post-body' in p.read_text() for p in blog.glob("*/index.html"))


def test_search_on_every_archive_page(blog):
    count = len(ET.parse(blog / "index.xml").findall("channel/item"))
    for source in [blog / "index.html", blog / "archive/index.html", *blog.glob("page/*/index.html")]:
        html = source.read_text()
        if source == blog / "page/1/index.html":  # Hugo alias for the home page.
            assert 'url=/' in html
            continue
        assert 'type="search"' in html and 'value="tag"' in html
        index = html.split('<template id="post-index">')[1].split('</template>')[0]
        assert index.count('data-published=') == count
    assert 'nla-stability/' in (blog / 'tags/interpretability/index.html').read_text()


def test_public_posts_have_topics(blog):
    for path in (ROOT / 'content-blog').rglob("*.md"):
        if path.name == "_index.md":
            continue
        meta = yaml.safe_load(path.read_text().split("---", 2)[1])
        if meta.get("draft"):
            slug = path.parent.name if path.stem == 'index' else path.stem
            assert not (blog / slug.lower() / "index.html").exists()
        else:
            tags = meta.get("tags")
            assert isinstance(tags, list) and tags, path
            assert all(isinstance(t, str) and t.strip() for t in tags), path
            assert len(tags) == len(set(tags)), path
