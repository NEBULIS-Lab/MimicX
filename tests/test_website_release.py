import hashlib
from html.parser import HTMLParser
import json
import struct
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts.build_website_results import build
from scripts.package_website_media import MEDIA, PROMPT_MEDIA

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "docs"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.ids.add(attrs.get("id", ""))
        self.targets.extend(attrs[key] for key in ("href", "src", "poster") if key in attrs)


def test_website_local_links_and_fragments_exist():
    parser = Links()
    parser.feed((WEBSITE / "index.html").read_text())
    for target in parser.targets:
        url = urlsplit(target)
        if url.scheme or url.netloc:
            continue
        if url.path:
            assert (WEBSITE / unquote(url.path)).is_file(), target
        elif url.fragment:
            assert url.fragment in parser.ids, target


def test_media_match_source_manifest():
    directory = WEBSITE / "assets/media"
    records = json.loads((directory / "manifest.json").read_text())
    assert {row['file'] for row in records} == set(MEDIA) | set(PROMPT_MEDIA)
    for row in records:
        content = (directory / row["file"]).read_bytes()
        assert len(content) == row["bytes"]
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
    for task in ("tennis", "football", "dance", "kungfu"):
        for method in ("fixed", "ours"):
            assert (directory / f"{task}-{method}.mp4").is_file()


def test_website_tables_are_generated_from_all_core_tasks(tmp_path):
    source = (WEBSITE / "index.html").read_text()
    page = tmp_path / "index.html"
    page.write_text(source)
    build(page, WEBSITE / "assets/results")
    assert page.read_text() == source, "Rebuild the website after changing numerical CSVs"
    table = source.split('<tbody id="core-results">')[1].split('</tbody>')[0]
    assert table.count('<tr') == 8
    for task in ("Tennis Swing", "Football Juggling", "Dance Sequence", "Kung Fu Sequence"):
        assert table.count(task) == 2


def test_results_are_website_only_and_template_has_no_trackers():
    assert not (ROOT / "benchmarks").exists()
    assert not (ROOT / "results").exists()
    assert "Result Snapshot" not in (ROOT / "README.md").read_text()
    source = (WEBSITE / "index.html").read_text()
    assert "RoboSplat" in (WEBSITE / "WEBSITE.md").read_text()
    assert "RoboSplat" not in source
    assert "googletagmanager" not in source
    assert "google-analytics" not in source


def test_core_asset_manifest_is_path_free():
    payload = json.loads((ROOT / "mimicx/configs/paper/core_inputs.json").read_text())
    assert len(payload["tasks"]) == 4
    assert len(payload["assets"]) == 22
    assert payload["seeds"] == [101, 202, 303]
    paths = {row["path"] for row in payload["assets"]}
    for row in payload["assets"]:
        assert not Path(row["path"]).is_absolute()
        assert ".." not in Path(row["path"]).parts
        assert len(row["sha256"]) == 64
    for task in payload["tasks"]:
        for key in ("motion_file", "base_checkpoint", "hloop_checkpoint"):
            assert task[key] in paths


def test_huggingface_links_are_in_header_and_resources():
    source = (WEBSITE / "index.html").read_text()
    header = source.split('<nav class="top-nav"')[1].split('</nav>')[0]
    resources = source.split('id="resources"')[1].split('</footer>')[0]
    for url in ("https://huggingface.co/Shuaijun/MimicX-Policies",
                "https://huggingface.co/datasets/Shuaijun/MimicX-Assets"):
        assert f'href="{url}"' in header
        assert f'href="{url}"' in resources
    rendered = 'href="https://github.com/NEBULIS-Lab/MimicX/blob/main/docs/REPRODUCIBILITY.md"'
    assert rendered in header and rendered in resources
    assert (WEBSITE / "REPRODUCIBILITY.md").is_file()


def test_published_arxiv_links_are_in_header_footer_and_readme():
    source = (WEBSITE / "index.html").read_text()
    for section in (source.split('<nav class="top-nav"')[1].split('</nav>')[0],
                    source.split('<footer')[1].split('</footer>')[0]):
        assert 'href="https://arxiv.org/abs/2610.09055"' in section
    assert "paper link coming soon" not in source
    assert "https://example.com" not in source
    readme = (ROOT / "README.md").read_text()
    assert "https://arxiv.org/abs/2610.09055" in readme
    assert "eprint={2610.09055}" in readme


def test_static_hero_clean_workflow_and_four_result_plots():
    source = (WEBSITE / "index.html").read_text()
    hero = source.split('<header')[1].split('</header>')[0]
    assert '<video' not in hero
    assert 'id="hero-image"' in hero
    assert 'id="method-overview"' in source
    primary = source.split('class="rx-plot-grid">', 1)[1].split('<div class="rx-table-heading">', 1)[0]
    assert primary.count('data-plot=') == 5 and 'data-plot="matched-world"' in primary
    history = source.split('class="rx-data history-evidence"', 1)[1].split('</details>', 1)[0]
    assert 'data-plot="direct-tennis"' in history and 'direct-tennis' not in primary
    assert 'Inspect the method. Run the loop.' not in source
    assert 'hero-video' not in (WEBSITE / 'assets/js/mimicx.js').read_text()
    for name in ('stage-human.png', 'stage-world.png', 'stage-reference.png'):
        assert MEDIA[name].endswith('__ALPHA.png')
    assert all('PIPELINE__V9__' not in value for value in MEDIA.values())


def test_transparent_workflow_derivatives_have_recorded_sources():
    directory = WEBSITE / 'assets/media'
    records = {r['file']: r for r in json.loads((directory / 'manifest.json').read_text())}
    for name in ('stage-human.png', 'stage-world.png', 'stage-reference.png'):
        content = (directory / name).read_bytes()
        assert content[:8] == b'\x89PNG\r\n\x1a\n'
        assert struct.unpack('>II', content[16:24]) == (1200, 900)
        assert content[25] == 6, 'Workflow PNG must retain RGBA transparency'
        assert len(records[name]['source_sha256']) == 64
        assert len(records[name]['alpha_bounds']) == 4


def test_author_brand_and_favicons():
    directory = WEBSITE / 'assets/branding'
    for row in json.loads((directory / 'manifest.json').read_text()):
        payload = (directory / row['file']).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == row['sha256']
        assert payload[25] == 6, 'Brand assets must preserve RGBA'
    html = (WEBSITE / 'index.html').read_text()
    assert 'class="brand-full-logo"' in html
    assert 'assets/branding/mimicx-full-logo.web.svg' in html
    assert 'class="brand-text"' not in html
    assert 'class="brand-i"' not in html
    assert 'MimicX: Policy-in-the-Loop Supervision Refinement' in html
    assert 'assets/branding/favicon-32.png' in html
    assert 'assets/branding/favicon-192.png' in html
    assert (WEBSITE / 'assets/fonts/Montserrat-OFL.txt').is_file()


def test_rebuild_preserves_approved_hero_and_footer():
    source = (WEBSITE / 'index.html').read_text()
    for start, end, expected in (
        ('<footer', '</footer>', 'aba683588e371d4cc0beaf2af5a9ecb20a6b39e91a07f88026e87f560c52700c'),
    ):
        section = source.split(start, 1)[1].split(end, 1)[0]
        # The publication URL changed; the approved footer layout is preserved.
        section = section.replace("https://arxiv.org/abs/2610.09055",
                                  "https://github.com/NEBULIS-Lab/shuaijun-ICLR-paper-MimicX")
        section = section.replace("https://github.com/NEBULIS-Lab/MimicX/blob/main/docs/REPRODUCIBILITY.md",
                                  "REPRODUCIBILITY.md")
        assert hashlib.sha256(section.encode()).hexdigest() == expected


def test_research_themes_and_real_method_artwork():
    html = (WEBSITE / 'index.html').read_text()
    assert 'data-theme="dark"' in html
    assert 'id="theme-toggle"' in html
    assert 'overview-placeholder' not in html
    assert 'Illustration in preparation' not in html
    assert html.count('data-policy-task=') == 12
    assert 'id="baseline-select"' not in html
    css = (WEBSITE / 'assets/css/research.css').read_text()
    assert '[data-theme="light"]' in css
    assert '.hero-scene' not in css and 'footer {' not in css
    directory = WEBSITE / 'assets/media/research'
    for row in json.loads((directory / 'manifest.json').read_text()):
        assert hashlib.sha256((directory / row['file']).read_bytes()).hexdigest() == row['sha256']
    for name in ('sun', 'moon', 'play', 'pause', 'rotate-ccw', 'arrow-up-right'):
        assert '<svg' in (WEBSITE / f'assets/icons/lucide/{name}.svg').read_text()
