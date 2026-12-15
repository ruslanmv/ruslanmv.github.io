#!/usr/bin/env python3
"""Check rendered personal identity metadata after a local Jekyll build."""
import argparse
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

ORIGIN = "https://ruslanmv.com"
PERSON = ORIGIN + "/about/#person"
ABOUT = ORIGIN + "/about/"
PROFILES = {
    "https://orcid.org/0000-0001-6754-4238",
    "https://scholar.google.com/citations?user=rWBrOpwAAAAJ",
    "https://inspirehep.net/authors/1073175",
}
class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.path = path
        self.canonicals, self.nodes, self.images = [], [], []
        self.description, self.og_description = [], []
        self.capture = False
        self.buffer = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "link" and "canonical" in a.get("rel", "").split():
            self.canonicals.append(a.get("href"))
        if tag == "meta" and a.get("name") == "description":
            self.description.append(a.get("content"))
        if tag == "meta" and a.get("property") == "og:description":
            self.og_description.append(a.get("content"))
        if tag == "meta" and a.get("property") == "og:image":
            self.images.append(a.get("content"))
        if tag == "script" and a.get("type") == "application/ld+json":
            self.capture = True
            self.buffer = []

    def handle_data(self, data):
        if self.capture:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.capture:
            self.capture = False
            obj = json.loads("".join(self.buffer))
            for node in obj if isinstance(obj, list) else [obj]:
                self.nodes.extend(node.get("@graph", [node]))

    def typed(self, kind):
        return [n for n in self.nodes if n.get("@type") == kind]

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def resolve(root, path):
    return next((p for p in (root / path / "index.html", root / (path + ".html"))
                 if p.is_file()), None)

def validate(root):
    paths = {"home": root / "index.html", "about": resolve(root, "about"),
             "labs": resolve(root, "labs"), "publications": resolve(root, "publications")}
    check(all(p is not None and p.is_file() for p in paths.values()), "Missing built pages")
    pages = {name: Page(p) for name, p in paths.items()}
    for name, p in pages.items():
        check(len(p.canonicals) == 1, f"{name}: expected one canonical")
        check(urlparse(p.canonicals[0]).netloc == "ruslanmv.com", f"{name}: wrong host")
        check(len(p.description) == 1 and p.description[0], f"{name}: missing description")
        check(len(p.og_description) == 1 and p.og_description[0], f"{name}: missing OG description")
        check(len(p.images) == 1 and urlparse(p.images[0]).path not in ("", "/"), f"{name}: invalid OG image")
        people = [x for x in p.typed("Person") if x.get("@id") == PERSON]
        check(len(people) == 1, f"{name}: expected one stable Person")
        check(PROFILES <= set(people[0].get("sameAs", [])), f"{name}: missing research profiles")
        check(people[0].get("url") == ABOUT, f"{name}: incorrect biography URL")
        check(not p.typed("Organization"), f"{name}: unexpected duplicate Organization")
        if name != "about":
            check(not p.typed("ProfilePage"), f"{name}: unexpected ProfilePage")
    profile = pages["about"].typed("ProfilePage")
    check(len(profile) == 1 and profile[0]["mainEntity"]["@id"] == PERSON, "About profile not linked")
    check(pages["about"].canonicals == [ABOUT], "About canonical changed")
    post = None
    for slug in ("ollabridge-use-your-gpu-from-anywhere", "real-llm-repair-agent",
                 "twelve-things-coding-agents-must-not-do"):
        path = resolve(root, "blog/" + slug)
        check(path is not None, f"Missing existing article URL: {slug}")
        post = Page(path)
        check(len(post.canonicals) == 1, f"{slug}: duplicate canonical")
        article = post.typed("BlogPosting")
        check(len(article) == 1 and article[0]["author"]["@id"] == PERSON and
              article[0]["author"]["url"] == ABOUT, f"{slug}: wrong author identity")
        check(article[0]["mainEntityOfPage"]["@id"] == post.canonicals[0], f"{slug}: canonical mismatch")
    sitemap = ET.parse(root / "sitemap.xml")
    urls = {x.text for x in sitemap.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc")}
    for p in pages.values():
        check(p.canonicals[0] in urls, f"Sitemap missing {p.canonicals[0]}")
    check('id="scientific-research"' in paths["labs"].read_text(encoding="utf-8"), "Missing research section")
    print("PASS: four public pages, three existing posts, identity graph, canonicals, images and sitemap.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", nargs="?", default="_site", type=Path)
    validate(parser.parse_args().site)
