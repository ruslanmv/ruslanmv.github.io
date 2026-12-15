#!/usr/bin/env python3
"""Check the two research pages after a Jekyll build (stdlib only)."""
import argparse
import json
from html.parser import HTMLParser
from pathlib import Path
import xml.etree.ElementTree as ET

ROUTES = ("distributed-intelligence", "trustworthy-autonomy")
ORIGIN = "https://ruslanmv.com"
ANCHORS = {"overview", "architecture", "methodology", "evaluation", "progress", "collaboration"}

class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.images, self.canonicals, self.desc, self.nodes = [], [], [], [], [], []
        self.h1 = 0
        self.capture = False
        self.buffer = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])
        if tag == "h1":
            self.h1 += 1
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag == "img":
            self.images.append(a)
        if tag == "link" and "canonical" in a.get("rel", "").split():
            self.canonicals.append(a.get("href"))
        if tag == "meta" and a.get("name") == "description":
            self.desc.append(a.get("content"))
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

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def validate(root):
    urls = {x.text for x in ET.parse(root / "sitemap.xml").findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc")}
    home, labs = Page(root / "index.html"), Page(root / "labs/index.html")
    descriptions = []
    for slug in ROUTES:
        route = f"/research/{slug}/"
        p = Page(root / route.strip("/") / "index.html")
        check(p.canonicals == [ORIGIN + route], f"{slug}: canonical")
        check(p.h1 == 1, f"{slug}: expected one h1")
        check(ANCHORS <= set(p.ids), f"{slug}: missing sections")
        check(all(p.ids.count(a) == 1 for a in ANCHORS), f"{slug}: duplicate sections")
        check(all("#" + a in p.links for a in ANCHORS), f"{slug}: section navigation")
        check(route in home.links and route in labs.links, f"{slug}: incoming links")
        check(ORIGIN + route in urls, f"{slug}: sitemap")
        check(len(p.desc) == 1 and p.desc[0], f"{slug}: description")
        descriptions.extend(p.desc)
        research_images = [x for x in p.images if x.get("src", "").startswith("/assets/images/research/")]
        check(len(research_images) == 2, f"{slug}: expected hero and diagram")
        for img in research_images:
            check(bool(img.get("alt")), f"{slug}: alt")
            ET.parse(root / img["src"].lstrip("/"))
        web = [n for n in p.nodes if n.get("@type") == "WebPage" and n.get("url") == ORIGIN + route]
        check(len(web) == 1 and web[0].get("author", {}).get("@id") == ORIGIN + "/about/#person", f"{slug}: WebPage author")
        check(not any(n.get("@type") in ("ScholarlyArticle", "BlogPosting") for n in p.nodes), f"{slug}: misleading article schema")
        check(not any("github.com/ruslanmv/cpu-shard-llm" in a or "github.com/ruslanmv/autoself-ros-mas" in a for a in p.links), f"{slug}: private research link")
    check(len(set(descriptions)) == 2, "Research descriptions must be distinct")
    print("PASS: research pages, incoming links, anchors, canonical, sitemap, SVGs and identity schema.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", nargs="?", type=Path, default=Path("_site"))
    validate(parser.parse_args().site)
