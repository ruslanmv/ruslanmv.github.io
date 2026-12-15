# Research pages — review before production
Two public-facing research direction pages (not published findings), implemented on the SEO branch. Shared layout and CSS, four original editable SVG illustrations (two hero compositions, two scientific diagrams). Existing generated raster art remains on homepage and Labs; social previews use existing WebP. No private repository links, measurements, manuscript text, publication claims, or live robot operations. No new dependencies.

## Local acceptance
Run `bundle exec jekyll build` then `python3 scripts/check_research_pages.py _site` and the existing SEO check. Use `bundle exec jekyll serve`; open both /research/ URLs via homepage and Labs. Check 320, 390, 768 and 1440 widths, keyboard focus, headings, image load, in-page navigation, no horizontal overflow, and readable diagrams. Check sitemap, canonical URLs, distinct title/description, WebPage and Person schema with rendered JSON-LD. No production publish until owner review. Existing branch workflow may have external side effects; use local validation.

The SVGs are conceptual illustrations; methods and milestones are proposed, not completed research. Full Jekyll build is not established by static checks or isolated mockups.
