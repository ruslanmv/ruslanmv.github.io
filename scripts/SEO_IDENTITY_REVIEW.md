# Personal identity and research visibility — branch review
Date: 2026-12-15. Scope: chatgpt/seo-identity-improvements only; no production push or publication. Baseline 9b12ff13f3cc500d04d1eb85cc09b3ecd17febae. This is a technical and editorial improvement, not a promise of search rank or Knowledge Panel.

## Changes
- Consistent public positioning: AI systems engineer and physicist (PhD), with existing Senior AI Engineer employment title retained in structured data. No new employer, degree, citation count or institutional affiliation claimed.
- One stable Person @id (/about/#person) and WebSite graph; ProfilePage only on About; BlogPosting author/publisher references the same identity. Explicit custom or multi-author posts do not inherit owner's article schema. No duplicate Organization entity for the personal site. Fix Liquid author assignment and absent-image handling; preserve article canonicals, dates and images. Academic links come from the existing publications page, not guessed profiles.
- Add a compact responsive homepage focus section, expand About, and organize Labs into public demonstrations and two research interests. Both CPU Shard LLM and AutoSelf repositories are private at review time: no private repository links, manuscript data, sandbox claims or experimental results disclosed. No new institution or established robotics safety claim.
- Deduplicate 6 repeated DOI entries on Publications, keeping first existing record; retain unique publications and existing thesis/peer review information. Existing mismatched dissertation link (label 10.13140/2.1.3616.5123 points to another DOI) needs owner verification; not silently corrected.
- Correct the OllaBridge repository link and remove unsupported "first" superlative in the GitPilot card.
- No changes to existing post URLs, article dates, robots rules, analytics, credentials, deployment workflows or dependencies.

## Validation
Before release, run from a clean checkout:
```sh
bundle install
bundle exec jekyll build
python3 scripts/check_identity_seo.py _site
```
Check desktop and 320/390/768px layouts, keyboard navigation, image and link loading. Use Google Rich Results Test and Schema Markup Validator on rendered About and one post. Confirm ORCID/Scholar/INSPIRE/ResearchGate profile ownership and metadata. Compare actual Search Console impressions/clicks before and after release over equal windows; do not claim indexing or ranking impact from static changes. Google guidance:
- https://developers.google.com/search/docs/appearance/structured-data/profile-page
- https://developers.google.com/search/docs/appearance/structured-data/article
- https://developers.google.com/search/docs/fundamentals/ai-optimization-guide

Static source checks only in authoring session. Full Jekyll build, rendered JSON-LD and browser tests pending because Jekyll/Liquid gems are unavailable locally. The existing audio workflow runs on pushes to page paths on any branch and can upload to R2. Branch-only commit uses [skip ci] to prevent unintended audio publication; do not carry that marker into production release. Run local tests first. No remote workflows manually dispatched. Owner controls all publication and merge decisions.

## Owner wording follow-up
Preserve the complete original site and homepage descriptions, existing Senior AI Engineer and agentic/multi-agent profile wording, homepage introductory text, About lead and Labs role labels. Add research interests rather than substituting a new identity. No change to prior teaser assets, articles or other SEO improvements. Full rendered-site validation remains pending.
