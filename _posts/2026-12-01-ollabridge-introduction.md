---
title: "Use Your Own GPU From Anywhere — Without Opening a Single Port"
excerpt: "Your model runs beautifully on the machine at home. The moment you leave the house, it might as well not exist. OllaBridge fixes that in about a minute — with nothing opened on your router and your prompts staying yours."
description: "A friendly introduction to OllaBridge: turn the computer you already own into a private, OpenAI-compatible API with two commands, then reach it from your phone or laptop anywhere through an outbound-only relay. What it does, what stays private, how it was tested, and where it falls short."
date: 2026-12-01
permalink: /blog/ollabridge-use-your-gpu-from-anywhere/
header:
  image: /assets/images/posts/2026-12-01-ollabridge-introduction/banner.jpg
  teaser: /assets/images/posts/2026-12-01-ollabridge-introduction/teaser.jpg
  caption: "Your models stay on your machine. Your apps reach them from anywhere."
tags:
  - ollabridge
  - ollama
  - local-llm
  - self-hosted
  - privacy
  - openai-api
  - python
---

You did everything right.

You bought a decent graphics card, installed Ollama, pulled a model, and typed your first question. The answer came back in a second. No API key. No bill. Nobody reading your prompts. It felt like the future.

Then you went to a café with your laptop, opened the app you were building, and realised the model was sitting on a desk at home, completely unreachable.

That's the gap this post is about. Here's the plan: look at the three usual ways people cross it and what each one costs, then set up **OllaBridge** — first on your own machine in about a minute, then reachable from anywhere without opening a single port. At the end I'll show you exactly how it was tested, and where it still falls short.

Code: [github.com/ruslanmv/ollabridge](https://github.com/ruslanmv/ollabridge) (open source, MIT)

## The Usual Options

When your model lives at home and you don't, people usually reach for one of three things.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/three-options.svg" alt="Three cards: open a port, run a VPN, use a hosted API — each with its cost — and below them OllaBridge, where the PC dials out." style="width:100%">
  <figcaption>Each of the usual options costs you something: safety, effort, or privacy.</figcaption>
</figure>

**Open a port.** Your router starts letting the internet in. It works, and anyone else who finds that port can reach it too.

**Run a VPN.** Much safer, but every device you own needs it, it has to stay up, and it is one more service to maintain.

**Give up and use a hosted API.** The easiest by far. It's also the one that quietly undoes the reason you went local: your prompts leave your machine again, and every token is metered.

Each of these works. Each also asks you to give up something — safety, time or privacy — just to use a computer you already own.

## One Minute to a Private API

Let's start at home. Two commands:

```bash
pip install ollabridge
ollabridge start
```

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/terminal-start.png" alt="Terminal: ollabridge start prints 'Gateway Ready', the dashboard URL, the local API address, the health URL and an API key (hidden)." style="width:100%">
  <figcaption>A real start on a test machine with no Ollama installed (hence <code>--no-setup</code>). The key is hidden here; yours is printed in full.</figcaption>
</figure>

OllaBridge now serves an **OpenAI-compatible API** on your machine at `http://localhost:11435/v1`, in front of your local models, and it printed a key. That's the whole setup.

And because it speaks the same language as OpenAI, the code you already have just works. Change the address, keep everything else:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11435/v1",
    api_key="sk-ollabridge-...",   # printed by `ollabridge start`
)

reply = client.chat.completions.create(
    model="llama3.1",
    messages=[{"role": "user", "content": "Hello from my own GPU!"}],
)
print(reply.choices[0].message.content)
```

The same goes for LangChain, Node.js or plain `curl`. Think of OllaBridge as a universal power adapter: your apps plug into the familiar socket, and the electricity comes from your own machine.

In this mode **nothing leaves your computer** — no cloud login, no telemetry, no prompt logging.
{: .notice--info }

There's also a dashboard at `http://localhost:11435/ui`, where you can see your models, download new ones from the Ollama library or Hugging Face, and decide who may use what.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/dashboard.png" alt="The OllaBridge dashboard: models, devices, providers and the cloud relay in one view." style="width:100%">
  <figcaption>The dashboard: your models, devices, providers and the cloud link, live in one place.</figcaption>
</figure>

## Reaching It From Anywhere

Now the café problem. This is where OllaBridge does something different from the three bad options: **it turns the connection around.**

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/dial-out.svg" alt="Your app sends an HTTPS request to the OllaBridge relay; your PC keeps an outbound WebSocket open to the relay; the request travels through it to your local model and back. Nothing listens on your network." style="width:100%">
  <figcaption>Your PC calls out, the way your browser opens a website. Nothing at home is waiting for strangers.</figcaption>
</figure>

Instead of the internet reaching in, your PC **dials out** to a relay and keeps that line open. When your phone asks a question, the relay passes it down the line your PC already opened, your model answers, and the answer comes back the same way.

Picture a hotel switchboard. Guests don't need your room's direct line — they call the front desk, and the desk patches them through to the phone you already picked up. Your room never had a public number.

Turning it on takes a minute. Open the dashboard, go to **Cloud**, click **Link to Cloud**, and confirm a short code — like pairing a TV. Your PC connects as soon as you approve.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/cloud.png" alt="The Cloud page in the OllaBridge dashboard: connection status, shared models and device identity." style="width:100%">
  <figcaption>The Cloud page: whether you're connected, and exactly which models your apps can see.</figcaption>
</figure>

From the terminal, `ollabridge login` does the same pairing — just restart `ollabridge start` afterwards, because the gateway connects when it starts.
{: .notice--info }

Then choose what to share. Every model has its own switches, and **only the ones you turn on for Cloud are visible to your apps**; the rest stay private to your PC.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/models-access.png" alt="Per-model sharing switches: This PC, LAN, Cloud, allowed apps and routing. One model is published to the cloud; the others stay private." style="width:100%">
  <figcaption>Share exactly one model with exactly one app, if that's what you want. Nothing is shared by default.</figcaption>
</figure>

Finally, pair your app with the code from the Cloud's **Device Pairing** page and point it at `https://app.ollabridge.com` — another OpenAI-compatible address. That's it: your phone is now talking to the graphics card on your desk.

## What Stays Private

"Private" is an easy word to put on a website, so here it is in detail.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/privacy.svg" alt="Four rows: local mode sends nothing; the cloud link shares metadata only; prompt history, keys, documents and memory never sync unless switched on; the local-private alias fails instead of using a hosted model." style="width:100%">
  <figcaption>Written down in <a href="https://github.com/ruslanmv/ollabridge/blob/master/docs/PRIVACY.md">PRIVACY.md</a>, and checked automatically (more on that below).</figcaption>
</figure>

The rule I care about most is the last one. If you send a request to the `local-private` alias and your PC is switched off, **you get an error.** You do not get a polite answer from somebody else's server instead. A private request that "helpfully" falls back to the cloud isn't private.

## How I Tested It

I don't want you to take any of this on trust, so here's what was actually measured — with links to the evidence.

<figure>
  <img src="/assets/images/posts/2026-12-01-ollabridge-introduction/four-checks.svg" alt="Four tests: six clean installs pass; median time through the gateway fell from 16.0 to 6.1 ms; a canary prompt is found in no log, database or network call; eleven of eleven end-to-end checks pass." style="width:100%">
  <figcaption>Four things I checked, each one repeatable.</figcaption>
</figure>

**It installs cleanly.** In fresh Python 3.10, 3.11 and 3.12 containers — from PyPI and from source — all six installs start and answer. ([evidence](https://github.com/ruslanmv/ollabridge/blob/master/docs/evidence/2026-12-11-clean-install.md))

**It stays out of the way.** Sending the same request directly and through OllaBridge, 300 times and three runs over, the gateway adds a median of **6.1 ms** — down from 16.0 ms before I profiled it and fixed what I found. With eight requests at once it handles about **195 a second**. ([benchmarks](https://github.com/ruslanmv/ollabridge/blob/master/docs/BENCHMARKS.md))

**It doesn't leak.** I send a unique "canary" prompt through it, then search every log and database for it and trap every outgoing connection. The canary turns up nowhere, and in local mode nothing leaves. This check runs automatically on every change. ([the check](https://github.com/ruslanmv/ollabridge/blob/master/benchmarks/privacy_check.py))

**It works end to end.** Two users, two PCs, real pairing through the relay, and a fake "hosted" provider that writes down every call it receives. All **11 checks** pass: each user reaches only their own PC, a private request with the PC switched off fails with **zero** hosted calls, devices reconnect after the relay restarts, a revoked device stays out, and answers stream word by word. (The relay is a separate, private service, so this one is described rather than linked.)

The speed test uses a fake model that answers instantly, so it measures OllaBridge's own cost — not how fast your model thinks. With a real model, the model's time dominates.
{: .notice--warning }

## Limitations

- **The tests use fake models.** They prove the plumbing — routing, privacy, transport — not model quality or real-world latency.
- **One machine, over localhost.** Real networks, NAT and long distances weren't part of these measurements.
- **The relay (OllaBridge Cloud) is a hosted service and not open source.** The gateway on your PC is.
- **It's a young project.** I can show you verified behaviour, not a big user base. Which brings me to you.

## Try It

Here's the most useful thing you could do: install it on your own machine and tell me how it went — what worked, what was confusing, what broke.

1. `pip install ollabridge && ollabridge start`
2. Call it from any OpenAI SDK.
3. Optional: link it to the cloud from the dashboard and try it from your phone.

The full steps are in [TRY_IT.md](https://github.com/ruslanmv/ollabridge/blob/master/docs/TRY_IT.md), and the [install report](https://github.com/ruslanmv/ollabridge/issues/new?template=install-report.yml) takes two minutes. A report that says "everything just worked" is as valuable as a bug report.

Your GPU is already paid for. It might as well come with you.

*Next in this series: what broke when I gave a code-repair agent a real LLM — and how the safety checks caught every bad patch.*

