---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch our StarCraft II bot beat the Very Hard AI in the real game, an AI drive SuperTuxKart laps it never saw, and bots win Battlesnake and Kaggle games. Every result honestly tested, with source code and models you can try."
excerpt: "Game experiments with real results, source code and models you can try."
lead: "I build small AIs that watch and play real games, then test them on levels they have never seen. Here is every experiment so far: the results, the videos, and the misses."
# Every video below is already public in the BOT-MMORPG-AI video dataset, pinned to one commit.
# Results are quoted from each video's tutorial.json and model card. Add new ones the same way.
video_base: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/575ef419d0a421036f89c1236c2cef9499f0ac96/tutorials/"
spotlight:
  kicker: "New · Filmed in the real game"
  game: StarCraft II
  title: "Can My AI Outsmart a StarCraft Bot?"
  text: "Our bot plays a whole game against StarCraft II's Very Hard AI, filmed in the real game window and cut to its fights. The video also says what didn't go well: a harder test round failed."
  facts:
    - value: "24/24"
      label: "final test vs Hard"
    - value: "19/24"
      label: "vs Very Hard (round failed)"
    - value: "2:21"
      label: "real game footage"
  folder: bot-starcraft2
  poster: /assets/images/ai-gaming/starcraft2-real.jpg
  captions: /assets/ai-gaming/starcraft2-en.vtt
  post: /blog/skyfleet-starcraft-ii
  more: https://huggingface.co/ruslanmv/autoteach-starcraft2-bot
video_groups:
  - id: plays
    label: "The AI plays"
    note: "It sees the game and makes the moves itself, tested on tracks, rooms and airports it never saw."
    videos:
      - game: FlightGear
        folder: autoteach-flightgear-play
        date: "2026-12-24T04:55"
        title: "Can AI Learn to Fly a Plane?"
        result: "Flies through gusts on its own: wings level 57% of the time in 9 test flights. Hands off: 6%."
        duration: "2:16"
        more: https://huggingface.co/ruslanmv/autoteach-flightgear-play
      - game: SuperTuxKart
        folder: autoteach-supertuxkart-play
        date: "2026-12-23T09:33"
        title: "Can AI Drive a Lap It Never Saw?"
        result: "Steers on its own: finished 3 of 6 new tracks, 67% of a lap on average. Driving straight: 19%."
        duration: "2:06"
        more: https://huggingface.co/ruslanmv/autoteach-supertuxkart-play
      - game: CarRacing
        folder: autoteach-carracing-play
        date: "2026-12-21T11:21"
        title: "Can AI Learn to Drive From Pixels?"
        result: "Steers from the picture: 58% of 10 new tracks covered. Driving straight: 8%."
        duration: "2:03"
        more: https://huggingface.co/ruslanmv/autoteach-carracing-play
      - game: Miniworld
        folder: autoteach-miniworld-play
        date: "2026-12-21T14:32"
        title: "Can AI Find the Red Box?"
        result: "Reached the red box in 20 of 20 new rooms. Random moves: 4 of 20."
        duration: "1:56"
        more: https://huggingface.co/ruslanmv/autoteach-miniworld-play
  - id: watches
    label: "The AI watches"
    note: "A small model answers one question about each picture. Someone else plays."
    videos:
      - game: SuperTuxKart
        post: /blog/supertuxkart-confidence
        date: "2026-12-19T06:45"
        thumb: /assets/images/ai-gaming/kart.svg
        title: "Can AI See the Kart Ahead?"
        result: "Is a kart close ahead? 72% right on 6 new tracks."
        duration: "2:34"
        more: https://huggingface.co/ruslanmv/autoteach-supertuxkart-karts
      - game: FlightGear
        folder: autoteach-flightgear-bank
        date: "2026-12-20T08:58"
        title: "Can AI Tell How a Plane Is Banking?"
        result: "Left, level or right? 92% right at new airports. Always guessing: 42%."
        duration: "2:20"
        more: https://huggingface.co/ruslanmv/autoteach-flightgear-bank
      - game: Google Research Football
        folder: autoteach-gfootball-ball
        date: "2026-12-21T06:35"
        title: "Where is the ball?"
        result: "Defence, midfield or attack? 86% right on 3 new matches."
        duration: "2:35"
        more: https://huggingface.co/ruslanmv/autoteach-gfootball-ball
      - game: Xonotic
        folder: autoteach-xonotic-arena
        date: "2026-12-21T06:35"
        title: "Why Was This Xonotic AI 100% Sure and Wrong?"
        result: "Which arena is this? 64% right on 5 new matches. Sometimes 100% sure and wrong."
        duration: "2:37"
        more: https://huggingface.co/ruslanmv/autoteach-xonotic-arena
      - game: Luanti
        folder: autoteach-luanti-look
        date: "2026-12-23T07:40"
        title: "Why Was This Luanti AI 100% Sure and Wrong?"
        result: "What is under the crosshair? 376 of 713 right in 3 new worlds. Sometimes 100% sure and wrong."
        duration: "2:38"
        more: https://huggingface.co/ruslanmv/autoteach-luanti-look
  - id: bots
    label: "Bot games"
    note: "Programs that play whole games against built-in or simple test bots. Each card shows the final-test result."
    videos:
      - game: StarCraft II
        folder: bot-starcraft2
        date: "2026-12-23T18:07"
        title: "Can My AI Outsmart a StarCraft Bot?"
        result: "Won 24 of 24 against Medium and 24 of 24 against Hard. A harder round failed: Very Hard 19 of 24."
        duration: "2:21"
        more: https://huggingface.co/ruslanmv/autoteach-starcraft2-bot
      - game: StarCraft II
        folder: bot-starcraft2-terran
        date: "2026-12-24T04:56"
        title: "Can My AI Beat StarCraft's Very Hard Terran?"
        result: "A real win against Very Hard Terran, cut to its fights. Very Hard record: 19 of 24, in a round that failed."
        duration: "2:21"
        more: https://huggingface.co/ruslanmv/autoteach-starcraft2-bot
      - game: StarCraft II
        folder: bot-starcraft2-zerg
        date: "2026-12-24T06:25"
        title: "Can My AI Beat StarCraft's Very Hard Zerg?"
        result: "A real win against Very Hard Zerg, cut to its fights. Very Hard record: 19 of 24, in a round that failed."
        duration: "2:21"
        more: https://huggingface.co/ruslanmv/autoteach-starcraft2-bot
      - game: 0 A.D.
        folder: bot-0ad
        date: "2026-12-24T04:56"
        title: "Can AI Play 0 A.D.?"
        result: "Won 2 of 10 short fights against a scripted enemy: a narrow pass. On average it still loses slightly more soldiers than it kills."
        duration: "1:34"
        more: https://huggingface.co/ruslanmv/autoteach-0ad-bot
      - game: Battlesnake
        folder: bot-battlesnake
        date: "2026-12-23T14:44"
        title: "Can My AI Beat the Safe Bot at Battlesnake?"
        result: "Won 194 of 200 against the 'safe' snake and 200 of 200 against random."
        duration: "1:27"
        more: https://huggingface.co/ruslanmv/autoteach-battlesnake-bot
      - game: ConnectX
        folder: bot-connectx
        date: "2026-12-20T17:41"
        title: "Can My AI Beat the Negamax Bot?"
        result: "Won 99 of 100 against negamax and 100 of 100 against random."
        duration: "1:22"
      - game: Hungry Geese
        folder: bot-hungry-geese
        date: "2026-12-20T17:41"
        title: "Can My AI Beat 3 Greedy Bots?"
        result: "First in 141 of 200 games against 3 greedy geese."
        duration: "1:24"
      - game: Planet Wars
        folder: bot-planet-wars
        date: "2026-12-20T17:41"
        title: "Can My AI Beat the Nearest Enemy Bot?"
        result: "Won 98 of 100 against nearest enemy and 100 of 100 against random."
        duration: "1:30"
      - game: Lux AI 2021
        folder: bot-lux-ai-2021
        date: "2026-12-20T17:41"
        title: "Can My AI Beat the Simple Agent Bot?"
        result: "Won 75 of 80 against simple agent and 80 of 80 against random."
        duration: "1:33"
      - game: Lux AI Season 3
        folder: bot-luxai-s3
        date: "2026-12-21T06:35"
        title: "Can AI Play Lux AI Season 3?"
        result: "Passed its final test against the game's seeker bot."
        duration: "1:14"
method:
  - rule: "Pass rules first"
    text: "The score a model must reach is written down before the final test."
  - rule: "New places only"
    text: "Final tests use tracks, maps, rooms and seeds the model never trained on."
  - rule: "Simple baselines"
    text: "Every result sits next to a dumb strategy, like driving straight or guessing."
  - rule: "Failures stay in"
    text: "Confident mistakes, slower drivers and untested worlds are shown and named."
  - rule: "The voice is AI"
    text: "Narration is an AI-generated voice, and every video says so."
questions:
  - game: StarCraft II
    question: Can the fleet pass the harder round it failed (Harder 16 of 24, 17 needed)?
  - game: FlightGear
    question: Would smaller steering corrections reduce overshoot after a gust?
  - game: SuperTuxKart
    question: Does seeing the previous frame help when a kart disappears around a bend?
  - game: FlightGear, the AI flying
    question: Can the pilot keep the wings level as often as an autopilot that reads the true roll (62%)?
  - game: StarCraft II
    question: Can a bot that learned only by watching our fleet win games on its own?
  - game: MetaDrive
    question: Can an AI drive through traffic on roads it never saw?
  - game: Beyond All Reason
    question: Can an AI command a whole robot army against the game’s own AI?
  - game: Zero-K
    question: Can an AI survive a robot invasion that keeps getting harder?
  - game: Rocket League
    question: Can an AI learn to score its first goal?
  - game: Veloren
    question: Can an AI find its way across an open world?
  - game: Dota 2
    question: Can an AI understand what is happening in a team fight?
---
