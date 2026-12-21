---
title: "AI Gaming Lab"
layout: ai-gaming
permalink: /ai-gaming/
canonical_url: https://ruslanmv.com/ai-gaming/
sitemap: true
description: "Watch an AI steer CarRacing and find a red box in Miniworld, spot nearby karts, compare FlightGear controllers and see bots win Kaggle-style games. Real tests, source code and models you can try."
excerpt: "Game experiments with real results, source code and models you can try."
# Every video below is already public in the BOT-MMORPG-AI video dataset, pinned to one commit.
# Results are quoted from each video's tutorial.json and model card. Add new ones the same way.
video_base: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/1710a3193ce374b76c2f79acb34a74b51e2c4058/tutorials/"
video_groups:
  - id: plays
    label: "The AI plays"
    note: "It sees the game and makes the moves itself. Simple test worlds, tested on tracks and rooms it never saw."
    videos:
      - game: CarRacing
        folder: autoteach-carracing-play
        title: "Can AI Learn to Drive From Pixels?"
        result: "Steers from the picture: 58% of 10 new tracks covered. Driving straight: 8%."
        duration: "2:03"
        more: https://huggingface.co/ruslanmv/autoteach-carracing-play
      - game: Miniworld
        folder: autoteach-miniworld-play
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
        thumb: /assets/images/ai-gaming/kart.svg
        title: "Can AI See the Kart Ahead?"
        result: "Is a kart close ahead? 72% right on 6 new tracks."
        duration: "2:34"
        more: https://huggingface.co/ruslanmv/autoteach-supertuxkart-karts
      - game: FlightGear
        folder: autoteach-flightgear-bank
        title: "Can AI Tell How a Plane Is Banking?"
        result: "Left, level or right? 92% right at new airports. Always guessing: 42%."
        duration: "2:20"
        more: https://huggingface.co/ruslanmv/autoteach-flightgear-bank
      - game: Google Research Football
        folder: autoteach-gfootball-ball
        title: "Where is the ball?"
        result: "Defence, midfield or attack? 86% right on 3 new matches."
        duration: "2:35"
        more: https://huggingface.co/ruslanmv/autoteach-gfootball-ball
      - game: Xonotic
        folder: autoteach-xonotic-arena
        title: "Why Was This Xonotic AI 100% Sure and Wrong?"
        result: "Which arena is this? 64% right on 5 new matches. Sometimes 100% sure and wrong."
        duration: "2:37"
        more: https://huggingface.co/ruslanmv/autoteach-xonotic-arena
  - id: bots
    label: "Bot games"
    note: "Programs that play whole games against the game's own built-in bots. Real replays from the final test."
    videos:
      - game: ConnectX
        folder: bot-connectx
        title: "Can My AI Beat the Negamax Bot?"
        result: "Won 99 of 100 against negamax and 100 of 100 against random."
        duration: "1:22"
      - game: Hungry Geese
        folder: bot-hungry-geese
        title: "Can My AI Beat 3 Greedy Bots?"
        result: "First in 141 of 200 games against 3 greedy geese."
        duration: "1:24"
      - game: Planet Wars
        folder: bot-planet-wars
        title: "Can My AI Beat the Nearest Enemy Bot?"
        result: "Won 98 of 100 against nearest enemy and 100 of 100 against random."
        duration: "1:30"
      - game: Lux AI 2021
        folder: bot-lux-ai-2021
        title: "Can My AI Beat the Simple Agent Bot?"
        result: "Won 75 of 80 against simple agent and 80 of 80 against random."
        duration: "1:33"
      - game: Lux AI Season 3
        folder: bot-luxai-s3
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
    question: Can a different opponent exploit the fleet’s weak early defense?
  - game: FlightGear
    question: Would smaller steering corrections reduce overshoot after a gust?
  - game: SuperTuxKart
    question: Does seeing the previous frame help when a kart disappears around a bend?
  - game: FlightGear, the AI flying
    question: Can the flying test be filmed in sharp, smooth video and still pass?
  - game: StarCraft II
    question: What do the 48 test wins look like in the real game, not just on a map?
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
