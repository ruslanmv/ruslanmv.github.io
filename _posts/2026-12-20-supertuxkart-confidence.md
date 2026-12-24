---
title: "My SuperTuxKart AI was 100% confident and wrong"
excerpt: "Pause the race at 1:27. The model says a rival is close, the game says clear, and both numbers on the screen need an explanation."
categories: [AI Gaming]
tags: [game-ai, computer-vision, pytorch]
ai_gaming: true
episode: 1
game: SuperTuxKart
finding: "At 1:27 the model calls out a nearby kart. The game disagrees. Pause and make your own call."
header:
  teaser: /assets/images/ai-gaming/kart.svg
chart_alt: "The kart detector scored 72% correct on six new tracks."
demo_url: "https://huggingface.co/datasets/ruslanmv/bot-mmorpg-ai-videos/resolve/f4b0a238672e7004ec413094bb57b5cead0297f6/tutorials/autoteach-supertuxkart-karts/tutorial-16x9.mp4"
captions: /assets/ai-gaming/supertuxkart-en.vtt
duration: "2:34"
---

{% include ai-gaming-note.html %}

*Real gameplay with AI-generated narration. The game's own driver steers. My model watches.*

Pause at **1:27** and cover the prediction at the top. Would you call the road clear, or is another kart close ahead?

On this frame, the model's displayed confidence reaches 100% for “kart close.” The game's distance rule says “clear.” At **1:37** you can see an equally important third case. A kart is in the gray area where the rule deliberately gives no score.

## One picture, two possible answers

I shrink each frame to 224 × 126 pixels and pass it to a small MobileNetV3 network. The network assigns scores to two answers. It has to favor one of them even when the image is ambiguous.

A confidence display tells you how strongly the model favors its answer on that frame. To learn how much to trust it, you need many new examples with known answers.

## Which score would you put on the box?

- **0.90 macro F1** on held-out pictures measures how well the classifier balances precision and recall across both classes. Always choosing the common answer scored 0.37.
- **72% correct on six new tracks** is the number I would lead with. It asks how well the detector transfers to places it has never seen.
- **968 of 1,564 scored frames** matched in this one-minute demonstration. Adjacent frames are so similar that one long mistake can show up dozens of times. This count describes the clip.

## Try a picture of your own

1. Open [BOT-MMORPG-AI](https://github.com/ruslanmv/BOT-MMORPG-AI/releases) and choose **ModelHub → Download models**.
2. Select **SuperTuxKart** and download the kart detector.
3. Choose **Try it** and give it a screenshot from your own race. Write down your guess before you look at the answer.

Try one more frame from just around a bend. Does a partially visible kart change the prediction? If you can find two nearly identical frames that get opposite answers, you have a useful starting point for the next test.

[Read the model card](https://huggingface.co/ruslanmv/autoteach-supertuxkart-karts) · [Explore the other experiments]({{ '/ai-gaming/' | relative_url }})
