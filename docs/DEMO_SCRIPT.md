# Demo video script — 2 min 45 s

Record at 1920×1080. Browser at 100% zoom, no bookmarks bar. Have the app already
running (`python -m uvicorn web.app:app --port 8000`) so nothing loads on camera.

---

**[0:00–0:20] The problem. Slide or plain title card.**

> India loses about fifty-eight thousand people a year to snakebite. That is roughly
> half of all snakebite deaths on Earth — more than any other country. Forty-three
> percent of those people die before they ever reach a hospital.
>
> Almost every system built for this tries to identify the snake. We think that is
> the wrong first question.

**[0:20–0:40] The thesis. Landing page on screen.**

> The right question is: when should a machine be allowed to answer at all?
>
> If you tell someone a Russell's viper is harmless, they can die. If you tell them a
> rat snake is venomous, they lose an afternoon. Those errors are not equal, so
> accuracy is the wrong thing to optimise. NIRVISH is built around that asymmetry.

**[0:40–1:15] Confident case. Click the Russell's viper sample → Analyse.**

> This is a held-out test image — the model has never seen it.
>
> [result appears] Calibrated probability, not a raw score. The bar underneath shows
> the operating point, chosen by minimising expected harm, not by tuning F1.
>
> Note what it does *not* say. It does not name a drug. India treats all four
> medically important species with the same polyvalent antivenom, so the species does
> not change the vial. What it changes is what the receiving hospital must be ready
> for — a ventilator for neurotoxic bites, a blood bank for haemotoxic ones.

**[1:15–1:40] Routing. Scroll to the facility table.**

> So we route on capability, not distance. The nearest clinic here has no antivenom in
> stock — going there is not treatment, it is a delay. NIRVISH sends the patient past
> it to somewhere that can actually help, and tells you how stale that stock report is.
>
> To be clear: the town names are real, the stock levels are simulated. That
> integration is the hard part and we are not pretending we have it.

**[1:40–2:05] Uncertain case. Click a harder sample.**

> Here the model is not confident — so it says so, and defaults to treating the bite
> as venomous. That is the correct clinical default under uncertainty, and it is a
> feature, not a failure.

**[2:05–2:30] Evidence tab.**

> Every number here is written by the evaluation script. Nothing is typed by hand,
> including the results that make us look bad.
>
> The risk–coverage curve. Calibration before and after. And two checks most projects
> skip: we hold out entire species to see what happens when the model meets something
> new — and the score drops, which is the honest answer. And we mask the snake out of
> the image to test whether the model is really recognising the animal or just the
> habitat it was photographed in.

**[2:30–2:45] Close.**

> The classifier is a baseline. The contribution is the framework that decides whether
> a model is safe enough to act on — and right now it tells us where this one is not.
> That is what we would want a safety system to do.

---

## Recording notes

- Do the confident case first. It is the strongest visual beat.
- Do **not** run the occlusion analysis live; it takes several seconds. Record it
  separately and cut in, or run it before you start recording.
- If asked to trim: cut [1:40–2:05]. Keep the evidence tab — it is what separates this
  from every other image classifier in the room.
- Say "about fifty-eight thousand", not "58,000 exactly". It is an estimate and
  sounding precise about an estimate invites a question you will lose.

## Questions judges will ask, and the honest answers

**"Your AUROC isn't that high."**
Correct, and we report the confidence interval rather than hiding it. Two reasons: no
pretrained CNN was available in the build environment, and the dataset is 1,780
web-scraped images. The point of the project is the decision layer that sits on top —
it is what tells you the model is not yet good enough, and it would say the same about a
CNN if the CNN were not good enough either.

**"Why not just use a CNN?"**
We would, and the feature extractor sits behind one function so it is a contained swap.
We could not download pretrained weights where this was built. The evaluation framework
does not change.

**"How do you know it's looking at the snake?"**
We tested it. Mask the animal out, re-score, and see how much survives. That result is
in the Evidence tab.

**"What if the snake isn't one of your thirteen species?"**
It usually won't be. That is the open-set experiment, and the drop is real. It is the
single biggest obstacle to deployment and we would rather name it than hide it.

**"Is this a medical device?"**
No. It never selects or withholds treatment, and every response says so.
