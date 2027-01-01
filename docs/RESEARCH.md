# Research notes: the literature, and what was tried here

What the literature says, where malrec stands, and one line for every idea
that was measured. How the system works today is in [MODEL.md](MODEL.md); the
long log this page replaced on 2026-12-22, with every table, is in the git
history.

## What kind of problem this is

malrec predicts **explicit 1-10 ratings** for a handful of users with long,
drifting histories, backed by ~20,000 sampled MAL lists (~7.9M ratings). That
is the Netflix-Prize setting, not that of most 2020s papers (implicit clicks,
billions of events, the next item). So the methods proven on explicit ratings
with per-user bias are the relevant state of the art; sequential and
generative models (SASRec, HSTU) pay off at a scale this will not reach, and
at ours tuned simple models match or beat them. What does pay is learning the
**order of a list** from outcomes, over the model's own signals.

## Where malrec stands on each question

**Drift.** Koren (KDD 2009): down-weighting old ratings hurts a global factor
model; time belongs in parameters (a drifting user bias, a day effect). Here
it is the other way round, because the personal model is a small regression
per user: a half-life of 0.5 years lifted the reference profile's rho from
.654 to .765, and level drift terms moved nobody by more than .003. Settled.

**Ordinal scales.** OrdRec (Koren & Sill, RecSys 2011) models thresholds per
user and gives a distribution. malrec predicts a number and takes the range and
the chance of a 9 from past errors (conformal). Enough while the ranges hold.

**Anchoring.** A shown prediction pulls the rating toward it (Adomavicius et
al., ISR 2013). Ratings given after seeing ours flow back into training and
into `malrec eval-prospective`: trust its comparisons, not its level.

**Selection bias.** Ratings exist only for what people chose to watch
(Schnabel et al., ICML 2016), so a benchmark rewards popularity and newness.
Answered in the metrics (IPS recall, recall of the older titles) and in the
re-ranking (genre and age balance), not in the labels: popularity-corrected
labels only moved the lesser-known hits from Discover into Safe Bets.

**Which population model.** Ferrari Dacrema et al. (RecSys 2019) and Rendle et
al. (RecSys 2022): most neural gains vanish against tuned kNN, iALS and EASE.
malrec uses that family: item-kNN, ALS, co-occurrence, EASE and a stacker.

**Learning to rank.** LambdaMART (Burges 2010) lost as a per-user rating model
(180 rows) and won as one global ranker over thousands of lists. What limits it
now is not capacity but the question its labels ask (MODEL.md, Evaluation).

**Calibration.** Steck (RecSys 2018): a list's genre mix should match the
user's. Shipped for genres and for age.

**LLMs.** Behind collaborative filtering on rating prediction, competitive on
ranked lists. Not used: explanations are templates over the model's reasons.

**Evaluation.** Split by time (Campos et al. 2014; RecSys 2025 "Time to
Split"). Learned here the hard way: one cutoff for everyone, only what had
aired by then, no entries logged in bulk, and every table frozen.

## What was measured

Shipped:

| date | what | effect |
|---|---|---|
| 09-26 | population layer blended with the personal model | rho at 25 entries .360 -> .463, recall@50 .053 -> .145 |
| 09-27 | EASE as a second relevance signal | recall@50 +7 to +31 % at unchanged popularity |
| 09-27 | half-life per user from {0.35, 0.5} | reference profile rho .765 -> .780 |
| 09-27 | genre balance (0.7) instead of an overlap penalty | recall@50 up at every size |
| 09-27 | Up Next: half model, half the season before | RMSE on sequels 1.19 -> 1.05 |
| 10-03 | personal share at most 0.5, reached later | rho +.02 to +.03 from 150 entries |
| 10-03 | risk term, evidence check, cap on the long memory | reference profile's top-10 hits .169 -> .244, then .39 -> .43 |
| 10-09 | "Not for me" as a low rating, and its franchise hidden | top-10 hits +.024 at 150 entries |
| 10-10 | four times the sample | unseen lists rho +.010, reference profile -.022 |
| 10-10 | learned orders: Safe Bets, a day later Discover | Discover's recall@50 +.015 to +.024 |
| 10-13 | age balance, title age instead of release year | distance to the user's age mix halved, recall kept |
| 10-21 | small audience measured for a title's age | young titles out of Hidden Gems |
| 10-25 | age-balanced labels, Discover's order at 0.75 | hit@10 +.010 to +.015, older titles kept |
| 11-08 | Up Next's learned order | its first 5 hold 65 % of what is begun next, before 40 % |
| 11-08 | one discovery tab, every 3rd slot from Hidden Gems | recall@50 +.010 to +.026 over Discover alone |
| 12-05 | Safe Bets halfway toward the prediction; Discover's novelty 2.0; Hidden Gems without a learned order | `results_liked_2026-12-05.txt` |
| 12-23 | every setting measured again on the renewed sample; Hidden Gems' novelty 3.0 | lesser-known titles in Discover +1 to +2 % (`results_tune_2026-12-22.txt`) |
| 2027-01-01 | each learned order the mean of three rankers, every user's random draws their own, all held-out lists instead of the first 2,400 | finds the same; two trainings a tenth of their users apart share 87 instead of 73 % of Discover's top 10, 96 instead of 92 % of Safe Bets' (`results_members_2027-01-01.txt`) |

Tried and not shipped:

| what | result |
|---|---|
| level drift, less recency decay, dating ratings by start date | within .003, or worse for the reference profile |
| LightGBM or a pairwise loss as the rating model | rho .454 / .730 against ridge's .728 / .778 |
| synopsis embeddings | nothing over AniList's tags |
| staff, drop rate, polarisation, tag similarity, the recommendation graph as features | within noise, or up to -.031 for the reference profile |
| two-tower retrieval | recall@50 -.02 to -.03; helps only titles on no list |
| user-kNN ("like-minded lists") | rho -.002 to -.037 |
| relevance from liked titles only, or from MAL's recommendations | within noise / recall@50 -.02 to -.03 |
| the sequel rule in every prediction | reference profile -.012 to -.022 |
| an evidence-weighted blend, a floor at the user's mean, genres-only "unfamiliar" | rank correlation or top-10 hits down |
| popularity-corrected labels | lesser-known hits move between tabs, no new ones |
| rankers trained as served, on aired titles only, on one cutoff, with popularity at the cutoff, for longer | shifts between tabs or toward the new season (`results_bench_2026-11-07.txt`); before the leak was found |
| the learned order within age groups | a shift between tabs |
| Discover's order trained on the last half-year alone (12-22) | 30 hits in 100 top tens instead of 19, 11 bad picks instead of 7; 43 instead of 30 % of the first 20 at most a year old, what one would find alone. The owner decided against it |
| bulk-logged titles out of the labels | Hidden Gems up, reference profile -.022 |
| more inputs, trees or users for the ranker; "liked once watched" as its label | all within .002 hit@10 in the sandbox (`results_objective_2026-11-12.txt`) |
| ratings weighted by series | long lists' Discover and Hidden Gems down |
| points off for famous old titles ("known already") | what was seen and not logged cannot be read off a list |
| "views but no reaction" as taste | not measurable offline; kept as a small order penalty |

Conclusions that did not hold:

- *"One Discover tab cannot take over Hidden Gems"* (10-21): shipped on 11-08,
  after the benchmark had one cutoff and the slots were measured against
  Discover alone.
- *"Hidden Gems' learned order alone finds twice as much"* (11-08): measured
  with the leak; without it the key alone is better, and it runs that way.
- *"Novelty above 1 costs Discover its top 10"* (11-06): the leak again; 2.0
  since 12-05.
- *"At novelty 2.0 the older liked titles are not worse off"* (12-05): 14 %
  fewer of them on users the benchmark had never read (12-22).
- *"The long memory does nothing in Safe Bets"* (12-22, 800 unread lists): on
  the renewed sample the tabs find about 1 % less without it.
- *"Safe Bets' learned order at .25 is the better trade"* (12-22): 16 % fewer bad
  picks were less than one in 100 top tens, against 5 hits.

One person can move the model (12-23). On the renewed sample the prediction
ranked worse in every group (whole lists .539 to .444) and the code was not the
reason: the old data fitted by the new code gave .539 again. Of the 1,895
ratings the stacker learns unknown titles from, 627 came from one person, nearly
all 1 to 3, and every such title was predicted a point too low for everyone.
With each user counting the same instead of each rating, on the new data:

| | before | after |
|---|---|---|
| rank correlation, whole lists | .444 | .497 |
| prediction error, whole lists | 1.28 | 1.18 |
| Safe Bets, hits in 100 top tens | 72.8 | 72.6 (noise) |
| Discover | 21.4 | 19.8 (z -1.4) |
| Hidden Gems | 18.8 | 21.1 (z 3.5), bad picks 3.8 to 4.4 |
| Side Stories, taken up later among the first 10 | 50 % | 55 % (z 3.1) |

(371 people, all four groups.) The population part alone gains on the October
data too (.497 to .506). Of the gap to October that is left (.497 against
.539), at least a part is the test set: the average rating alone, without any
model, ranks worse there as well (.384 to .360). The live fit of
1 December was not affected (intercept -.27), and this person is not among the
stacker's users there; the next one like them could be.

## Open questions

In the order of what they may be worth to a user (audit and measurements of
2026-12-22).

1. **What a moving sample is worth.** Until 12-22 it stood still: 80 and 55 new
   lists in two months, nobody's read again, no exam for a new model. Since then
   the forum is read every night. The first model with the renewed lists (12-23)
   predicts the accounts' own newest ratings better (.554 -> .569, 13 of 16) and
   unseen lists by a hair (.5712 -> .5726); one fitted nine
   days and 192 new lists later is as good again (.5345 -> .5345 on people
   neither knew).
   Nor did training the learned orders anew show a gain then: the share of later
   liked titles in the two tabs' first 50 went .534 -> .527 with the new model and
   the old orders and -> .518 with new orders too, -.016 +- .015 in all on 107 lists
   (2027-01-01). On so few lists a gain below three points does not show.
   They are trained every month because an order belongs to its model, and the
   exam looks at both.
2. **Whether Discover should avoid what may be disliked.** With disliked and
   dropped titles no worse than unseen ones it finds 8 % more, with 15 % more bad
   picks; counted twice as hard, or with the drops that carry no score, it finds
   less and saves next to no bad picks (`results_tune_2026-12-22.txt`).
3. **Discover's novelty.** 2.0 trades older liked titles for lesser known ones
   against 1.5, on every set of users so far.
4. **Up Next's learned order** is trained on uncalibrated predictions and a
   plain mean, and served with the user's calibration and a weighted one. It
   matters little (17 accounts: 94 % of the top 5 stay, the first title in 16).
   Its weight was chosen before the leak was found.
5. **Discover under a filter** leaves out what Safe Bets shows without one, so
   both tabs can show the same titles.
6. **Rankers judged by "liked".** The training variants that look less far back
   were judged by what they find; the aim has changed since.

## Sources

- Koren, Collaborative Filtering with Temporal Dynamics (KDD 2009):
  https://faculty.cc.gatech.edu/~zha/CSE8801/CF/kdd-fp074-koren.pdf ;
  CACM version: https://cacm.acm.org/research/collaborative-filtering-with-temporal-dynamics/
- Koren & Sill, OrdRec (RecSys 2011): https://dl.acm.org/doi/10.1145/2043932.2043956 ;
  Koren & Sill, Collaborative Filtering on Ordinal User Feedback (IJCAI 2013):
  https://www.ijcai.org/Proceedings/13/Papers/449.pdf
- Adomavicius et al., Do Recommender Systems Manipulate Consumer Preferences?
  (ISR 2013): https://pubsonline.informs.org/doi/10.1287/isre.2013.0497 ;
  Recommender systems, ground truth, and preference pollution (AI Magazine 2022):
  https://onlinelibrary.wiley.com/doi/full/10.1002/aaai.12055
- Schnabel et al., Recommendations as Treatments (ICML 2016):
  https://arxiv.org/abs/1602.05352 ; StableDR: https://arxiv.org/pdf/2205.04701
- Ferrari Dacrema et al., A Troubling Analysis of Reproducibility and Progress:
  https://arxiv.org/abs/1911.07698
- Rendle et al., Revisiting the Performance of iALS (RecSys 2022):
  https://arxiv.org/abs/2110.14037v1
- Steck, Embarrassingly Shallow Autoencoders (WWW 2019): https://arxiv.org/abs/1905.03375
- Petrov & Macdonald, gSASRec (RecSys 2023): https://arxiv.org/pdf/2308.07192 ;
  A Reproducible Analysis of Sequential Recommender Systems: https://arxiv.org/html/2408.03873v1
- Zhai et al., Actions Speak Louder than Words (HSTU, 2024): https://arxiv.org/abs/2402.17152
- Steck, Calibrated Recommendations (RecSys 2018); survey (ACM TORS):
  https://dl.acm.org/doi/10.1145/3789266
- LLMs vs CF on ratings vs ranked lists: https://journals.sagepub.com/doi/10.3233/FAIA260019
- Conformal prediction for rating intervals: https://arxiv.org/pdf/2412.12110
- Burges, From RankNet to LambdaRank to LambdaMART: An Overview (MSR-TR-2010-82):
  https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
- Joachims, Swaminathan, Schnabel, Unbiased Learning-to-Rank with Biased
  Feedback (WSDM 2017): https://arxiv.org/abs/1608.04468
- Yi et al., Sampling-Bias-Corrected Neural Modeling for Large Corpus Item
  Recommendations (RecSys 2019, the logQ correction):
  https://dl.acm.org/doi/10.1145/3298689.3346996
- Time-aware evaluation: Campos et al. survey
  https://www.researchgate.net/publication/257671605 ; Time to Split (RecSys 2025):
  https://arxiv.org/pdf/2507.16289
