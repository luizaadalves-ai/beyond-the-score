# Beyond the Score — Project Specification (v1)

**Problem.** Goals and assists alone miss much of a player's contribution. Football analysts and recruitment teams need a contextual, transparent way to explore individual on-ball actions, relative performance and chance creation.

**Research question.** How can machine learning quantify selected player contributions to team success beyond goals and assists?

**User.** Football analysts, scouts, coaches and analytically curious fans. The artifact is an interactive English-language website for exploring Euro 2024.

**Core scope.** Train a probabilistic three-class match-outcome model on World Cup 2018, Euro 2020 and World Cup 2022. Freeze model design before evaluating on Euro 2024. Compare a score/time baseline with a richer event-state model. Use prediction changes to calculate selected-event WPA, compute a position-adjusted WAA proxy, and display non-penalty xG assisted plus an exploratory on/off teammate-xG association. Regulation time only; no causal claims or ranking of goalkeepers as all-around players.

**Experience.**
1. Rankings: filters by national team, position and minimum minutes, alternative ranking metrics, downloadable results.
2. Player analysis: pick a player, compare a peer in the same position, see per-90 metrics, direct chances created for teammates, on/off coverage and match-by-match contributions.
3. Match replay: win/draw/loss probability chart, goals and major model-attributed event changes.
4. Methodology: model comparison, calibration, definitions, data coverage and limits.

**Acceptance criteria.** Actual StatsBomb data, reproducible pipeline, no overlap between train/test match IDs, no final match statistics as features, score checks, valid probabilities, descriptive baseline evaluation on holdout, sufficient minutes displayed for comparisons, clear proxy definitions and limitations, official StatsBomb attribution/logo, working browser link accessible to the professor. Show at least one concrete real-data insight and at least one limitation in a short demo.

**Non-goals.** Real-time prediction feed, full-player ability model, salary or market-value recommendations, causal replacement simulation, comprehensive off-ball/tracking analysis, deep learning. These can be explored later.

**Iteration.** v1 tests feasibility; review real-data quality and model behavior, revise only using historical validation data, then finalise the artifact. Do not manufacture results to fit the narrative.
