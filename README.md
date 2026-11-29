# Beyond the Score | Football Intelligence

**Status:** deployed educational prototype using real StatsBomb Open Data, with results generated in Google Colab. The Streamlit site includes player rankings, peer comparison, match replay, an overview of findings and methodological diagnostics. The model was trained on 179 historical matches and evaluated on 51 Euro 2024 matches. It is an exploratory tool, not a validated causal player-valuation or recruitment model. The latest interface changes require a final end-to-end deployment check.

**Live app:** https://beyond-the-score.streamlit.app/

## Key results

On Euro 2024 five-minute snapshots, the score-and-time baseline achieved 55.01% accuracy, 0.8987 log loss and 0.5416 multiclass Brier score. The enhanced model achieved 61.66%, 0.8420 and 0.5039 respectively. These improvements are descriptive: snapshots within a match are correlated. Non-goal WPA excludes entire goal-event credits rather than rerunning the match with no goals. The model attributes negative values to many recorded ball recoveries and interceptions; this is a learned predictive association, not evidence that these actions are harmful.

## AI assistance

ChatGPT supported specification, implementation, interpretation and iterative UI changes. The project author executed the real-data notebook, deployed the app, and reviewed the resulting site. The code and outputs should be interpreted in light of the methodological limitations below.

## Start here (Google Colab, recommended)

1. Download `beyond_the_score.zip` and `beyond_the_score_colab.ipynb` from the chat.
2. Open https://colab.research.google.com/ and choose File > Upload notebook. Upload the notebook.
3. Run each cell in order. When asked, upload the ZIP. The notebook inspects the data, runs a synthetic smoke test, downloads the real JSON files and runs the model.
4. Review the printed match counts, missing xG values, test metrics, calibration and sample rankings. A failing data check is a reason to investigate, not to replace the data with examples.
5. The last cell downloads `site_ready.zip` (source code + derived results; no raw data). Unzip it before publishing.

## Alternative: run locally on macOS, Linux or Windows

Unzip the project. Open a terminal in the folder containing `build.py`. Python 3.10+ recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python test_pipeline.py
python build.py --out results
streamlit run app.py
```

Streamlit prints a local URL (typically http://localhost:8501). The app refuses to show rankings until all result files exist. The downloader caches raw JSON locally in `raw_cache/`. A full initial download can take several minutes, depending on network speed. Run the same command again to resume if an HTTP failure occurs. The raw cache does not need to be uploaded to GitHub.

## Publish the site

1. Verify the StatsBomb terms at https://github.com/hudl/open-data and obtain the official logo from https://statsbomb.com/media-pack/. Save the logo as `assets/statsbomb-logo.png` (convert an official SVG to PNG if needed). The site credits StatsBomb in the sidebar and shows the logo when present. Do not claim affiliation.
2. Create a GitHub repository. Upload the contents of `site_ready.zip` (or this project plus the generated `results/` folder), keeping `app.py` and `requirements.txt` at the repository root. Add the logo, and optionally `.streamlit/config.toml` for the dark theme. Do not upload `.venv/`, `raw_cache/`, passwords, or synthetic test outputs.
3. Visit https://share.streamlit.io/ and connect GitHub. Create app > select repository, branch, and `app.py` as the entry point. Choose the Python version used locally/Colab if possible. Click Deploy.
4. Open the public/private link in an incognito browser (or grant your professor access if private). Test all tabs, dropdowns and downloads, and record a short walkthrough if desired.
5. Share the actual URL and a brief note about what the professor can do with the site. Code submission is optional per the assignment.

Deployment documentation: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Files

- `SPECIFICATION.md`: the project specification, including intended audience, metrics, acceptance criteria and scope.
- `build.py`: downloader, event replay, ML training, evaluation, and exports.
- `app.py`: Streamlit UI (English), with overview, rankings, player profile/peer comparison, match replay, and methodology.
- `test_pipeline.py`: synthetic end-to-end smoke test (not real empirical data).
- `requirements.txt`: runtime dependencies.
- `.streamlit/config.toml`: visual theme.
- `results/`: generated after real-data pipeline execution. Includes players, matches, event-level model attribution, timelines, teammate links and evaluation.

## Methodology and decisions to validate

### Data and target

- Train: World Cup 2018, Euro 2020, World Cup 2022. Test/report: Euro 2024 only. Query the actual match lists instead of assuming counts.
- Target: home-side win, draw, away-side win at the end of regulation time, including stoppage time; exclude extra time and penalty shoot-outs. Tournament home/away sides are labels, not home-field advantage; predictions are symmetrised.
- Snapshots every five nominal minutes (0 to 85). Each snapshot uses only events that occurred before it. This preserves the temporal split and avoids final-score leakage. Snapshot outcomes within a match are correlated.
- Events are replayed in index order. Own-goal pairs are deduplicated and reconstructed scores are compared with metadata for matches without extra time/shoot-outs. The pipeline raises an error if this score check fails; the real-data run completed. It is not a full independent audit of every raw event.
- For each team, accumulate goals, shot xG, successful progressive passes/carries, selected ball regains and losses. A progressive action here advances at least 10 StatsBomb coordinate units and ends at x>=60. This is a project-specific definition, not an official universal definition. Missing shot xG is zero-filled and counted; inspect the count.
- Compare an L2-regularized multinomial logistic regression (score/time baseline) with an enhanced model using cumulative event differences and time interactions. C=0.3 is fixed before testing; do not tune using Euro 2024. The enhanced model is used for attribution, even if it is worse than the baseline; the app visibly warns if so. A worse model warrants refinement using training-only validation and caution in interpretation.

### Metrics

- **WPA:** change in the model's estimated probability that the acting player's team wins, before versus after the selected event at the same clock minute. The probabilities are fractions. Multiply by 100 for percentage points. Values are summed across a player's events and normalised per 90. A missed shot may still add positive modeled probability via accumulated xG; this is a change in predictive state, not the causal value of the miss. Not all contributions are captured, and correlated team performance can affect player scores.
- **WAA proxy:** player total WPA minus positional peers' minutes-weighted WPA/90 multiplied by the player's minutes/90. Peers must have at least 90 minutes and exclude the player. Goalkeepers and unknown positions have no WAA proxy. This is not a validated Wins Above Average replacement model, and does not count actual wins.
- **Teammate impact:** non-penalty xG from shots directly linked to a player's pass; plus an exploratory on/off measure. Within matches where a player played 10–80 nominal minutes, compare the non-penalty xG/90 of the player's other teammates while the player was on/off. At least 45 total minutes in both conditions required. Small samples and substitution/endogeneity effects preclude causal claims. A missing value means insufficient exposure, not zero impact.
- Positions use the initial position or replacement role, then the role with the most minutes across appearances. Broad position groups; tactical changes and temporary player-off events not tracked. Stoppage events count, but playing time is capped at 90 nominal minutes. Goalkeepers excluded from rankings because saves are not modelled.

### References

- Data: StatsBomb Open Data, https://github.com/hudl/open-data. Use StatsBomb attribution and logo according to their terms.
- Inspiration (not the same algorithm): Decroos et al., VAEP: An Objective Approach to Valuing On-the-Ball Actions in Soccer, IJCAI 2020, https://ijcai.org/proceedings/2020/648.
- Hudl player metrics glossary, https://hudl.my.site.com/support/s/article/event-data-glossary-player-metrics?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary

## Before submission

- Confirm real-match coverage and score reconstruction; inspect xG missingness, minutes and positions.
- Confirm held-out probabilities sum to one; check selected matches and goal events against raw data.
- Inspect baseline versus enhanced log loss, Brier and calibration; don't report an improvement if it is absent.
- Check whether a positive/negative event value makes football sense. Investigate pathological goal values or misleading leaders instead of silently filtering.
- Compare at least two position-matched players, look at minimum-minute sensitivity (90 vs 180), and review teammate exposure. Distinguish model attribution from causation.
- Write a 2–3 sentence real-data insight only after results are available. Add the official data logo, test app access, and record a brief demo.
- Document AI assistance and your own decisions and validation; follow course rules.
