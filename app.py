"""Beyond the Score | Streamlit site. Run build.py first, then streamlit run app.py."""
from pathlib import Path
import json
from html import escape
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
st.set_page_config(page_title='Beyond the Score | Football Intelligence',page_icon='⚽',layout='wide')
# Visual system: keep the original Streamlit theme and make the interface
# cohesive even when only app.py is replaced in the existing repository.
MINT = '#28B8A7'
BLUE = '#6FA8F0'
GOLD = '#E3AE61'
px.defaults.color_discrete_sequence = [MINT, BLUE, GOLD, '#AFA4F5', '#EA8D94']

st.markdown('''<style>
:root {--bts-ink:#E6EDF3;--bts-muted:#B3C2CF;--bts-accent:#6DE4C7;--bts-border:#2A3D4D;--bts-panel:#16232F;}
.stApp {background:#101923;}
[data-testid="stHeader"] {background:rgba(16,25,35,.90);backdrop-filter:blur(12px);}
.block-container {max-width:1450px;padding-top:3.7rem;padding-bottom:3.5rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#172A33 0%,#15222E 55%,#111C27 100%);border-right:1px solid #2A3D4D;}
[data-testid="stSidebar"] [data-testid="stMetric"] {min-height:0;padding:13px 15px;}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {font-size:1.75rem;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#1B2C38,#15232F);border:1px solid #304554;border-radius:16px;padding:18px 19px;min-height:112px;box-shadow:0 6px 18px rgba(0,0,0,.08);position:relative;}
[data-testid="stMetric"]::before {content:"";position:absolute;left:18px;top:-1px;width:33px;height:2px;background:#6DE4C7;border-radius:3px;}
[data-testid="stMetricLabel"] {color:#CAD6E0;white-space:normal;}
[data-testid="stMetricLabel"] p {font-size:.87rem;font-weight:600;white-space:normal;}
[data-testid="stMetricValue"] {font-size:clamp(1.6rem,2.4vw,2.35rem);font-weight:750;letter-spacing:-.04em;font-variant-numeric:tabular-nums;}
[data-testid="stCaptionContainer"] {color:#B3C2CF;}
[data-testid="stCaptionContainer"] p {line-height:1.55;}
.stMarkdown p {line-height:1.62;}
h1,h2,h3 {letter-spacing:-.027em;}
h2 {font-weight:750!important;}
h3 {font-weight:690!important;}
[data-testid="stTabs"] [role="tablist"] {gap:6px;border-bottom:1px solid #2A3D4D;padding:6px 0 11px;}
[data-testid="stTabs"] [role="tab"] {height:auto;min-height:42px;padding:10px 15px;border-radius:8px;color:#B3C2CF;white-space:nowrap;}
[data-testid="stTabs"] [role="tab"] p {font-size:.88rem;font-weight:650;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background:#203A3A;color:#8CF0D6;}
[data-testid="stTabs"] [role="tab"]:hover {background:#1E303F;color:#E6EDF3;}
[data-testid="stTabContent"] {padding-top:12px;}
[data-testid="stExpander"] {background:#172530;border:1px solid #304554;border-radius:12px;overflow:hidden;}
[data-testid="stExpander"] summary {padding-top:13px;padding-bottom:13px;}
[data-testid="stDataFrame"], [data-testid="stTable"] {border:1px solid #304554;border-radius:12px;overflow:hidden;}
[data-testid="stPlotlyChart"] {background:#14212C;border:1px solid #2A3D4D;border-radius:16px;padding:8px;}
[data-testid="stDownloadButton"] button {border:1px solid #4BBFAE;background:#1B3939;color:#A2F3DE;border-radius:9px;font-weight:650;}
[data-testid="stDownloadButton"] button:hover {border-color:#9CF6DC;background:#254C49;color:#fff;}
[data-baseweb="select"] > div {border-radius:9px;}
[data-testid="stAlert"] {border-radius:10px;}
.bts-hero {position:relative;overflow:hidden;isolation:isolate;min-height:218px;background:radial-gradient(ellipse at 92% 20%,rgba(44,150,119,.19),transparent 58%),linear-gradient(120deg,#102C31,#162631 60%,#142E31);border:1px solid #33564E;border-radius:20px;padding:30px 34px 28px;margin:0 0 4px;box-shadow:0 15px 35px rgba(0,0,0,.14);}
.bts-hero-copy {position:relative;z-index:2;max-width:70%;}
.bts-kicker {display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:.73rem;letter-spacing:.15em;font-weight:750;color:#8EECD3;text-transform:uppercase;}
.bts-dot {display:inline-block;width:7px;height:7px;border-radius:50%;background:#75E6BD;box-shadow:0 0 10px rgba(117,230,189,.5);}
.bts-wordmark {font-size:clamp(2.1rem,4vw,3.8rem);line-height:1.02;letter-spacing:-.065em;font-weight:820;color:#F4F9F9;margin:17px 0 9px;}
.bts-wordmark span {color:#86F0D1;}
.bts-tagline {font-size:clamp(1.03rem,1.65vw,1.38rem);font-weight:650;letter-spacing:-.025em;color:#F0F6F5;margin:0 0 9px;}
.bts-intro {max-width:600px;font-size:.96rem;line-height:1.6;color:#BDD1D2;margin:0;}
.bts-pitch {position:absolute;width:37%;height:100%;right:0;top:0;z-index:0;opacity:.75;pointer-events:none;}
.bts-footnote {font-size:.78rem;color:#B3C2CF;line-height:1.5;margin:0;}
.bts-section {display:flex;align-items:center;gap:9px;color:#8CEACF;font-size:.72rem;letter-spacing:.15em;font-weight:750;text-transform:uppercase;margin:15px 0 -7px;}
.bts-section:before {content:"";width:18px;height:2px;background:#6DE4C7;display:block;}
.bts-feature {border:1px solid #304554;background:linear-gradient(145deg,#192D35,#14222E);padding:19px;border-radius:14px;min-height:188px;}
.bts-feature-number {font-size:.78rem;font-weight:800;letter-spacing:.12em;color:#8CEACF;}
.bts-feature-title {font-size:1.12rem;font-weight:750;color:#F0F7F9;margin:10px 0 6px;line-height:1.3;}
.bts-feature-copy {font-size:.90rem;line-height:1.55;color:#C1D1D9;}
.bts-scoreboard {background:linear-gradient(110deg,#172F36,#1A2835);border:1px solid #33564E;border-radius:16px;padding:20px 24px;text-align:center;}
.bts-score-grid {display:grid;grid-template-columns:1fr auto 1fr;gap:16px;align-items:center;}
.bts-team {font-size:clamp(1rem,2vw,1.5rem);font-weight:700;color:#EEF6F5;overflow-wrap:anywhere;}
.bts-score {font-size:clamp(2rem,4vw,3.3rem);line-height:1.1;font-weight:800;letter-spacing:-.035em;color:#8CEACF;font-variant-numeric:tabular-nums;white-space:nowrap;}
.bts-scoreboard .bts-kicker {justify-content:center;margin-bottom:12px;}
.bts-scoreboard .bts-footnote {margin-top:12px;}
.bts-side-label {font-size:.72rem;letter-spacing:.13em;color:#8CEACF;font-weight:750;margin:4px 0 0;}
.bts-side-brand {font-size:1.25rem;font-weight:800;letter-spacing:-.04em;margin:4px 0 10px;line-height:1.2;color:#F2F9F7;}
@media (max-width:850px) {.block-container{padding-top:3.4rem;} .bts-hero{padding:24px;} .bts-hero-copy{max-width:90%;} .bts-pitch{opacity:.22;width:55%;} .bts-feature{min-height:0;} [data-testid="stTabs"] [role="tab"]{padding:9px 10px;}}
@media (max-width:520px) {.block-container{padding-left:1rem;padding-right:1rem;} .bts-hero-copy{max-width:100%;} .bts-hero{padding:22px 18px;min-height:0;} .bts-pitch{opacity:.12;width:80%;} .bts-scoreboard{padding:16px 10px;} .bts-score-grid{gap:7px;} [data-testid="stMetric"]{min-height:0;padding:14px;} }
</style>''',unsafe_allow_html=True)

# Purely decorative pitch diagram, drawn in vector markup. No external images.
st.markdown('''<section class="bts-hero" aria-label="Beyond the Score, Euro 2024 football analytics">
  <div class="bts-hero-copy">
    <div class="bts-kicker"><span class="bts-dot"></span> EURO 2024 &nbsp; / &nbsp; FOOTBALL ANALYTICS</div>
    <div class="bts-wordmark">Beyond <span>the Score</span></div>
    <p class="bts-tagline">Measure the game, not just the goals.</p>
    <p class="bts-intro">Explore how players may help their teams win, compare players with similar roles, and follow the turning points of Euro 2024.</p>
  </div>
  <svg class="bts-pitch" aria-hidden="true" viewBox="0 0 380 230" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
    <g transform="translate(100 -22) rotate(-13 180 140)" fill="none" stroke="#78C7AE" stroke-opacity=".32" stroke-width="1.1">
      <rect x="12" y="10" width="310" height="245" rx="3"/><line x1="167" y1="10" x2="167" y2="255"/>
      <circle cx="167" cy="132.5" r="37"/><circle cx="167" cy="132.5" r="2" fill="#78C7AE"/>
      <rect x="12" y="61" width="54" height="143"/><rect x="12" y="104" width="19" height="57"/>
      <rect x="268" y="61" width="54" height="143"/><rect x="303" y="104" width="19" height="57"/>
      <path d="M66 103 A37 37 0 0 1 66 162 M268 103 A37 37 0 0 0 268 162"/>
    </g>
    <g stroke="#8AF0CF" stroke-width="2" stroke-linecap="round" stroke-dasharray="3 6" opacity=".55" fill="none">
      <path d="M76 190 Q122 134 165 152 T236 82 T334 48"/>
    </g>
    <g fill="#9EF1D4" stroke="#173B36" stroke-width="2"><circle cx="76" cy="190" r="5"/><circle cx="165" cy="152" r="6"/><circle cx="236" cy="82" r="6"/><circle cx="334" cy="48" r="7"/></g>
    <g fill="none" stroke="#9EF1D4" stroke-opacity=".25"><circle cx="334" cy="48" r="15"/><circle cx="334" cy="48" r="24"/></g>
  </svg>
</section>''',unsafe_allow_html=True)

def section_label(text):
    st.markdown(f'<div class="bts-section">{escape(text)}</div>',unsafe_allow_html=True)

def feature_card(number,title,description):
    st.markdown(f'<div class="bts-feature"><div class="bts-feature-number">{escape(number)}</div>'
                f'<div class="bts-feature-title">{escape(title)}</div>'
                f'<div class="bts-feature-copy">{escape(description)}</div></div>',unsafe_allow_html=True)

def show_chart(fig):
    """Apply one visual theme without changing the underlying chart data or scales."""
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',font=dict(family='Arial, sans-serif',color='#D7E3EB',size=12),
        colorway=[MINT,BLUE,GOLD,'#AFA4F5','#EA8D94'],
        hoverlabel=dict(bgcolor='#243846',bordercolor='#476375',font=dict(color='#F1F7F9',size=13)),
        legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(size=11,color='#D7E3EB')),
        bargap=.25)
    fig.update_xaxes(gridcolor='rgba(150,175,190,.13)',zerolinecolor='#59717D',automargin=True)
    fig.update_yaxes(gridcolor='rgba(150,175,190,.13)',zerolinecolor='#59717D',automargin=True)
    fig.update_traces(marker_line_width=0,selector=dict(type='bar'))
    st.plotly_chart(fig,use_container_width=True,theme=None,
        config=dict(displaylogo=False,responsive=True,modeBarButtonsToRemove=['lasso2d','select2d']))

required=['players.csv','player_matches.csv','events.csv','timeline.csv','matches.csv','links.csv','evaluation.json','calibration.csv']
missing=[f for f in required if not (R/f).exists()]
if missing:
    st.warning('The real-data pipeline has not been run yet. No player scores are shown until it completes.')
    st.code('python build.py --out results\nstreamlit run app.py',language='bash')
    st.info('Open README.md for Colab instructions. The results are calculated from public StatsBomb data, not illustrative scores.')
    st.stop()

@st.cache_data
def load():
    tables={f[:-4]:pd.read_csv(R/f) for f in required if f.endswith('.csv')}
    return tables,json.loads((R/'evaluation.json').read_text())
d,evals=load();p=d['players'].copy();pm=d['player_matches'];m=d['matches'];events=d['events'];links=d['links'];curve=d['timeline']

def add_action_breakdown(players, player_matches, event_data):
    # Match the original aggregation: only appearances with positive nominal minutes.
    keys=['match_id','team','player_id']
    valid=player_matches.loc[player_matches.minutes>0,keys].drop_duplicates()
    ev=event_data.dropna(subset=['player_id']).merge(valid,on=keys,how='inner')
    goal=ev['is_goal'].astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    ev=ev.assign(goal_wpa=ev.wpa.where(goal,0.0),
                 non_goal_wpa=ev.wpa.where(~goal,0.0))
    breakdown=ev.groupby(['player_id','team'],as_index=False)[['goal_wpa','non_goal_wpa']].sum()
    out=players.merge(breakdown,on=['player_id','team'],how='left')
    out[['goal_wpa','non_goal_wpa']]=out[['goal_wpa','non_goal_wpa']].fillna(0.0)
    out['non_goal_wpa_per90']=90*out.non_goal_wpa/out.minutes.replace(0,np.nan)
    out['goal_wpa_per90']=90*out.goal_wpa/out.minutes.replace(0,np.nan)
    out['wpa_breakdown_error']=(out.wpa-out.goal_wpa-out.non_goal_wpa).abs()
    # Percentile uses a fixed benchmark, unaffected by dashboard filters.
    out['position_percentile']=np.nan
    for pos in ['Defender','Midfielder','Forward']:
        idx=out.index[(out.position==pos)&(out.minutes>=180)]
        if len(idx):
            vals=out.loc[idx,'non_goal_wpa_per90']
            out.loc[idx,'position_percentile']=100*(vals.rank(method='average')-.5)/len(vals)
    return out

def peer_percentile(reference, who, field, minimum=180, reverse=False):
    """Fixed positional reference; exclude short samples from profile percentiles."""
    if who.minutes < minimum or pd.isna(who[field]):
        return np.nan
    ref=reference.loc[(reference.position==who.position)&(reference.minutes>=minimum),field].dropna()
    if ref.empty:
        return np.nan
    pct=100*((ref<who[field]).sum()+.5*(ref==who[field]).sum())/len(ref)
    return 100-pct if reverse else pct

PROFILE_AXES=[('Non-goal WPA','non_goal_wpa_per90',False),
              ('Progression','progressions_per90',False),
              ('Ball regains','regains_per90',False),
              ('Few selected losses','losses_per90',True),
              ('Chance creation','xg_assisted_per90',False)]

def player_action_values(player_matches, event_data, who):
    """Aggregate the same credited events as the player totals, in pp per 90."""
    keys=['match_id','team','player_id']
    valid=player_matches.loc[(player_matches.minutes>0)&(player_matches.player_id==who.player_id)&(player_matches.team==who.team),keys].drop_duplicates()
    ev=event_data.dropna(subset=['player_id']).merge(valid,on=keys,how='inner').copy()
    goal=ev['is_goal'].astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    ev['Action']=ev.event.fillna('Unknown').astype(str).replace({'Dribble':'Incomplete dribble','Pass':'Progressive pass','Carry':'Progressive carry'})
    ev.loc[goal,'Action']='Goal event'
    ev.loc[(~goal)&(ev.Action=='Shot'),'Action']='Non-goal shot'
    out=ev.groupby('Action',as_index=False).agg(wpa=('wpa','sum'),Events=('wpa','size'))
    out['WPA / 90 (pp)']=out.wpa*9000/who.minutes
    out['Player']=who.player+' · '+who.team
    return out[['Action','Player','WPA / 90 (pp)','Events']]

p=add_action_breakdown(p,pm,events)
if p.wpa_breakdown_error.max()>1e-8:
    st.error('Action breakdown does not reconcile with the original player totals. Please check the source exports.')
    st.stop()
logo=ROOT/'assets'/'statsbomb-logo.png'
with st.sidebar:
    st.markdown('<div class="bts-side-label">TOURNAMENT LAB</div><div class="bts-side-brand">Beyond the Score</div>',unsafe_allow_html=True)
    st.divider()
    st.header('Dataset')
    st.caption('Men’s international football · UEFA Euro 2024 · regulation time only')
    st.metric('Training matches',evals['train_matches'])
    st.metric('Held-out matches',evals['test_matches'])
    st.write('Data source: [StatsBomb Open Data](https://github.com/hudl/open-data).')
    if logo.exists(): st.image(str(logo),width=160)
    else: st.caption('Before public sharing, add the official StatsBomb logo as assets/statsbomb-logo.png (see README).')
    st.caption('Independent educational project. No affiliation with clubs or StatsBomb.')

section_label('Tournament at a glance')
col1,col2,col3=st.columns(3)
col1.metric('Matches analysed',len(m),help='Euro 2024 matches used for testing and player analysis, not for model training.');col2.metric('Players with minutes',len(p),help='Players who appeared during regulation time, including goalkeepers and short appearances.')
base_loss=evals['baseline']['log_loss'];enh_loss=evals['enhanced']['log_loss']
col3.metric('Model test log loss',f'{enh_loss:.3f}',delta=f'{enh_loss-base_loss:+.3f} vs baseline',delta_color='inverse',help='Measures how well predicted win, draw and loss probabilities match actual outcomes. Lower is better. Baseline uses only score and time.')
st.caption('New to football? Open Metrics guide for simple explanations and examples. Methodology explains the computer model and its limitations. We check predictions at five-minute intervals within matches.')
overview_tab, guide_tab, ranking_tab, comparison_tab, replay_tab, methodology_tab = st.tabs(
    ['Overview','Metrics guide','Player rankings','Player comparison','Match replay','Methodology'])

def action_diagnostics(event_data):
    z=event_data.copy()
    goal=z['is_goal'].astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    z['Action']=z.event.fillna('Unknown').astype(str).replace({'Dribble':'Incomplete dribble','Pass':'Progressive pass','Carry':'Progressive carry'})
    z.loc[goal,'Action']='Goal event'
    z.loc[(~goal)&(z.Action=='Shot'),'Action']='Non-goal shot'
    z['WPA (pp)']=100*z.wpa
    # Small floating-point changes are treated as zero for the sign diagnostic.
    z['negative']=z.wpa < -1e-10
    z['positive']=z.wpa > 1e-10
    out=z.groupby('Action',as_index=False).agg(Events=('wpa','size'),
        Mean_WPA_pp=('WPA (pp)','mean'),Negative_share=('negative','mean'),Positive_share=('positive','mean'))
    out[['Negative_share','Positive_share']]*=100
    return out.rename(columns={'Mean_WPA_pp':'Mean WPA (pp)','Negative_share':'Negative (%)','Positive_share':'Positive (%)'}).sort_values('Events',ascending=False)

metric_options={'Non-goal WPA / 90 (percentage points)':'non_goal_wpa_per90',
                'WPA / 90 (percentage points)':'wpa_per90','WPA total (percentage points)':'wpa',
                'Non-goal WPA percentile within position':'position_percentile','Above-average contribution (WAA proxy, pp)':'waa',
                'xG assisted / 90':'xg_assisted_per90','Teammate xG on/off difference':'teammate_uplift'}

def fmt(v,unit=1,digits=2):
    return 'N/A' if pd.isna(v) else f'{v*unit:,.{digits}f}'
def view_table(df):
    f=df[['player','team','position','minutes','goals','wpa','wpa_per90','non_goal_wpa_per90','goal_wpa_per90','position_percentile','waa','xg_assisted_per90','teammate_uplift']].copy()
    f[['wpa','wpa_per90','non_goal_wpa_per90','goal_wpa_per90','waa']]*=100
    return f.rename(columns={'player':'Player','team':'Team','position':'Position','minutes':'Minutes','goals':'Goals',
        'wpa':'WPA total (pp)','wpa_per90':'WPA / 90 (pp)','non_goal_wpa_per90':'Non-goal WPA / 90 (pp)',
        'goal_wpa_per90':'Goal-event WPA / 90 (pp)','position_percentile':'Non-goal positional percentile',
        'waa':'WAA proxy (pp above average)','xg_assisted_per90':'xG assisted / 90','teammate_uplift':'On/off xG diff / 90'}).round(2)

def overview_summary(players, evaluations):
    reference=players.loc[(players.minutes>=180)&players.position.isin(['Defender','Midfielder','Forward'])].copy()
    position_order=['Defender','Midfielder','Forward']
    rankings=[]
    for label,metric in [('Total WPA / 90','wpa_per90'),('Non-goal WPA / 90','non_goal_wpa_per90')]:
        top=reference.dropna(subset=[metric]).nlargest(10,metric)
        for pos in position_order:
            rankings.append({'Ranking':label,'Position':pos,'Players':int(top.position.eq(pos).sum())})
    return reference,pd.DataFrame(rankings),100*(evaluations['enhanced']['accuracy']-evaluations['baseline']['accuracy'])

# Plain-English reading guide. These definitions describe the existing metrics,
# without recalculating the trained model or its player values.
RANKING_GUIDE = {
    'Player': ('Name of the person who played.', 'Use this to find a particular player.'),
    'Team': ('Country the player represented in Euro 2024.', 'This is their national team, not their club.'),
    'Position': ('The player’s main job: defenders protect their goal, midfielders connect defence and attack, and forwards mainly attack.', 'Compare people with similar jobs. Each position has different responsibilities.'),
    'Minutes': ('Total playing time during the normal 90 minutes of each match.', 'More minutes usually make a comparison more reliable. Added-time actions count, but extra time after the normal match does not.'),
    'Goals': ('How many times the player scored for their team, including penalty kicks during the normal match.', 'More goals mean more goals scored, not necessarily a better overall player. Own goals do not count here.'),
    'WPA total (pp)': ('Win Probability Added: how much the team’s estimated chance of winning went up or down after the player’s recorded actions, added together.', 'Above zero: the increases outweigh the decreases. Below zero: the opposite. Zero: they balance out. This total can span many matches; it is not one chance of winning.'),
    'WPA / 90 (pp)': ('The same total WPA, expressed as an average for 90 minutes of playing time.', 'A higher number means a higher estimated contribution for the same playing time. A short playing time can make the number misleading.'),
    'Non-goal WPA / 90 (pp)': ('The part of WPA per 90 that comes from actions other than goal events, such as selected passes, runs with the ball and recoveries.', 'A higher number means the model gave more value to those other actions. The real score still matters to the model; we are not replaying a game without goals.'),
    'Goal-event WPA / 90 (pp)': ('The part of WPA per 90 that comes from goal events, including the change in shooting-chance quality when a goal is scored.', 'A positive number means goal events raised the team’s estimated chances overall. A negative number can come from an own goal. Add this to non-goal WPA to get total WPA per 90.'),
    'Non-goal positional percentile': ('A ranking from 0 to 100 for non-goal WPA per 90, compared with players who have the same main job and played at least 180 minutes.', 'Closer to 100 = nearer the top of this ranking. Around 50 = near the middle. It is not a probability or a rating of all football skills. The comparison group stays the same when filters change.'),
    'WAA proxy (pp above average)': ('How many more (or fewer) WPA points the player earned than an average player doing the same job for the same number of minutes. We compare the sum of changes in the estimated chance of winning, not goals or actual wins.', 'Positive = above average; negative = below average; zero = about average. +59 pp means 59 more points in the sum of estimated changes across matches. It does NOT mean a 59% chance of winning, scoring, or 59 extra wins. Peers must have at least 90 minutes; the average gives more weight to players with more minutes.'),
    'xG assisted / 90': ('How good the shooting chances were that the player directly set up for teammates through passes, added together and expressed per 90 minutes. Penalty shots are excluded.', 'Higher = more or better chances created. The teammate does not have to score. It is measured in expected goals, not a percentage or a count of assists.'),
    'On/off xG diff / 90': ('Compares the other teammates’ shooting chances per 90 minutes when the player was playing and when they were not, in matches with enough time in both situations.', 'Positive = teammates created more expected goals while the player was on the field. Negative = less. Zero = similar rates. N/A means there was not enough comparable playing time. It does not show that the player caused the difference.'),
}
PROFILE_GUIDE = {
    'Progressions / 90': ('How often the player moved the ball a meaningful distance towards the other team’s goal, by a successful pass or by moving with the ball.', 'Higher = more of these forward moves per 90 minutes. The project counts only moves meeting its distance and field-position rule.'),
    'Regains / 90': ('How often the player won the ball back in the selected recorded events, including cutting out an opponent’s pass.', 'Higher = more recorded recoveries per 90 minutes, not automatically better defending. A team under pressure may have more chances to win the ball back.'),
    'Losses / 90': ('How often the player lost the ball in selected ways: an opponent took it, the player failed to control it, or a dribble failed.', 'Lower = fewer of these losses per 90 minutes. The measure does not include every possible loss, such as an unsuccessful pass.'),
    'Radar chart': ('A chart showing where each player ranks from 0 to 100 on five measures, compared with others in the same position.', 'A point nearer the outer edge means a higher rank on that measure (or fewer recorded losses). Compare the shapes to see differences, rather than looking for the biggest overall shape.'),
    'Teammate xG on/off': RANKING_GUIDE['On/off xG diff / 90'],
    'Match-by-match contribution': ('The total WPA for one player in each match.', 'A bar above zero means the estimated increases outweighed the decreases in that match. Below zero means the reverse. It is not a count of wins.'),
}
MODEL_GUIDE = {
    'Win / draw / loss probability': ('The estimated chance that a team wins, ties or loses in normal playing time.', 'The three chances add to 100%. A higher win probability means the computer expects a win to be more likely, not that it is certain.'),
    'Training matches': ('Past matches the computer used to learn which game situations tend to end in wins, ties or losses.', '179 matches from the 2018 and 2022 World Cups and Euro 2020.'),
    'Held-out / test matches': ('New matches the computer had not learned from when the model was fitted.', '51 Euro 2024 matches. We check the predictions at several moments in each match.'),
    'Snapshot': ('A picture of what is known at a particular moment, such as the score and actions so far.', 'A match supplies several snapshots five minutes apart. They are related, not separate matches.'),
    'Baseline': ('A simple model used for comparison. It knows only the score and time left.', 'The enhanced model also knows selected football actions. Comparing both shows whether the extra information helps.'),
    'Accuracy': ('How often the model’s most likely answer (win, tie or loss) matches the actual final result.', 'Higher is better. 61.66% means about 62 correct answers for every 100 moments checked, not 62% of matches.'),
    'Log loss': ('A measure of how far the predicted chances are from what really happened. Very confident wrong predictions are penalised especially heavily.', 'Lower is better. Compare with the simple baseline. 0.842 is an error score, not a percentage.'),
    'Brier score (multiclass)': ('Another way to measure how far the predicted chances for all three results are from what actually happened.', 'Lower is better. Zero would mean perfect probability predictions.'),
    'Calibration': ('Checks whether the chances given by the model match how often results actually happen.', 'On the chart, a line closer to the dotted diagonal means the predicted chances agree more closely with the observed results.'),
    'Mean WPA (pp)': ('The average change in the team’s estimated winning chance after one action of a particular type.', 'Positive means an increase on average; negative means a decrease. This does not prove that the action itself helped or harmed the team.'),
    'Negative / Positive (%)': ('How many of every 100 recorded actions had a negative or positive change in the model’s estimate.', 'This describes what the computer predicted, not how many football actions succeeded. Changes effectively equal to zero count in neither group.'),
}

# Examples use everyday language and explicitly distinguish chance, points and ranks.
GUIDE_EXAMPLES = {
    'Player': 'Aymeric Laporte is the person being studied.',
    'Team': 'Spain means the Spanish national team.',
    'Position': 'A defender like Laporte is mainly responsible for protecting his own goal. Compare him with other defenders.',
    'Minutes': '495 minutes is the same amount of playing time as five and a half 90-minute matches, even if spread over six appearances.',
    'Goals': '0 means the player did not score. They may still have helped the team by moving the ball forward or stopping attacks.',
    'WPA total (pp)': 'Imagine three actions changed the estimated chance of winning by +5, −2 and +3 points. Add them: 5 − 2 + 3 = +6 points. That is total WPA. It is a running sum, not a 6% chance of winning.',
    'WPA / 90 (pp)': 'A player with +30 points in 180 minutes averages +15 points for every 90 minutes. A player with +10 points in 90 minutes averages +10. On this measure the first player ranks higher, even after allowing for playing time.',
    'Non-goal WPA / 90 (pp)': 'A player has +12 points per 90 in total. Goal events account for +8 of those points. The other actions account for +4. This shows a different part of the player’s contribution.',
    'Goal-event WPA / 90 (pp)': '+8 points means goal events account for +8 of the total per 90. −3 points can reflect an own goal (scoring against your own team). Zero means goal events made no net difference to the score.',
    'Non-goal positional percentile': '90 out of 100 means the player is roughly in the top 10% of their position on this measure. 50 is near the middle. 90 does not mean a 90% chance of anything.',
    'WAA proxy (pp above average)': 'Player: +70 WPA points. Average player with the same role and minutes: +11 points. 70 − 11 = +59 points above average. This used to appear as 0.59; the site now shows +59 pp. A score of −10 pp means 10 points below average. These are sums of changes, not a probability.',
    'xG assisted / 90': 'Two passes set up two shots: one has a 20% chance of scoring (0.20 xG) and the other 18% (0.18 xG). Together they are worth 0.38 expected goals. If this happens in 90 minutes, the player has 0.38 xG assisted / 90, even if neither shot scores.',
    'On/off xG diff / 90': 'Teammates create 1.20 expected goals per 90 with the player and 0.80 without. The difference is +0.40. A negative value would mean the opposite. We do not know whether the player caused it.',
    'Progressions / 90': '27.09 means about 27 forward moves with the ball per 90 minutes.',
    'Regains / 90': '2.00 means about two of the recorded ball recoveries or interceptions per 90 minutes.',
    'Losses / 90': '0.25 means about one of these recorded losses every four full 90-minute matches worth of playing time.',
    'Radar chart': '90 for moving the ball forward means near the top of the comparison group; 20 for winning the ball back means near the lower fifth. Different players can be strong in different areas.',
    'Match-by-match contribution': 'A bar at +12 means the ups and downs in the team’s estimated chance of winning after this player’s recorded actions added to +12 points in that match.',
    'Win / draw / loss probability': '60% win, 25% tie, 15% loss. The model thinks a win is most likely, but the other results can still happen.',
    'Training matches': 'The computer learns patterns using 179 past matches before seeing Euro 2024.',
    'Held-out / test matches': 'We use 51 matches the fitted model has not learned from to check its predictions and show player results.',
    'Snapshot': 'At minute 30 the computer knows what has happened so far, not what will happen in the next 60 minutes.',
    'Baseline': 'Can we predict the result better if we know about passes, shots and other actions as well as the score and time?',
    'Accuracy': '61 correct answers out of 100 checked moments = 61% accuracy.',
    'Log loss': '0.842 is better than 0.8987 on the same test data. A smaller error score is good; it does not mean 84.2% accuracy.',
    'Brier score (multiclass)': '0.5039 is better than 0.5416 on the same test data, because the predicted chances are closer to the actual results by this measure.',
    'Calibration': 'Imagine 100 situations where the model gives teams a 70% chance of winning. If about 70 of them really win, that level of prediction is well calibrated.',
    'Mean WPA (pp)': '+0.291 for forward passes means the estimated chance of winning rose by about 0.29 points per recorded pass of this kind, on average.',
    'Negative / Positive (%)': '92% negative for ball recoveries means the model’s win estimate fell for about 92 out of 100 of these events. It does not mean the recoveries failed or were harmful.',
}
GUIDE_EXAMPLES['Teammate xG on/off'] = GUIDE_EXAMPLES['On/off xG diff / 90']


def player_readings(who):
    """Explain actual numbers using everyday English; keep the original units."""
    def direction(v, positive, negative, zero):
        if round(float(v), 2) > 0:
            return positive
        if round(float(v), 2) < 0:
            return negative
        return zero

    def movement(v):
        return direction(v, 'The increases were greater than the decreases.',
                         'The decreases were greater than the increases.',
                         'The increases and decreases roughly balanced out.')

    out = {}
    for key, field, context in [
        ('WPA total (pp)', 'wpa', 'across all the matches the player appeared in'),
        ('WPA / 90 (pp)', 'wpa_per90', 'adjusted to 90 minutes of playing time'),
        ('Non-goal WPA / 90 (pp)', 'non_goal_wpa_per90', 'adjusted to 90 minutes, leaving out goal events'),
        ('Goal-event WPA / 90 (pp)', 'goal_wpa_per90', 'adjusted to 90 minutes, counting only goal events')]:
        val = who[field]*100
        if pd.isna(val):
            out[key] = 'N/A — there is not enough information to calculate this number.'
        else:
            out[key] = (f'{val:+.2f} percentage points. The computer added up the changes in the team’s estimated chance of winning after the player’s recorded actions, {context}. '
                        f'{movement(val)} This is a total of changes, not a new chance of winning or scoring.')
    if pd.isna(who.position_percentile):
        out['Non-goal positional percentile'] = 'N/A — the player needs at least 180 minutes to enter this comparison.'
    else:
        pct = who.position_percentile
        standing = ('near the top' if pct >= 90 else 'above the middle' if pct > 60 else 'near the middle' if pct >= 40 else 'below the middle' if pct > 10 else 'near the bottom')
        out['Non-goal positional percentile'] = (f'{pct:.2f} out of 100. When we leave out goal events, this player ranks {standing} among players in the same position with enough minutes. '
                                                 'The closer to 100, the higher the rank. This is not a percentage chance or an overall skill score.')
    if pd.isna(who.waa):
        out['WAA proxy (pp above average)'] = 'N/A — the player or comparison group does not have enough qualifying playing time.'
    else:
        bench = who.peer_wpa_per90*who.minutes/90
        pp = who.waa*100
        conclusion = direction(pp, f'about {abs(pp):.2f} points above the average',
                               f'about {abs(pp):.2f} points below the average', 'roughly the same as the average')
        out['WAA proxy (pp above average)'] = (f'{pp:+.2f} pp. In {who.minutes:.0f} minutes, {who.player} earned {who.wpa*100:+.2f} WPA points. '
                           f'An average player in the same position, given those same minutes, would score {bench*100:+.2f} points at the observed average rate. '
                           f'Subtract the average: ({who.wpa*100:+.2f}) − ({bench*100:+.2f}) ≈ {pp:+.2f} points. '
                           f'This is {conclusion}. The old WAA display was {who.waa:+.2f}; it is the same score divided by 100. '
                           'Think of these points as a running total of small rises and falls in the computer’s winning-chance estimates across many actions and matches. '
                           'It does not mean that the player increased the chance of winning one match by that amount, or that they had that chance of scoring.')
    out['xG assisted / 90'] = ('N/A — this number is unavailable.' if pd.isna(who.xg_assisted_per90) else
        f'{who.xg_assisted_per90:.3f} expected goals per 90 minutes. The player’s passes set up shots for teammates. Add the chance of each of those shots becoming a goal (excluding penalties), then adjust for playing time. That is what this number measures. A higher number means more or better shooting chances, even if the teammates did not score. It is not a percentage.')
    if pd.isna(who.teammate_uplift):
        out['On/off xG diff / 90'] = 'N/A — there was not enough comparable time with and without the player in the same matches. This does not mean the player made no difference.'
    else:
        diff = who.teammate_uplift
        phrase = direction(diff, f'{abs(diff):.2f} more', f'{abs(diff):.2f} fewer', 'about the same number of')
        out['On/off xG diff / 90'] = (f'{diff:+.2f} expected goals per 90. When the player was on the field, other teammates created chances worth {who.teammate_xg_on_per90:.2f} expected goals per 90. '
                                     f'When the player was off, they created {who.teammate_xg_off_per90:.2f}. That is {phrase} expected goals with the player on the field. '
                                     f'Only {who.on_minutes:.0f} minutes on and {who.off_minutes:.0f} minutes off qualified for this comparison. '
                                     'Other factors, such as the opponents and score, may explain the difference. It does not prove the player caused it.')
    return out


def show_player_readings(who, keys=None):
    readings = player_readings(who)
    selected_keys = keys if keys is not None else readings
    for key in selected_keys:
        st.markdown(f'**{key}**')
        if key == 'WAA proxy (pp above average)' and pd.notna(who.waa):
            bench = who.peer_wpa_per90 * who.minutes / 90 * 100
            a,b,c = st.columns(3)
            a.metric('Player’s total WPA', f'{who.wpa*100:+.2f} pp')
            b.metric('Average for the same minutes', f'{bench:+.2f} pp')
            c.metric('Difference above average', f'{who.waa*100:+.2f} pp')
        st.write(readings[key])
        if key == 'WPA / 90 (pp)' and pd.notna(who.wpa_per90) and who.minutes > 0:
            st.caption(f'Calculation: {who.wpa*100:+.2f} total points ÷ {who.minutes:.2f} minutes × 90 = {who.wpa_per90*100:+.2f} points per 90 minutes.')
        if key == 'Non-goal WPA / 90 (pp)' and pd.notna(who.non_goal_wpa_per90):
            st.caption(f'Calculation: {who.wpa_per90*100:+.2f} total points per 90 − ({who.goal_wpa_per90*100:+.2f} goal-event points per 90) ≈ {who.non_goal_wpa_per90*100:+.2f}.')
        if key == 'xG assisted / 90' and pd.notna(who.xg_assisted_per90):
            st.caption(f'Across {who.minutes:.0f} minutes, the player set up non-penalty shots worth {who.xg_assisted_per90*who.minutes/90:.2f} expected goals in total. For 90 minutes, that becomes {who.xg_assisted_per90:.3f}.')


def guide_table(definitions):
    lines=['| Metric | What it means | How to read it | Example |','| --- | --- | --- | --- |']
    for key,(meaning,interpretation) in definitions.items():
        lines.append(f'| **{key}** | {meaning} | {interpretation} | {GUIDE_EXAMPLES.get(key, "—")} |')
    st.markdown('\n'.join(lines))

def guide_cards(definitions):
    """Readable glossary with one term per expandable section."""
    for key, (meaning, interpretation) in definitions.items():
        with st.expander(key):
            st.markdown('**What does it mean?**')
            st.write(meaning)
            st.markdown('**Example**')
            st.write(GUIDE_EXAMPLES.get(key, ''))
            st.markdown('**How should I read it?**')
            st.write(interpretation)

def ranking_column_config():
    # Header tooltips complement the accessible, expandable text guide.
    return {name:st.column_config.Column(label=name,help=meaning+' '+interpretation+' Example: '+GUIDE_EXAMPLES.get(name,''))
            for name,(meaning,interpretation) in RANKING_GUIDE.items()}

RANK_BY_GUIDE = {
    'non_goal_wpa_per90':'Non-goal WPA / 90 (pp)', 'wpa_per90':'WPA / 90 (pp)',
    'wpa':'WPA total (pp)', 'position_percentile':'Non-goal positional percentile',
    'waa':'WAA proxy (pp above average)', 'xg_assisted_per90':'xG assisted / 90', 'teammate_uplift':'On/off xG diff / 90',
}

with overview_tab:
    section_label('01 / Overview')
    st.header('Discover the value beyond goals')
    st.write('Scoring is only part of football. Players also move the ball forward, win it back and help others get chances to score. This site uses past matches to estimate how selected actions relate to a team’s chances of winning.')
    st.caption('For anyone curious about football, including people who look for new players for a team. These numbers help you ask better questions; they cannot tell you everything about a player.')
    st.markdown('**First visit?** Open **Metrics guide** to learn what each number means, then use Player rankings to explore the data.')
    st.caption('Quick reading tip: 40% to 45% is a rise of 5 percentage points. We add those rises and falls after a player’s actions across matches. WAA compares that total with an average player doing the same job for the same number of minutes. xG measures how good a shooting chance is, even if nobody scores.')
    reference,composition,accuracy_delta=overview_summary(p,evals)
    st.subheader('What we learned from Euro 2024')
    a,b,c=st.columns(3)
    a.metric('Test accuracy',f"{evals['enhanced']['accuracy']:.2%}",f'{accuracy_delta:+.2f} pp vs baseline',help=MODEL_GUIDE['Accuracy'][0])
    base=evals['baseline']['log_loss'];enh=evals['enhanced']['log_loss']
    b.metric('Test log loss',f'{enh:.3f}',f'{enh-base:+.3f} vs baseline',delta_color='inverse',help=MODEL_GUIDE['Log loss'][0]+' Lower is better.')
    c.metric('Eligible outfield players',len(reference),help='At least 180 nominal regulation minutes.')
    st.caption('We check how well the model predicts the final result at five-minute intervals in new matches. Better predictions do not prove that a particular player caused a win.')
    if len(reference)>=10:
        left,right=st.columns([1.25,1])
        with left:
            st.markdown('**Who ranks higher when we leave out goals?**')
            chart=px.bar(composition,x='Ranking',y='Players',color='Position',barmode='stack',
                color_discrete_map={'Defender':'#28B8A7','Midfielder':'#6FA8F0','Forward':'#E3AE61'},
                category_orders={'Ranking':['Total WPA / 90','Non-goal WPA / 90'],'Position':['Defender','Midfielder','Forward']})
            chart.update_traces(texttemplate='%{y}',textposition='inside',insidetextanchor='middle',textfont=dict(color='#10242B',size=14))
            for trace in chart.data:
                trace.text=[str(int(v)) if v else '' for v in trace.y]
                trace.texttemplate='%{text}'
            chart.update_layout(height=335,margin=dict(t=16,l=8,r=8,b=30),xaxis_title=None,legend=dict(orientation='h',y=-.20),yaxis=dict(range=[0,10],dtick=2,title='Top 10 players'))
            show_chart(chart)
        with right:
            st.markdown('**Players who stand out in these measures**')
            leader=reference.sort_values('non_goal_wpa_per90',ascending=False).iloc[0]
            creator=reference.sort_values('xg_assisted_per90',ascending=False).iloc[0]
            st.metric(f'{leader.player} · non-goal WPA / 90',f'{leader.non_goal_wpa_per90*100:.2f} pp',help=RANKING_GUIDE['Non-goal WPA / 90 (pp)'][0])
            st.caption(f'{leader.team} · {leader.position} · {leader.minutes:.0f} minutes')
            st.metric(f'{creator.player} · xG assisted / 90',f'{creator.xg_assisted_per90:.3f}',help=RANKING_GUIDE['xG assisted / 90'][0])
            st.caption(f'{creator.team} · {creator.position} · {creator.minutes:.0f} minutes')
        st.caption('Both top-ten lists use players (other than goalkeepers) with at least 180 minutes. The second list leaves out points from goal events, but the model still knows the real score.')
    st.subheader('Explore the platform')
    cards=st.columns(3)
    for col,(name,desc) in zip(cards,[
        ('01 · Player rankings','Find players by country or role. Compare their estimated contribution to winning, with and without goals, and chances they create for others.'),
        ('02 · Player comparison','Compare two players with the same job, see which actions explain their scores, and explore the chances their teammates created.'),
        ('03 · Match replay','Watch how each team’s estimated chances of winning, tying or losing change as the match unfolds.')]):
        with col:
            number,title=name.split(' · ',1)
            feature_card(number,title,desc)
    st.subheader('How the model works')
    steps=st.columns(3)
    for col,(name,desc) in zip(steps,[('Historical events','World Cups 2018 and 2022 and Euro 2020.'),('Machine learning','The computer learns from past games to estimate the chances of a win, tie or loss. The statistical method is called multinomial logistic regression.'),('Before and after an action','Compare the estimated chance of winning just before and just after an action, keeping the match time the same.')]):
        with col:
            feature_card('MODEL',name,desc)
    st.info('A player’s numbers also depend on their team, opponents and role. A high score is not proof that they are the better player. See Methodology for more detail.')
    st.caption('Data: StatsBomb Open Data. Independent educational analysis.')

with guide_tab:
    section_label('02 / Learn the metrics')
    st.header('Understand the numbers')
    st.write('New to football or statistics? Start here. Every number is explained in everyday English, with examples and what to look for when comparing players.')
    st.subheader('Three concepts to know first')
    c1,c2,c3=st.columns(3)
    with c1:
        st.markdown('**WPA — Win Probability Added**')
        st.metric('Example: one action','+5 pp',help='45% after minus 40% before = 5 percentage points.')
        st.write('Imagine the computer thinks a team has a 40 in 100 chance of winning. After a player passes the ball forward, the estimate becomes 45 in 100. The difference is 5 percentage points (pp). Add these ups and downs across the player’s actions to get their total WPA.')
        st.caption('This is what the computer estimated, not proof the pass caused the increase.')
    with c2:
        st.markdown('**xG — Expected Goals**')
        st.metric('Example: one shot','0.20 xG')
        st.write('A player kicks the ball towards the goal. A shot worth 0.20 xG has an estimated 20 in 100 chance of scoring. Even if it misses, it still counts as a chance. Add up the xG of several shots to measure how many goals we would expect from those chances.')
        st.caption('StatsBomb supplies the estimated chance of scoring for each shot.')
    with c3:
        st.markdown('**Per 90 — Standardised playing time**')
        st.metric('Example: 30 pp in 180 min','15 pp / 90')
        st.write('Some players are on the field much longer than others. To compare fairly, we show their average contribution for the same 90 minutes of playing time, the length of a normal match. If someone earns 30 points in 180 minutes, that is 15 points per 90.')
        st.caption('pp = percentage points. A change from 40% to 45% is a difference of 5 percentage points.')
    st.divider()
    st.subheader('WAA: did this player do better than an average player?')
    st.write('Imagine two defenders both play 495 minutes in a tournament. We add the rises and falls in their teams’ estimated chances of winning after their actions. Those sums are WPA points. One player earns 70 points; the average defender earns 11 points for the same amount of playing time. The difference tells us how far above average the player is.')
    a,b,c=st.columns(3)
    a.metric('1. Player’s total WPA','+70 pp')
    b.metric('2. Average for the same minutes','+11 pp')
    c.metric('3. Above-average contribution','+59 pp')
    st.markdown('**70 − 11 = 59 more points than average.** The previous WAA scale showed this as **+0.59** (59 divided by 100). Both numbers describe the same comparison.')
    st.write('If another defender earned only 1 point against that 11-point average, their score would be −10 pp (formerly −0.10). If they earned 11 points, their score would be zero.')
    st.info('Think of WAA as a comparison of running totals across matches, not a new chance of winning. +59 pp does not mean 59% more likely to win, a 59% chance of scoring, or 0.59 actual extra wins. A positive score simply means the computer’s estimated changes added up to more than the positional average.')
    st.caption('Made-up example. Below, choose a real player to see their actual numbers calculated in exactly the same way.')
    st.subheader('Real examples: interpret any player’s numbers')
    st.write('Choose any player to see their actual results explained in everyday language. Start with Aymeric Laporte: he did not score, but his other recorded actions stand out in our model.')
    reader_pool=p[p.position.isin(['Defender','Midfielder','Forward'])].sort_values('player').reset_index(drop=True)
    if not reader_pool.empty:
        default_index=reader_pool.index[reader_pool.player.str.contains('Aymeric Laporte',case=False,regex=False,na=False)].tolist()
        selected=st.selectbox('Choose a player to explain their numbers',reader_pool.index,index=default_index[0] if default_index else 0,
            format_func=lambda i:f'{reader_pool.loc[i,"player"]} — {reader_pool.loc[i,"team"]}',key='guide_reader')
        reader=reader_pool.loc[selected]
        st.caption(f'{reader.player} · {reader.team} · {reader.position} · {reader.minutes:.0f} nominal minutes · {reader.matches} matches')
        a,b,c=st.columns(3)
        a.metric('Goals scored',int(reader.goals))
        b.metric('Total WPA (pp)',fmt(reader.wpa,100))
        c.metric('Non-goal WPA / 90 (pp)',fmt(reader.non_goal_wpa_per90,100))
        show_player_readings(reader)
        st.caption('The computer calculates with unrounded numbers, so displayed totals may differ by 0.01 point when you subtract them.')
    st.subheader('Player rankings: every column explained')
    st.write('Click any column name below. You will see what it means, a simple example and how to tell whether a value is high, low, positive or negative.')
    guide_cards(RANKING_GUIDE)
    st.subheader('Player comparison: additional measures and charts')
    guide_cards(PROFILE_GUIDE)
    st.caption('For the with/without comparison, a player needs at least ten minutes in and ten minutes out of each included match, plus at least 45 minutes in each situation across those matches. We exclude penalty shots and the selected player’s own shots. Other differences between the two situations can affect the result.')
    st.subheader('Match replay: what happened during the game?')
    st.markdown('''- The three lines show estimated win, draw and loss probabilities over time. Hover over the chart to see the estimates at a given moment.
- Dotted vertical lines mark goal events. The two tables show actions after which the team’s estimated chance of winning rose or fell the most.
- **Progressive pass:** a completed pass moving the ball sufficiently forward. **Carry:** a player moves the ball while keeping possession (only selected progressive carries are modelled).
- **Ball recovery / interception:** regaining the ball or cutting out an opponent’s pass. **Dispossessed / miscontrol / incomplete dribble:** selected ways of losing the ball.
- **Non-goal shot:** a shot that did not score but still adds to the team’s accumulated xG. **Goal event:** a scoring event, including an own goal when recorded. An own goal can have negative WPA for the acting team.
- A normal match lasts 90 minutes, split into two halves. Added-time actions appear at minute 45 or 90. Extra time and penalty shoot-outs are excluded. Both teams start with equal estimated chances of winning because the computer does not know which team is stronger before the match.''')
    st.subheader('Model quality: what do the evaluation numbers mean?')
    guide_cards(MODEL_GUIDE)
    st.subheader('How to use the ranking in practice')
    st.markdown('''1. Keep **Minimum minutes** at 180 or raise it for a longer-playing sample. The tournament summary and positional percentile use a fixed 180-minute reference, even if you change the ranking filter.
2. Choose a national team or position, or leave the national team filter empty to include all teams.
3. Choose **Non-goal WPA / 90** to look beyond goals, **WPA / 90** to include goals, or **xG assisted / 90** to find players who set up shooting chances for others.
4. Open **Player comparison** to understand how two players’ action profiles differ. Use **Match replay** to explore the underlying match events.''')
    st.info('These numbers are estimates, not a complete rating of talent. The computer does not see everything, such as movements without the ball or goalkeeper saves. It sometimes gives a negative score to a useful-looking action, including winning the ball back. That does not prove the action was harmful. Other factors may explain the result.')
    st.caption('Examples with hypothetical probabilities and shots illustrate the concepts. The interactive player example uses the loaded Euro 2024 results.')

with ranking_tab:
    section_label('03 / Explore players')
    st.header('Who contributed most?')
    st.caption('WPA = changes in the estimated chance of winning. xG = quality of shooting chances, measured in expected goals. pp = percentage points. / 90 = average for 90 minutes. Open Metrics guide for examples.')
    reference=p[(p.minutes>=180)&p.position.isin(['Defender','Midfielder','Forward'])]
    if len(reference)>=10:
        raw=reference.nlargest(10,'wpa_per90'); non=reference.nlargest(10,'non_goal_wpa_per90')
        raw_f=int(raw.position.eq('Forward').sum());non_f=int(non.position.eq('Forward').sum())
        lead=non.iloc[0]
        st.markdown('**Tournament insight · minimum 180 minutes**')
        a0,b0,c0=st.columns(3)
        a0.metric('Eligible outfield players',len(reference))
        b0.metric('Forwards in top 10',f'{non_f}/10',delta=f'{non_f-raw_f:+d} vs total WPA',delta_color='off',help='Number of forwards among the top ten on non-goal WPA per 90, compared with the top ten on total WPA per 90. Fixed 180-minute tournament sample.')
        c0.metric('Leading non-goal WPA / 90',f'{100*lead.non_goal_wpa_per90:.2f} pp')
        st.caption(f'{lead.player} ({lead.team}) leads the non-goal ranking. Leaving out points from goals changes the ranking, but the model still uses the real score.')
    st.caption('We study only certain actions with the ball. A higher score does not necessarily mean a better player. Goalkeepers are not ranked because the model does not measure their saves.')
    a,b,c=st.columns([1,1,1])
    teams=a.multiselect('National team',sorted(p.team.unique()))
    positions=b.multiselect('Position', ['Defender','Midfielder','Forward'],default=['Defender','Midfielder','Forward'])
    mins=c.slider('Minimum minutes',0,630,180,step=15)
    st.caption('We start with a minimum of 180 minutes (two full matches worth of playing time) to avoid judging players on very short appearances. Your filters change the chart and table, but the summary and comparison ranks still use the same 180-minute group.')
    label=st.selectbox('Rank by',list(metric_options),help='Choose the metric used to sort the chart and table. Definitions are in Metrics guide and the table help below.');metric=metric_options[label]
    explanation=RANKING_GUIDE[RANK_BY_GUIDE[metric]]
    st.caption(explanation[0]+' '+explanation[1])
    st.caption(GUIDE_EXAMPLES[RANK_BY_GUIDE[metric]])
    f=p[p.position.isin(positions)&(p.minutes>=mins)]
    if teams:f=f[f.team.isin(teams)]
    f=f.dropna(subset=[metric]).sort_values(metric,ascending=False)
    if f.empty: st.info('No players match these filters. Try lowering the minimum minutes or changing the metric.')
    else:
        q=f.head(15).copy();q['value']=q[metric]*(100 if metric in ('wpa','wpa_per90','non_goal_wpa_per90','waa') else 1);q['label']=q.player+' · '+q.team
        fig=px.bar(q,x='value',y='label',orientation='h',color='position',labels={'value':label,'label':'','position':'Position'},hover_data=['minutes','goals'],
                   category_orders={'label':q['label'].tolist()},
                   color_discrete_map={'Defender':'#28B8A7','Midfielder':'#6FA8F0','Forward':'#E3AE61'})
        fig.update_yaxes(categoryorder='array',categoryarray=q['label'].tolist(),autorange='reversed')
        fig.update_layout(height=max(360,35*len(q)+110),margin=dict(l=12,r=18,t=15,b=18),legend_title_text='Position',legend=dict(orientation='h',y=-.13));show_chart(fig)
        if metric=='position_percentile':
            st.caption('The comparison is against players with the same role and at least 180 minutes. A player with fewer minutes does not get a rank here.')
        if metric=='teammate_uplift':
            st.caption('Only matches with enough playing time both with and without the player are included. A missing value means we cannot make a fair comparison, not that the player had no impact.')
        st.markdown('**Read the player table**')
        with st.expander('What does the top player’s score mean?', expanded=True):
            st.write(f'{f.iloc[0].player} — {f.iloc[0].team}')
            show_player_readings(f.iloc[0],[RANK_BY_GUIDE[metric]])
        st.caption('Hover over a column name to learn what it means. Scroll sideways to see every column. None/N/A means not enough information, not zero.')
        with st.expander('How to read every column'):
            guide_table(RANKING_GUIDE)
        st.dataframe(view_table(f),hide_index=True,use_container_width=True,column_config=ranking_column_config())
        st.caption('The downloadable raw data keeps WPA and WAA in their original probability-unit scale: 0.59 in the waa column corresponds to 59 pp on this screen.')
        st.download_button('Download filtered player data',f.to_csv(index=False),'player_ranking.csv','text/csv')

with comparison_tab:
    section_label('04 / Compare profiles')
    st.header('Player profile & peer comparison')
    st.caption('WPA tells you how the team’s estimated chance of winning changed after a player’s actions. xG tells you how good shooting chances were. Open Metrics guide for simple examples.')
    eligible=p[(p.minutes>=45)&(~p.position.isin(['Goalkeeper','Unknown']))].copy()
    if eligible.empty:st.info('Not enough player minutes.')
    else:
        eligible['label']=eligible.player+' — '+eligible.team
        eligible=eligible.sort_values('label').reset_index(drop=True)
        i=st.selectbox('Select a player',eligible.index,format_func=lambda x:eligible.loc[x,'label']);r=eligible.loc[i]
        st.subheader(r.player);st.caption(f'{r.team}  •  {r.position}  •  {r.minutes:.0f} minutes  •  {r.matches} matches')
        c1,c2,c3,c4=st.columns(4)
        c1.metric('WPA / 90 (pp)',fmt(r.wpa_per90,100),help=RANKING_GUIDE['WPA / 90 (pp)'][0]);c2.metric('Above-average WPA (pp)',fmt(r.waa,100),help=RANKING_GUIDE['WAA proxy (pp above average)'][1]);c3.metric('xG assisted / 90',fmt(r.xg_assisted_per90),help=RANKING_GUIDE['xG assisted / 90'][0]);c4.metric('Teammate xG on/off',fmt(r.teammate_uplift),help=RANKING_GUIDE['On/off xG diff / 90'][0])
        st.caption('This compares chances created by teammates with and without the player in qualifying matches. It does not prove the player caused the difference. N/A means there was not enough comparable time.')
        with st.expander('What do this player’s numbers actually mean?'):
            show_player_readings(r)
        peers=eligible[(eligible.position==r.position)&(eligible.player_id!=r.player_id)&(eligible.minutes>=90)]
        if not peers.empty:
            j=st.selectbox('Compare with another player in the same position',peers.index,format_func=lambda x:eligible.loc[x,'label']);s=eligible.loc[j]
            metrics={'WPA / 90 (pp)':('wpa_per90',100),
                     'Non-goal WPA / 90 (pp)':('non_goal_wpa_per90',100),
                     'Goal-event WPA / 90 (pp)':('goal_wpa_per90',100),
                     'WAA proxy (pp above average)':('waa',100),'xG assisted / 90':('xg_assisted_per90',1),
                     'Progressions / 90':('progressions_per90',1),'Regains / 90':('regains_per90',1),'Losses / 90':('losses_per90',1)}
            rows=[]
            for k,(field,factor) in metrics.items():
                rows.append({'Metric':k,r.player+' · '+r.team:fmt(r[field],factor),s.player+' · '+s.team:fmt(s[field],factor)})
            with st.expander('How to interpret this player comparison'):
                definitions={k:(RANKING_GUIDE['WAA proxy (pp above average)'] if k=='WAA proxy (pp above average)' else RANKING_GUIDE.get(k,PROFILE_GUIDE.get(k))) for k in metrics}
                guide_table(definitions)
            st.table(pd.DataFrame(rows))
            st.subheader('Positional performance profile')
            st.caption('The closer a point is to the edge, the higher the player ranks on that measure compared with players in the same role. On the ball-loss measure, fewer losses give a higher rank.')
            if min(r.minutes,s.minutes)<180:
                st.info('Choose two players with at least 180 minutes to display the percentile radar.')
            else:
                theta=[a[0] for a in PROFILE_AXES]
                fig=go.Figure()
                for who,color,fill in [(r,'#28B8A7','rgba(40,184,167,0.16)'),(s,'#6FA8F0','rgba(111,168,240,0.12)')]:
                    vals=[peer_percentile(p,who,field,reverse=rev) for _,field,rev in PROFILE_AXES]
                    if not np.all(np.isfinite(vals)):
                        continue
                    fig.add_trace(go.Scatterpolar(r=vals+[vals[0]],theta=theta+[theta[0]],name=who.player+' · '+who.team,
                        fill='toself',fillcolor=fill,line=dict(color=color,width=3),
                        hovertemplate='%{theta}: %{r:.1f} percentile<extra>%{fullData.name}</extra>'))
                if fig.data:
                    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#E6EDF3'),polar=dict(bgcolor='#192634',
                        radialaxis=dict(visible=True,range=[0,100],tickvals=[0,25,50,75,100],gridcolor='#526273',linecolor='#526273',tickfont=dict(color='#B5C4D1')),
                        angularaxis=dict(direction='clockwise',gridcolor='#526273',linecolor='#526273',tickfont=dict(color='#E6EDF3'))),
                        height=440,margin=dict(t=45,b=55,l=85,r=85),legend=dict(orientation='h',y=-.12))
                    show_chart(fig)
                    st.caption('The reference group is players in the same position with at least 180 minutes. The shape helps you see different playing styles; it is not a complete skill rating.')
                else:
                    st.info('Not enough observations for a complete percentile profile.')
            st.subheader('Which actions explain their WPA scores?')
            st.caption('Bars pointing right show actions after which the estimated chance of winning went up more than it went down. Bars pointing left show the opposite. The numbers add up to each player’s WPA per 90, but do not prove the actions caused the changes.')
            breakdown=pd.concat([player_action_values(pm,events,r),player_action_values(pm,events,s)],ignore_index=True)
            if breakdown.empty:
                st.info('No actions scored by the model in these appearances.')
            else:
                # Display every action category for each player, including zeros for unobserved categories.
                names=[r.player+' · '+r.team,s.player+' · '+s.team]
                order=breakdown.groupby('Action')['WPA / 90 (pp)'].apply(lambda x:x.abs().sum()).sort_values(ascending=False).index.tolist()
                chart=breakdown.set_index(['Player','Action']).reindex(pd.MultiIndex.from_product([names,order],names=['Player','Action']),fill_value=0).reset_index()
                fig=px.bar(chart,x='WPA / 90 (pp)',y='Action',color='Player',barmode='group',orientation='h',
                    category_orders={'Action':order,'Player':names},color_discrete_sequence=['#28B8A7','#6FA8F0'],hover_data=['Events'])
                fig.update_yaxes(categoryorder='array',categoryarray=order,autorange='reversed')
                fig.add_vline(x=0,line_width=1,line_color='gray')
                fig.update_layout(height=max(340,68*len(order)),margin=dict(t=10,l=0,r=10,b=10),legend=dict(orientation='h',y=-.15))
                show_chart(fig)
                st.caption('Add the positive and negative bars to get the player\'s WPA per 90 (before rounding). This shows how the computer arrived at the score, not what would happen if the player were replaced.')
        st.subheader('Beyond the goals: action-value breakdown')
        b1,b2,b3=st.columns(3)
        b1.metric('Non-goal WPA / 90 (pp)',fmt(r.non_goal_wpa_per90,100))
        b2.metric('Goal-event WPA / 90 (pp)',fmt(r.goal_wpa_per90,100))
        b3.metric('Non-goal positional percentile',fmt(r.position_percentile,1,1))
        st.caption('Add the first two numbers to get WPA per 90. The first leaves out changes from goal events; the second counts only those changes. The rank compares players with the same role and at least 180 minutes.')
        st.subheader('How does this player create chances for others?')
        st.caption('The bars show how good the shooting chances were that this player set up for each teammate through passes, even if the teammate missed. Penalties are left out. A larger bar means more or better chances created.')
        outgoing=links[(links.passer_id==r.player_id)&(links.team==r.team)]
        if not outgoing.empty:
            partners=outgoing.groupby('shooter',as_index=False).agg(xG=('xg','sum'),Shots=('xg','size')).sort_values('xG')
            fig=px.bar(partners,x='xG',y='shooter',orientation='h',hover_data=['Shots'],labels={'shooter':'Teammate','xG':'Non-penalty xG from assisted shots'});fig.update_layout(height=max(280,55*len(partners)));show_chart(fig)
        else:st.info('No recorded non-penalty shot assists for this player in the selected dataset.')
        if pd.notna(r.teammate_uplift):
            g=go.Figure(go.Bar(x=['Player on pitch','Player off pitch'],y=[r.teammate_xg_on_per90,r.teammate_xg_off_per90],marker_color=[MINT,BLUE]));g.update_layout(yaxis_title='Other teammates’ xG per 90',height=280,margin=dict(t=10));show_chart(g)
            st.caption(f'Eligible appearances: {r.on_minutes:.0f} on-pitch vs {r.off_minutes:.0f} off-pitch nominal minutes. Other factors may explain the difference; it does not prove that the player caused it.')
        else:st.info(f'Not enough comparable on/off minutes: {r.on_minutes:.0f} eligible on / {r.off_minutes:.0f} eligible off. Only appearances with at least 10 minutes in each condition count; at least 45 aggregate minutes per condition are required.')
        st.subheader('Match-by-match contribution')
        z=pm[(pm.player_id==r.player_id)&(pm.team==r.team)].merge(m[['match_id','home','away','date']],on='match_id').sort_values('date')
        z['Match']=z.home+' vs '+z.away;z['WPA (pp)']=z.wpa*100
        show_chart(px.bar(z,x='Match',y='WPA (pp)',hover_data=['minutes','goals']))

with replay_tab:
    section_label('05 / Match analysis')
    st.header('Replay the turning points')
    st.caption('The lines are estimated probabilities of each final result. Hover to inspect a moment; the three probabilities sum to 100%. A probability is not a guarantee.')
    mm=m.sort_values(['date','match_id']).reset_index(drop=True)
    midx=st.selectbox('Select a match',mm.index,format_func=lambda i:f"{mm.loc[i,'date']} · {mm.loc[i,'home']} vs {mm.loc[i,'away']}");mr=mm.loc[midx];mid=mr.match_id
    st.markdown(f'<div class="bts-scoreboard"><div class="bts-kicker">EURO 2024 · FINAL REGULATION SCORE</div>'
                f'<div class="bts-score-grid"><div class="bts-team">{escape(str(mr.home))}</div>'
                f'<div class="bts-score">{escape(str(mr.home_goals))} – {escape(str(mr.away_goals))}</div>'
                f'<div class="bts-team">{escape(str(mr.away))}</div></div>'
                '<p class="bts-footnote">Regulation time only · extra time and penalty shoot-outs excluded</p></div>',unsafe_allow_html=True)
    cc=curve[curve.match_id==mid].sort_values(['minute','index']);ee=events[events.match_id==mid]
    fig=go.Figure()
    for key,label,color in [('home_win',mr.home,'#6DE4C7'),('draw','Draw','#B3C2CF'),('away_win',mr.away,'#E3AE61')]:
        fig.add_trace(go.Scatter(x=cc.minute,y=cc[key]*100,name=label,line=dict(color=color,width=2.8),mode='lines'))
    for t in ee.loc[ee.is_goal.astype(str).str.strip().str.lower().isin(['true','1','1.0']),'minute'].unique():fig.add_vline(x=float(t),line_width=1,line_dash='dot',line_color='gray')
    fig.update_layout(xaxis_title='Nominal match minute',yaxis_title='Estimated probability (%)',yaxis_range=[0,100],height=430,hovermode='x unified',legend_orientation='h',margin=dict(t=15));show_chart(fig)
    st.caption('Dotted lines mark goals. Actions in added time are shown at minute 45 or 90. Probability is an estimate, not the known final outcome.')
    st.caption('The model has no pre-match team-strength or player-identity inputs. At kick-off both teams receive the same win probability. Later differences come from observed match state.')
    a,b=st.columns(2)
    a.subheader('Biggest positive changes');b.subheader('Biggest negative changes')
    a.caption('Largest increases in the acting team’s estimated win probability, measured in pp.');b.caption('Largest decreases in the acting team’s estimated win probability, measured in pp.')
    for col,z in [(a,ee[ee.wpa>1e-10].nlargest(10,'wpa')),(b,ee[ee.wpa< -1e-10].nsmallest(10,'wpa'))]:
        zz=z[['minute','player','team','event','wpa']].copy();zz.wpa*=100
        zz['event']=zz.event.replace({'Dribble':'Incomplete dribble','Pass':'Progressive pass','Carry':'Progressive carry'})
        col.dataframe(zz.rename(columns={'wpa':'WPA (pp)'}).round(2),hide_index=True,use_container_width=True)

with methodology_tab:
    section_label('06 / Model validation')
    st.header('Is the model reliable?')
    st.caption('New to Accuracy, Log loss or Brier score? See Metrics guide for plain-English definitions and examples.')
    st.write('Training: World Cups 2018 and 2022 and Euro 2020. Test: Euro 2024 only. Each training/evaluation row is a five-minute snapshot before the final regulation-time result. No final-match statistics enter the features.')
    with st.expander('Model specification: inputs, target and validation'):
        st.markdown('''- **Target:** regulation-time home-side win, draw or away-side win, excluding extra time and shoot-outs.
- **Algorithm:** L2-regularised multinomial logistic regression, with standardised features and fixed C = 0.3. Predictions are averaged across mirrored home/away representations to avoid an artificial home advantage.
- **Baseline:** nominal match time, signed and absolute goal difference, and their time interactions.
- **Enhanced:** additionally uses cumulative differences in shot xG, successful progressive actions, selected ball regains and losses, each with a time interaction.
- **Progressive action:** completed pass or carry advancing at least 10 StatsBomb coordinate units and ending at x >= 60.
- **Validation:** historical tournaments for fitting, Euro 2024 for testing. The five-minute observations span nominal minutes 0 to 85; snapshots from a match share its final outcome and are not independent.
- **Before and after an action:** differences between the model probabilities before and after selected events, holding time constant.''')
    comparison=pd.DataFrame([{'Model':'Score + time baseline',**evals['baseline']},{'Model':'Enhanced event-state model',**evals['enhanced']}])
    st.dataframe(comparison.round(4),hide_index=True,use_container_width=True)
    st.caption('Lower log loss and multiclass Brier score are better; higher accuracy is better. Snapshots within a match are correlated.')
    with st.expander('Understand the evaluation metrics'):
        guide_table({k:MODEL_GUIDE[k] for k in ['Baseline','Accuracy','Log loss','Brier score (multiclass)','Calibration']})
    if evals['enhanced']['log_loss']>=evals['baseline']['log_loss']:st.warning('The enhanced model did not beat the score/time baseline on held-out log loss. Treat action rankings as exploratory; do not claim improved prediction.')
    c=d['calibration'];fig=go.Figure();fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name='Perfect calibration',line=dict(dash='dot',color='#B3C2CF',width=2)));fig.add_trace(go.Scatter(x=c.predicted,y=c.observed,mode='lines+markers',name='Enhanced model',line=dict(color=MINT,width=3),marker=dict(size=8),text=c.n,hovertemplate='Predicted %{x:.2f}<br>Observed %{y:.2f}<br>States %{text}<extra></extra>'));fig.update_layout(xaxis_title='Mean estimated home-side win probability',yaxis_title='Observed home-side win frequency',xaxis_range=[0,1],yaxis_range=[0,1],height=360,margin=dict(t=10));show_chart(fig)
    st.subheader('Prediction quality vs. action valuation')
    st.write('Predicting the match outcome and estimating the value of an individual action are different tasks. Better held-out prediction does not establish that the signed event attributions are valid causal effects.')
    audit=action_diagnostics(events)
    st.dataframe(audit.round(3),hide_index=True,use_container_width=True)
    st.caption('All model-scored events in the held-out tournament, including unattributed actions. Shares use the acting team’s win probability; near-zero changes count in neither share. Passes and carries are selected progressive actions; the dribble category includes only incomplete dribbles. Negative goal events include own goals against the acting team.')
    recovery=audit[audit.Action=='Ball Recovery']
    if not recovery.empty and recovery.iloc[0]['Mean WPA (pp)']<0:
        st.warning('The model associates recorded ball recoveries with lower win probability on average. Recoveries enter the regression as positive increments to the cumulative count; the learned association is not constrained to be positive. This may reflect match state, pressure, or omitted variables. Do not interpret it as evidence that winning the ball is harmful.')
    st.caption('This sign audit is exploratory on Euro 2024, not a basis for tuning on the held-out test. Future models should validate changes on historical tournaments before testing on a new unseen competition.')
    st.subheader('Metric definitions')
    st.markdown('''**WPA:** change in estimated team win probability after a selected event, holding time constant. Sum over a player's events; multiply by 100 for percentage points. Progressive completed passes/carries, regains, selected losses, shots and goals are modelled. This is a model attribution, not an isolated causal contribution.

**Non-goal WPA:** sum of the WPA of events not marked as goals, divided by nominal minutes and scaled to 90. The entire goal-event probability change (including the associated shot xG update) is excluded. It is not a simulation of a match without goals; score and goal-related context remain in the trained model. The non-goal positional percentile ranks this rate against same-position players with at least 180 minutes.

**WAA proxy:** total WPA minus the minutes-adjusted, leave-one-out mean WPA rate for positional peers (at least 90 minutes). The interface multiplies this value by 100 to show percentage points above average; the raw CSV retains the original scale (e.g. 0.59 = 59 pp). It represents relative modelled win-probability units, not observed additional wins or a counterfactual replacement model.

**Teammate impact:** non-penalty xG of shots directly assisted by a player, plus descriptive on/off difference in other teammates' non-penalty xG per 90 in appearances where the player had at least ten minutes on and off. At least 45 aggregate minutes in each condition required. These are associations, not causal effects.''')
    st.subheader('Limitations and data checks')
    st.markdown('''- The sample contains national-team tournament matches, not a full club season. Short samples create noisy rankings.
- Score, time and cumulative events are contextual signals, not controlled interventions. Team strength, tactical role, opponents and substitution decisions confound estimates. No pre-match strength or lineup features enter the model.
- Regression coefficients are unconstrained: an intuitively helpful event can receive a negative WPA. Prediction accuracy does not validate the causal value of individual events.
- Off-ball actions, saves and most defensive actions are not modelled; goalkeepers are excluded from ranking. No tracking data or market values are used.
- Minutes are nominal regulation minutes; extra time and shoot-outs are excluded. Stoppage-time events are included without adding minutes.
- Position uses the starting/substitution role weighted by minutes. Tactical changes are not tracked.''')
    st.write('Missing shot xG values (treated as zero; inspect before publication):',evals['missing_xg_events'])
    st.write('Competition coverage:',evals['coverage'])
    st.caption('Data source: StatsBomb Open Data. Prior action-valuation research: Decroos et al., VAEP (2019/2020). Models and rankings are independently developed educational analyses.')
    st.markdown('**AI assistance:** ChatGPT supported project specification, Python and Streamlit implementation, interpretation and iterative interface revisions. Real-data execution and deployment were carried out by the project author. Model limitations and remaining validation requirements are documented here.')
