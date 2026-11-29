"""Beyond the Score | Streamlit site. Run build.py first, then streamlit run app.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
st.set_page_config(page_title='Beyond the Score | Football Intelligence',page_icon='⚽',layout='wide')
st.markdown('''<style>
.block-container {max-width: 1280px; padding-top: 6rem;}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:14px;}
.smallnote {font-size:0.85rem;opacity:.75;}
</style>''',unsafe_allow_html=True)
st.caption('BEYOND THE SCORE  /  FOOTBALL INTELLIGENCE  /  EURO 2024')
st.title('Beyond the Score')
st.subheader('Measure the game, not just the goals.')
st.write('A football analytics lab for exploring model-attributed contributions, comparing positional peers, and replaying the turning points of Euro 2024.')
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
    st.header('Dataset')
    st.caption('Men’s international football · UEFA Euro 2024 · regulation time only')
    st.metric('Training matches',evals['train_matches'])
    st.metric('Held-out matches',evals['test_matches'])
    st.write('Data source: [StatsBomb Open Data](https://github.com/hudl/open-data).')
    if logo.exists(): st.image(str(logo),width=160)
    else: st.caption('Before public sharing, add the official StatsBomb logo as assets/statsbomb-logo.png (see README).')
    st.caption('Independent educational project. No affiliation with clubs or StatsBomb.')

col1,col2,col3=st.columns(3)
col1.metric('Matches analysed',len(m));col2.metric('Players with minutes',len(p))
base_loss=evals['baseline']['log_loss'];enh_loss=evals['enhanced']['log_loss']
col3.metric('Model test log loss',f'{enh_loss:.3f}',delta=f'{enh_loss-base_loss:+.3f} vs baseline',delta_color='inverse')
st.caption('Held-out tournament evaluation: probabilities are assessed on five-minute snapshots, not independent matches. Explore Methodology for validation and limitations.')
tabs=st.tabs(['Overview','Player rankings','Player comparison','Match replay','Methodology'])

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
                'Non-goal WPA percentile within position':'position_percentile','Wins above average (proxy)':'waa',
                'xG assisted / 90':'xg_assisted_per90','Teammate xG on/off difference':'teammate_uplift'}

def fmt(v,unit=1,digits=2):
    return 'N/A' if pd.isna(v) else f'{v*unit:,.{digits}f}'
def view_table(df):
    f=df[['player','team','position','minutes','goals','wpa','wpa_per90','non_goal_wpa_per90','goal_wpa_per90','position_percentile','waa','xg_assisted_per90','teammate_uplift']].copy()
    f[['wpa','wpa_per90','non_goal_wpa_per90','goal_wpa_per90']]*=100
    return f.rename(columns={'player':'Player','team':'Team','position':'Position','minutes':'Minutes','goals':'Goals',
        'wpa':'WPA total (pp)','wpa_per90':'WPA / 90 (pp)','non_goal_wpa_per90':'Non-goal WPA / 90 (pp)',
        'goal_wpa_per90':'Goal-event WPA / 90 (pp)','position_percentile':'Non-goal positional percentile',
        'waa':'WAA proxy','xg_assisted_per90':'xG assisted / 90','teammate_uplift':'On/off xG diff / 90'}).round(2)

def overview_summary(players, evaluations):
    reference=players.loc[(players.minutes>=180)&players.position.isin(['Defender','Midfielder','Forward'])].copy()
    position_order=['Defender','Midfielder','Forward']
    rankings=[]
    for label,metric in [('Total WPA / 90','wpa_per90'),('Non-goal WPA / 90','non_goal_wpa_per90')]:
        top=reference.dropna(subset=[metric]).nlargest(10,metric)
        for pos in position_order:
            rankings.append({'Ranking':label,'Position':pos,'Players':int(top.position.eq(pos).sum())})
    return reference,pd.DataFrame(rankings),100*(evaluations['enhanced']['accuracy']-evaluations['baseline']['accuracy'])

with tabs[0]:
    st.header('Discover the value beyond goals')
    st.write('Goals and assists tell only part of the story. Beyond the Score explores whether selected on-ball actions contain additional information about match outcomes, and how those actions can help analysts compare players.')
    st.caption('For analysts, scouts and football fans: an exploratory decision-support tool, not a stand-alone player recruitment or talent rating system.')
    reference,composition,accuracy_delta=overview_summary(p,evals)
    st.subheader('What we learned from Euro 2024')
    a,b,c=st.columns(3)
    a.metric('Test accuracy',f"{evals['enhanced']['accuracy']:.2%}",f'{accuracy_delta:+.2f} pp vs baseline')
    base=evals['baseline']['log_loss'];enh=evals['enhanced']['log_loss']
    b.metric('Test log loss',f'{enh:.3f}',f'{enh-base:+.3f} vs baseline',delta_color='inverse')
    c.metric('Eligible outfield players',len(reference),help='At least 180 nominal regulation minutes.')
    st.caption('Prediction quality measured on held-out five-minute match snapshots. Stronger predictions do not establish causal individual contributions.')
    if len(reference)>=10:
        left,right=st.columns([1.25,1])
        with left:
            st.markdown('**Who rises when goal-event credits are excluded?**')
            chart=px.bar(composition,x='Ranking',y='Players',color='Position',barmode='stack',
                color_discrete_map={'Defender':'#28B8A7','Midfielder':'#6FA8F0','Forward':'#E3AE61'},
                category_orders={'Ranking':['Total WPA / 90','Non-goal WPA / 90'],'Position':['Defender','Midfielder','Forward']})
            chart.update_layout(height=315,margin=dict(t=15,l=0,r=0,b=10),xaxis_title=None,legend=dict(orientation='h',y=-.18),yaxis=dict(range=[0,10],dtick=2,title='Top 10 players'))
            st.plotly_chart(chart,use_container_width=True)
        with right:
            st.markdown('**Standout observed profiles**')
            leader=reference.sort_values('non_goal_wpa_per90',ascending=False).iloc[0]
            creator=reference.sort_values('xg_assisted_per90',ascending=False).iloc[0]
            st.metric(f'{leader.player} · non-goal WPA / 90',f'{leader.non_goal_wpa_per90*100:.2f} pp')
            st.caption(f'{leader.team} · {leader.position} · {leader.minutes:.0f} minutes')
            st.metric(f'{creator.player} · xG assisted / 90',f'{creator.xg_assisted_per90:.3f}')
            st.caption(f'{creator.team} · {creator.position} · {creator.minutes:.0f} minutes')
        st.caption('Top-ten composition and leaders use the same fixed 180-minute outfield reference. Non-goal WPA excludes the full update from goal events; it does not re-simulate a match without goals.')
    st.subheader('Explore the platform')
    cards=st.columns(3)
    for col,(name,desc) in zip(cards,[
        ('01 · Player rankings','Filter by team and position; compare total and non-goal WPA, positional benchmarks and chance creation.'),
        ('02 · Player comparison','Compare positional peers, investigate action-level contributions, and check teammate xG exposure.'),
        ('03 · Match replay','Explore win, draw and loss probabilities and the events behind the largest modelled changes.')]):
        with col:
            st.markdown(f'**{name}**')
            st.write(desc)
    st.subheader('How the model works')
    steps=st.columns(3)
    for col,(name,desc) in zip(steps,[('Historical events','World Cups 2018 and 2022 and Euro 2020.'),('Machine learning','Regularised multinomial logistic regression estimates regulation-time win/draw/loss probabilities.'),('Action attribution','Compare probabilities immediately before and after each selected event, with time held constant.')]):
        with col:
            st.markdown(f'**{name}**')
            st.write(desc)
    st.info('Interpretation matters: team context, opponents and tactical roles influence rankings. See Methodology for validation, event-sign diagnostics and limitations.')
    st.caption('Data: StatsBomb Open Data. Independent educational analysis.')

with tabs[1]:
    st.header('Who contributed most?')
    reference=p[(p.minutes>=180)&p.position.isin(['Defender','Midfielder','Forward'])]
    if len(reference)>=10:
        raw=reference.nlargest(10,'wpa_per90'); non=reference.nlargest(10,'non_goal_wpa_per90')
        raw_f=int(raw.position.eq('Forward').sum());non_f=int(non.position.eq('Forward').sum())
        lead=non.iloc[0]
        st.markdown('**Tournament insight · minimum 180 minutes**')
        a0,b0,c0=st.columns(3)
        a0.metric('Eligible outfield players',len(reference))
        b0.metric('Forwards in top 10',f'{non_f}/10',delta=f'{non_f-raw_f:+d} vs total WPA',delta_color='off')
        c0.metric('Leading non-goal WPA / 90',f'{100*lead.non_goal_wpa_per90:.2f} pp')
        st.caption(f'{lead.player} ({lead.team}) leads the non-goal ranking. Removing goal-event credits changes the accounting of observed actions, not the underlying prediction model.')
    st.caption('These metrics cover selected on-ball events. They are not an overall talent rating or a causal estimate of player ability. Goalkeepers are excluded from the ranking because saves are not modelled.')
    a,b,c=st.columns([1,1,1])
    teams=a.multiselect('National team',sorted(p.team.unique()))
    positions=b.multiselect('Position', ['Defender','Midfielder','Forward'],default=['Defender','Midfielder','Forward'])
    mins=c.slider('Minimum minutes',0,630,180,step=15)
    st.caption('Default: 180 nominal minutes to limit small-sample extremes. Non-goal WPA excludes the full probability change of scoring events (including the shot xG update). The model is unchanged and still uses score as context.')
    label=st.selectbox('Rank by',list(metric_options));metric=metric_options[label]
    f=p[p.position.isin(positions)&(p.minutes>=mins)]
    if teams:f=f[f.team.isin(teams)]
    f=f.dropna(subset=[metric]).sort_values(metric,ascending=False)
    if f.empty: st.info('No players match these filters. Try lowering the minimum minutes or changing the metric.')
    else:
        q=f.head(15).copy();q['value']=q[metric]*(100 if metric in ('wpa','wpa_per90','non_goal_wpa_per90') else 1);q['label']=q.player+' · '+q.team
        fig=px.bar(q,x='value',y='label',orientation='h',color='position',labels={'value':label,'label':'','position':'Position'},hover_data=['minutes','goals'],
                   category_orders={'label':q['label'].tolist()},
                   color_discrete_map={'Defender':'#28B8A7','Midfielder':'#6FA8F0','Forward':'#E3AE61'})
        fig.update_yaxes(categoryorder='array',categoryarray=q['label'].tolist(),autorange='reversed')
        fig.update_layout(height=520,margin=dict(l=0,r=10,t=15,b=0),legend_title_text='Position');st.plotly_chart(fig,use_container_width=True)
        if metric=='position_percentile':
            st.caption('Fixed reference: all Euro 2024 players of the same position with at least 180 minutes. Missing below 180 minutes.')
        if metric=='teammate_uplift':
            st.caption('Only comparable partial-match appearances are used. Missing values mean insufficient on/off exposure, not zero impact.')
        st.dataframe(view_table(f),hide_index=True,use_container_width=True)
        st.download_button('Download filtered player data',f.to_csv(index=False),'player_ranking.csv','text/csv')

with tabs[2]:
    st.header('Player profile & peer comparison')
    eligible=p[(p.minutes>=45)&(~p.position.isin(['Goalkeeper','Unknown']))].copy()
    if eligible.empty:st.info('Not enough player minutes.')
    else:
        eligible['label']=eligible.player+' — '+eligible.team
        eligible=eligible.sort_values('label').reset_index(drop=True)
        i=st.selectbox('Select a player',eligible.index,format_func=lambda x:eligible.loc[x,'label']);r=eligible.loc[i]
        st.subheader(r.player);st.caption(f'{r.team}  •  {r.position}  •  {r.minutes:.0f} minutes  •  {r.matches} matches')
        c1,c2,c3,c4=st.columns(4)
        c1.metric('WPA / 90 (pp)',fmt(r.wpa_per90,100));c2.metric('WAA proxy',fmt(r.waa));c3.metric('xG assisted / 90',fmt(r.xg_assisted_per90));c4.metric('Teammate xG on/off',fmt(r.teammate_uplift))
        st.caption('Teammate xG on/off is a descriptive difference in eligible partial appearances, not a causal impact. N/A means insufficient exposure.')
        peers=eligible[(eligible.position==r.position)&(eligible.player_id!=r.player_id)&(eligible.minutes>=90)]
        if not peers.empty:
            j=st.selectbox('Compare with a positional peer',peers.index,format_func=lambda x:eligible.loc[x,'label']);s=eligible.loc[j]
            metrics={'WPA / 90 (pp)':('wpa_per90',100),
                     'Non-goal WPA / 90 (pp)':('non_goal_wpa_per90',100),
                     'Goal-event WPA / 90 (pp)':('goal_wpa_per90',100),
                     'WAA proxy (total)':('waa',1),'xG assisted / 90':('xg_assisted_per90',1),
                     'Progressions / 90':('progressions_per90',1),'Regains / 90':('regains_per90',1),'Losses / 90':('losses_per90',1)}
            rows=[]
            for k,(field,factor) in metrics.items():
                rows.append({'Metric':k,r.player+' · '+r.team:fmt(r[field],factor),s.player+' · '+s.team:fmt(s[field],factor)})
            st.table(pd.DataFrame(rows))
            st.subheader('Positional performance profile')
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
                    st.plotly_chart(fig,use_container_width=True)
                    st.caption('Percentiles within position, using all Euro 2024 peers with at least 180 nominal minutes. Higher values indicate higher observed rates (or fewer selected losses), not necessarily greater skill. The profile includes correlated metrics and is not an overall rating.')
                else:
                    st.info('Not enough observations for a complete percentile profile.')
            st.subheader('What drives their modelled WPA?')
            breakdown=pd.concat([player_action_values(pm,events,r),player_action_values(pm,events,s)],ignore_index=True)
            if breakdown.empty:
                st.info('No credited events in the selected appearances.')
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
                st.plotly_chart(fig,use_container_width=True)
                st.caption('Signed, additive contributions of recorded event types. Goal events include the full probability update, including their shot xG. The sum equals the player\'s WPA per 90 (before rounding). This explains the model attribution, not an isolated causal effect.')
        st.subheader('Beyond the goals: action-value breakdown')
        b1,b2,b3=st.columns(3)
        b1.metric('Non-goal WPA / 90 (pp)',fmt(r.non_goal_wpa_per90,100))
        b2.metric('Goal-event WPA / 90 (pp)',fmt(r.goal_wpa_per90,100))
        b3.metric('Non-goal positional percentile',fmt(r.position_percentile,1,1))
        st.caption('The two WPA components sum to total WPA per 90. Non-goal WPA is an accounting breakdown of observed events, not a counterfactual prediction without goals. Percentile reference: same position, minimum 180 minutes.')
        st.subheader('How does this player create chances for others?')
        outgoing=links[(links.passer_id==r.player_id)&(links.team==r.team)]
        if not outgoing.empty:
            partners=outgoing.groupby('shooter',as_index=False).agg(xG=('xg','sum'),Shots=('xg','size')).sort_values('xG')
            fig=px.bar(partners,x='xG',y='shooter',orientation='h',hover_data=['Shots'],labels={'shooter':'Teammate','xG':'Non-penalty xG from assisted shots'});fig.update_layout(height=max(280,55*len(partners)));st.plotly_chart(fig,use_container_width=True)
        else:st.info('No recorded non-penalty shot assists for this player in the selected dataset.')
        if pd.notna(r.teammate_uplift):
            g=go.Figure(go.Bar(x=['Player on pitch','Player off pitch'],y=[r.teammate_xg_on_per90,r.teammate_xg_off_per90]));g.update_layout(yaxis_title='Other teammates’ xG per 90',height=280,margin=dict(t=10));st.plotly_chart(g,use_container_width=True)
            st.caption(f'Eligible appearances: {r.on_minutes:.0f} on-pitch vs {r.off_minutes:.0f} off-pitch nominal minutes. This is an association, not a causal effect.')
        else:st.info(f'Not enough comparable on/off minutes: {r.on_minutes:.0f} eligible on / {r.off_minutes:.0f} eligible off. Only appearances with at least 10 minutes in each condition count; at least 45 aggregate minutes per condition are required.')
        st.subheader('Match-by-match contribution')
        z=pm[(pm.player_id==r.player_id)&(pm.team==r.team)].merge(m[['match_id','home','away','date']],on='match_id').sort_values('date')
        z['Match']=z.home+' vs '+z.away;z['WPA (pp)']=z.wpa*100
        st.plotly_chart(px.bar(z,x='Match',y='WPA (pp)',hover_data=['minutes','goals']),use_container_width=True)

with tabs[3]:
    st.header('Replay the turning points')
    mm=m.sort_values(['date','match_id']).reset_index(drop=True)
    midx=st.selectbox('Select a match',mm.index,format_func=lambda i:f"{mm.loc[i,'date']} · {mm.loc[i,'home']} vs {mm.loc[i,'away']}");mr=mm.loc[midx];mid=mr.match_id
    st.subheader(f"{mr.home} {mr.home_goals} – {mr.away_goals} {mr.away}")
    st.caption('Regulation-time score; extra time and penalty shoot-outs excluded.')
    cc=curve[curve.match_id==mid].sort_values(['minute','index']);ee=events[events.match_id==mid]
    fig=go.Figure()
    for key,label,color in [('home_win',mr.home,'#20998f'),('draw','Draw','#939ca5'),('away_win',mr.away,'#d78044')]:
        fig.add_trace(go.Scatter(x=cc.minute,y=cc[key]*100,name=label,line=dict(color=color,width=2),mode='lines'))
    for t in ee.loc[ee.is_goal.astype(str).str.strip().str.lower().isin(['true','1','1.0']),'minute'].unique():fig.add_vline(x=float(t),line_width=1,line_dash='dot',line_color='gray')
    fig.update_layout(xaxis_title='Nominal match minute',yaxis_title='Estimated probability (%)',yaxis_range=[0,100],height=430,hovermode='x unified',legend_orientation='h',margin=dict(t=15));st.plotly_chart(fig,use_container_width=True)
    st.caption('Dotted lines mark goals. At minute 45/90, stoppage events share the same nominal time. Probability is an estimate, not the known final outcome.')
    st.caption('The model has no pre-match team-strength or player-identity inputs. At kick-off both teams receive the same win probability. Later differences come from observed match state.')
    a,b=st.columns(2)
    a.subheader('Biggest positive changes');b.subheader('Biggest negative changes')
    for col,z in [(a,ee[ee.wpa>1e-10].nlargest(10,'wpa')),(b,ee[ee.wpa< -1e-10].nsmallest(10,'wpa'))]:
        zz=z[['minute','player','team','event','wpa']].copy();zz.wpa*=100
        col.dataframe(zz.rename(columns={'wpa':'WPA (pp)'}).round(2),hide_index=True,use_container_width=True)

with tabs[4]:
    st.header('Is the model reliable?')
    st.write('Training: World Cups 2018 and 2022 and Euro 2020. Test: Euro 2024 only. Each training/evaluation row is a five-minute snapshot before the final regulation-time result. No final-match statistics enter the features.')
    with st.expander('Model specification: inputs, target and validation'):
        st.markdown('''- **Target:** regulation-time home-side win, draw or away-side win, excluding extra time and shoot-outs.
- **Algorithm:** L2-regularised multinomial logistic regression, with standardised features and fixed C = 0.3. Predictions are averaged across mirrored home/away representations to avoid an artificial home advantage.
- **Baseline:** nominal match time, signed and absolute goal difference, and their time interactions.
- **Enhanced:** additionally uses cumulative differences in shot xG, successful progressive actions, selected ball regains and losses, each with a time interaction.
- **Progressive action:** completed pass or carry advancing at least 10 StatsBomb coordinate units and ending at x >= 60.
- **Validation:** historical tournaments for fitting, Euro 2024 for testing. The five-minute observations span nominal minutes 0 to 85; snapshots from a match share its final outcome and are not independent.
- **Action attribution:** differences between the model probabilities before and after selected events, holding time constant.''')
    comparison=pd.DataFrame([{'Model':'Score + time baseline',**evals['baseline']},{'Model':'Enhanced event-state model',**evals['enhanced']}])
    st.dataframe(comparison.round(4),hide_index=True,use_container_width=True)
    st.caption('Lower log loss and multiclass Brier score are better; higher accuracy is better. Snapshots within a match are correlated.')
    if evals['enhanced']['log_loss']>=evals['baseline']['log_loss']:st.warning('The enhanced model did not beat the score/time baseline on held-out log loss. Treat action rankings as exploratory; do not claim improved prediction.')
    c=d['calibration'];fig=go.Figure();fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name='Perfect calibration',line=dict(dash='dot')));fig.add_trace(go.Scatter(x=c.predicted,y=c.observed,mode='lines+markers',name='Enhanced model',text=c.n,hovertemplate='Predicted %{x:.2f}<br>Observed %{y:.2f}<br>States %{text}<extra></extra>'));fig.update_layout(xaxis_title='Mean estimated home-side win probability',yaxis_title='Observed home-side win frequency',xaxis_range=[0,1],yaxis_range=[0,1],height=360,margin=dict(t=10));st.plotly_chart(fig,use_container_width=True)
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

**WAA proxy:** total WPA minus the minutes-adjusted, leave-one-out mean WPA rate for positional peers (at least 90 minutes). It represents relative modelled win-probability units, not observed additional wins or a counterfactual replacement model.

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
