"""Download public StatsBomb events, train on historical tournaments, score Euro 2024.
Run: python build.py --out results. No example or fabricated data is exported.
"""
from __future__ import annotations
import argparse, json, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = 'https://raw.githubusercontent.com/hudl/open-data/master/data'
TOURNAMENTS = [(43, 3, 'World Cup 2018'), (55, 43, 'Euro 2020'),
               (43, 106, 'World Cup 2022'), (55, 282, 'Euro 2024')]
TEST = 'Euro 2024'
STATE = ['goals', 'xg', 'progressions', 'regains', 'losses']
CLASSES = np.array([0, 1, 2])  # away win, draw, home win in regulation

def fetch(rel, cache):
    p = Path(cache) / rel
    if p.exists():
        return json.loads(p.read_text(encoding='utf-8'))
    for i in range(3):
        try:
            r = requests.get(f'{BASE}/{rel}', timeout=60)
            r.raise_for_status()
            data = r.json()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            return data
        except (requests.RequestException, ValueError):
            if i == 2: raise
            time.sleep(2**i)

def name(obj):
    return (obj or {}).get('name', '')

def clock(e):
    # Nominal regulation clock; stoppage time events still count, but no added minutes.
    return float(np.clip(e.get('minute', 0) + e.get('second', 0)/60,
                         0 if e['period'] == 1 else 45, 45 if e['period'] == 1 else 90))

def role(position):
    p = position.lower()
    if 'goalkeeper' in p: return 'Goalkeeper'
    if 'back' in p: return 'Defender'
    if 'midfield' in p: return 'Midfielder'
    if any(w in p for w in ['wing', 'forward', 'striker']): return 'Forward'
    return 'Unknown'

def feature_row(state, minute):
    return {'minute': float(minute), **{k: float(state[0,i]-state[1,i]) for i,k in enumerate(STATE)}}

def match_data(meta, events, tournament):
    """One event replay. All state values are accumulated in event order, not match totals."""
    mid = int(meta['match_id'])
    teams = [meta['home_team']['home_team_name'], meta['away_team']['away_team_name']]
    team_ids = [meta['home_team']['home_team_id'], meta['away_team']['away_team_id']]
    team_side = {t:i for i,t in enumerate(team_ids)}
    events = sorted(events, key=lambda e:e['index'])
    ev = [e for e in events if e['period'] in (1,2)]
    state = np.zeros((2,len(STATE)), dtype=float)
    snapshots, changes, shots, links = [], [], [], []
    players, entries = {}, {}
    active = [set(), set()]
    grid = list(range(0,90,5)); g=0
    missing_xg=0
    event_by_id = {e['id']:e for e in ev}
    assists = {e['pass']['assisted_shot_id']:e for e in ev if name(e.get('type'))=='Pass' and e.get('pass',{}).get('assisted_shot_id')}
    own_against = [e for e in ev if name(e.get('type'))=='Own Goal Against']
    def add_player(side, player, pos, minute):
        pid = player.get('id')
        if pid is None: return
        k=(side,int(pid))
        if k not in players:
            players[k] = {'match_id':mid,'team':teams[side],'player_id':int(pid),'player':player.get('name',str(pid)),
                'position':role(pos),'minutes':0.,'goals':0,'shots':0,'xg':0.,'xg_assisted':0.,'key_passes':0,
                'progressions':0,'regains':0,'losses':0}
        if pid not in active[side]:
            entries[k]=minute; active[side].add(int(pid))
    def remove_player(side,pid,minute):
        if pid in active[side]:
            k=(side,int(pid)); players[k]['minutes']+=max(0.,minute-entries.pop(k)); active[side].remove(pid)
    for e in ev:
        t=clock(e); typ=name(e.get('type')); side=team_side.get(e.get('team',{}).get('id'))
        # Fixed snapshots are taken immediately before the first event at/after each time.
        while g<len(grid) and grid[g]<=t:
            snapshots.append(feature_row(state,grid[g]));g+=1
        if side is None: continue
        player=e.get('player',{});pid=player.get('id'); pos=name(e.get('position'))
        if typ=='Starting XI':
            for item in e.get('tactics',{}).get('lineup',[]): add_player(side,item['player'],name(item.get('position')),0.)
        if typ=='Substitution':
            remove_player(side,pid,t)
            add_player(side,e.get('substitution',{}).get('replacement',{}),pos,t)
        card=name(e.get('bad_behaviour',{}).get('card')) or name(e.get('foul_committed',{}).get('card'))
        if card in ('Red Card','Second Yellow'): remove_player(side,pid,t)
        before=feature_row(state,t); delta=np.zeros(len(STATE)); actor_side=side
        rec=players.get((side,pid)); is_goal=False
        if typ=='Shot':
            shot=e.get('shot',{}); raw=shot.get('statsbomb_xg')
            if raw is None: missing_xg+=1
            xg=float(raw or 0.); is_goal=name(shot.get('outcome'))=='Goal'
            delta[0]=int(is_goal);delta[1]=xg
            if rec is not None:
                rec['shots']+=1;rec['goals']+=int(is_goal);rec['xg']+=xg
            if name(shot.get('type'))!='Penalty':
                shots.append((side,pid,xg,frozenset(active[side])))
                keypass=event_by_id.get(shot.get('key_pass_id')) or assists.get(e.get('id'))
                if keypass and keypass.get('team',{}).get('id')==team_ids[side]:
                    passer=keypass.get('player',{}); kr=players.get((side,passer.get('id')))
                    if kr is not None and passer.get('id')!=pid:
                        kr['xg_assisted']+=xg; kr['key_passes']+=1
                        links.append({'match_id':mid,'team':teams[side],'passer_id':passer['id'],'passer':passer['name'],
                            'shooter_id':pid,'shooter':player.get('name','Unknown'),'xg':xg})
        elif typ=='Own Goal Against':
            # Count the goal for the opponent; assign the negative change to the defender if known.
            actor_side=side; state_side=1-side; delta[0]=1;is_goal=True
        elif typ=='Own Goal For':
            # A paired Own Goal Against already accounts for this goal.
            paired=any(a['period']==e['period'] and a.get('team',{}).get('id')!=team_ids[side]
                       and (a['id'] in e.get('related_events',[]) or e['id'] in a.get('related_events',[])
                            or abs((a.get('minute',0)*60+a.get('second',0))-(e.get('minute',0)*60+e.get('second',0)))<=10)
                       for a in own_against)
            if not paired: delta[0]=1;is_goal=True;pid=None
        elif typ in ('Pass','Carry'):
            action=e.get(typ.lower(),{}); start=e.get('location') or [];end=action.get('end_location') or []
            ok=typ=='Carry' or not action.get('outcome')
            if ok and len(start)>=2 and len(end)>=2 and end[0]-start[0]>=10 and end[0]>=60:
                delta[2]=1
                if rec is not None: rec['progressions']+=1
        elif typ=='Ball Recovery' and not e.get('ball_recovery',{}).get('recovery_failure',False):
            delta[3]=1
            if rec is not None: rec['regains']+=1
        elif typ=='Interception' and name(e.get('interception',{}).get('outcome')) in ('Won','Success','Success In Play','Success Out'):
            delta[3]=1
            if rec is not None: rec['regains']+=1
        elif typ in ('Dispossessed','Miscontrol') or (typ=='Dribble' and name(e.get('dribble',{}).get('outcome'))=='Incomplete'):
            delta[4]=1
            if rec is not None: rec['losses']+=1
        if delta.any():
            state[1-side if typ=='Own Goal Against' else side]+=delta
            after=feature_row(state,t)
            changes.append({'match_id':mid,'minute':t,'index':e['index'],'team':teams[actor_side], 'side':actor_side,
                'player_id':pid,'player':player.get('name','Unattributed') if pid is not None else 'Unattributed',
                'event':typ,'is_goal':is_goal,'home_goals':int(state[0,0]),'away_goals':int(state[1,0]),
                'before':before,'after':after})
    while g<len(grid): snapshots.append(feature_row(state,grid[g]));g+=1
    if not players or any(not any(k[0]==s for k in players) for s in (0,1)):
        raise ValueError(f'Match {mid}: Starting XI data missing.')
    for side in (0,1):
        for pid in list(active[side]): remove_player(side,pid,90.)
    score=(int(state[0,0]),int(state[1,0])); extra=any(e['period'] in (3,4,5) for e in events)
    if not extra and score!=(meta['home_score'],meta['away_score']):
        raise ValueError(f'Match {mid}: reconstructed {score} != metadata {(meta["home_score"],meta["away_score"])}. Check event handling.')
    y=2 if score[0]>score[1] else 0 if score[0]<score[1] else 1
    for p in snapshots: p.update(match_id=mid,tournament=tournament,y=y)
    for (side,pid),p in players.items():
        # Other players' non-penalty xG, compared only within appearances with both on/off exposure.
        m=p['minutes']; p.update(off_minutes=0.,on_minutes=0.,other_xg_on=0.,other_xg_off=0.)
        if 10<=m<=80:
            p['on_minutes']=m;p['off_minutes']=90-m
            for s,shooter,xg,on in shots:
                if s!=side or shooter==pid: continue
                p['other_xg_on' if pid in on else 'other_xg_off']+=xg
    match={'match_id':mid,'tournament':tournament,'date':meta['match_date'],'home':teams[0],'away':teams[1],
           'home_goals':score[0],'away_goals':score[1],'extra_time_or_shootout':extra,'missing_xg':missing_xg,
           'stage':meta.get('competition_stage',{}).get('name','')}
    return snapshots, changes, list(players.values()), links, match

def matrix(df, enhanced=True, flip=False):
    sign=-1 if flip else 1
    t=df['minute'].to_numpy()/90; goal=sign*df['goals'].to_numpy()
    x=[t,goal,abs(goal),t*goal,t*abs(goal)]
    if enhanced:
        for k in STATE[1:]:
            v=sign*df[k].to_numpy();x.extend([v,t*v])
    return np.column_stack(x)

def train(train_df, enhanced):
    x=np.concatenate([matrix(train_df,enhanced),matrix(train_df,enhanced,True)])
    y=np.concatenate([train_df.y.to_numpy(),2-train_df.y.to_numpy()])
    model=make_pipeline(StandardScaler(), LogisticRegression(C=0.3,max_iter=1500,random_state=42))
    model.fit(x,y)
    if not np.array_equal(model.classes_,CLASSES): raise ValueError('Training data must include all three outcomes.')
    return model

def probabilities(model, df, enhanced=True):
    # Average mirrored predictions for symmetric tournament-side treatment.
    return (model.predict_proba(matrix(df,enhanced))+model.predict_proba(matrix(df,enhanced,True))[:,::-1])/2

def evaluate(model, test, enhanced):
    p=probabilities(model,test,enhanced); y=test.y.to_numpy();onehot=np.eye(3)[y]
    return {'accuracy':float(accuracy_score(y,p.argmax(axis=1))), 'log_loss':float(log_loss(y,p,labels=CLASSES)),
            'brier_multiclass':float(np.mean(np.sum((p-onehot)**2,axis=1)))}

def aggregate(pm):
    keys=['player_id','team']; sums=['minutes','goals','shots','xg','xg_assisted','key_passes','progressions','regains','losses',
          'wpa','on_minutes','off_minutes','other_xg_on','other_xg_off']
    pm=pm[pm.minutes>0].copy()
    p=pm.groupby(keys,as_index=False)[sums].sum()
    pos=pm.groupby(keys+['position'],as_index=False).minutes.sum().sort_values('minutes',ascending=False).drop_duplicates(keys)
    names=pm[keys+['player']].drop_duplicates(keys)
    p=p.merge(pos[keys+['position']],on=keys).merge(names,on=keys)
    p['matches']=p.merge(pm[keys+['match_id']].drop_duplicates(),on=keys).groupby(keys).match_id.nunique().reindex(pd.MultiIndex.from_frame(p[keys])).to_numpy()
    for k in ['wpa','xg','xg_assisted','progressions','regains','losses']:
        p[k+'_per90']=90*p[k]/p.minutes
    p['peer_wpa_per90']=np.nan;p['waa']=np.nan
    for i,r in p.iterrows():
        if r.position in ('Goalkeeper','Unknown') or r.minutes<90: continue
        peers=p[(p.position==r.position)&(p.minutes>=90)&(p.player_id!=r.player_id)]
        if len(peers)<2:continue
        base=90*peers.wpa.sum()/peers.minutes.sum()
        p.loc[i,'peer_wpa_per90']=base;p.loc[i,'waa']=r.wpa-base*r.minutes/90
    qualified=(p.on_minutes>=45)&(p.off_minutes>=45)
    p['teammate_xg_on_per90']=np.where(qualified,90*p.other_xg_on/p.on_minutes.replace(0,np.nan),np.nan)
    p['teammate_xg_off_per90']=np.where(qualified,90*p.other_xg_off/p.off_minutes.replace(0,np.nan),np.nan)
    p['teammate_uplift']=p.teammate_xg_on_per90-p.teammate_xg_off_per90
    return p.sort_values('wpa',ascending=False)

def run(cache,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    all_matches=[]; all_snap=[]; held_changes=[]; held_players=[]; held_links=[]
    for c,s,t in TOURNAMENTS:
        matches=fetch(f'matches/{c}/{s}.json',cache)
        matches=[m for m in matches if m.get('match_status','available')=='available']
        if not matches: raise RuntimeError(f'No available matches for {t}')
        print(f'{t}: {len(matches)} matches',flush=True)
        def process(m):
            return match_data(m,fetch(f'events/{m["match_id"]}.json',cache),t)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for sn,ch,pm,li,m in pool.map(process,matches):
                all_matches.append(m);all_snap.extend(sn)
                if t==TEST: held_changes.extend(ch);held_players.extend(pm);held_links.extend(li)
    snaps=pd.DataFrame(all_snap); training=snaps[snaps.tournament!=TEST]; testing=snaps[snaps.tournament==TEST]
    assert set(training.match_id).isdisjoint(testing.match_id)
    baseline=train(training,False);model=train(training,True)
    evaluations={'baseline':evaluate(baseline,testing,False),'enhanced':evaluate(model,testing,True),
        'train_matches':int(training.match_id.nunique()),'test_matches':int(testing.match_id.nunique()),
        'train_snapshots':int(len(training)),'test_snapshots':int(len(testing)),
        'coverage':pd.DataFrame(all_matches).groupby('tournament').size().to_dict(),
        'missing_xg_events':int(sum(m['missing_xg'] for m in all_matches)),
        'model':'L2-regularized multinomial logistic regression; fixed C=0.3; mirrored neutral-side probabilities'}
    before=probabilities(model,pd.DataFrame([c['before'] for c in held_changes]));after=probabilities(model,pd.DataFrame([c['after'] for c in held_changes]))
    change_rows=[]
    for i,c in enumerate(held_changes):
        side_col=2 if c['side']==0 else 0
        row={k:v for k,v in c.items() if k not in ('before','after')}
        row.update(wpa=float(after[i,side_col]-before[i,side_col]),win_before=float(before[i,side_col]),win_after=float(after[i,side_col]),
            home_win=float(after[i,2]),draw=float(after[i,1]),away_win=float(after[i,0]))
        change_rows.append(row)
    ch=pd.DataFrame(change_rows);pm=pd.DataFrame(held_players)
    scored=ch.dropna(subset=['player_id']).groupby(['match_id','team','player_id'],as_index=False).wpa.sum()
    pm=pm.merge(scored,on=['match_id','team','player_id'],how='left');pm['wpa']=pm.wpa.fillna(0.)
    pred=probabilities(model,testing);curve=testing[['match_id','minute']].copy()
    curve['away_win']=pred[:,0];curve['draw']=pred[:,1];curve['home_win']=pred[:,2]
    # Use fixed snapshots for evaluation and all modeled events for the timeline.
    event_curve=ch[['match_id','minute','away_win','draw','home_win','index']].copy();curve['index']=-1
    curve=pd.concat([curve,event_curve],ignore_index=True).sort_values(['match_id','minute','index'])
    # Reliability table for P(home-side win), descriptive, clustered states within matches.
    cal=pd.DataFrame({'p':pred[:,2],'observed':(testing.y.to_numpy()==2).astype(int)})
    cal['bin']=pd.cut(cal.p,bins=np.linspace(0,1,6),include_lowest=True)
    calibration=cal.groupby('bin',observed=True).agg(predicted=('p','mean'),observed=('observed','mean'),n=('p','size')).reset_index(drop=True)
    aggregate(pm).to_csv(out/'players.csv',index=False)
    pm.to_csv(out/'player_matches.csv',index=False);ch.to_csv(out/'events.csv',index=False);curve.to_csv(out/'timeline.csv',index=False)
    pd.DataFrame([m for m in all_matches if m['tournament']==TEST]).to_csv(out/'matches.csv',index=False)
    pd.DataFrame(held_links,columns=['match_id','team','passer_id','passer','shooter_id','shooter','xg']).to_csv(out/'links.csv',index=False)
    calibration.to_csv(out/'calibration.csv',index=False)
    (out/'evaluation.json').write_text(json.dumps(evaluations,indent=2),encoding='utf-8')
    print(json.dumps(evaluations,indent=2),flush=True)
    print(f'Finished. Results written to {out.resolve()}',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='raw_cache');ap.add_argument('--out',default='results');args=ap.parse_args()
    run(args.cache,args.out)
